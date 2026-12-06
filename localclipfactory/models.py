"""Model registry + manager. Everything is stored in models/ inside the app directory.

Integrity: Hugging Face serves a SHA-256 for LFS files in the `X-Linked-Etag` header. We verify the download against
it (or against `sha256` in the registry if set) and record the resolved commit in models/manifest.json.
Revisions default to "main" in the registry; pin a commit hash in `revision` to freeze a model.
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import proc as _proc
from .errors import Cancelled, LCFError


class ModelError(LCFError): pass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    kind: str            # "whisper" (llm entries arrive in Milestone 3)
    repo: str
    filename: str
    revision: str
    approx_mb: int
    license: str
    description: str
    sha256: Optional[str] = None
    note: str = ""


REGISTRY: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec("tiny", "whisper", "ggerganov/whisper.cpp", "ggml-tiny.bin", "main", 78, "MIT",
              "Whisper tiny, multilingual. Low-resource fallback."),
    ModelSpec("base", "whisper", "ggerganov/whisper.cpp", "ggml-base.bin", "main", 148, "MIT",
              "Whisper base, multilingual. Recommended default."),
    ModelSpec("base.en", "whisper", "ggerganov/whisper.cpp", "ggml-base.en.bin", "main", 148, "MIT",
              "Whisper base, English only."),
    ModelSpec("qwen2.5-1.5b", "llm", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
              "main", 940, "Apache-2.0",
              "Qwen2.5 1.5B Instruct, Q4_K_M. Default: ~1.5-2 GB RAM, permissive licence."),
    ModelSpec("qwen2.5-3b", "llm", "Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf",
              "main", 2000, "Qwen-Research",
              "Qwen2.5 3B Instruct, Q4_K_M. Better quality, ~2.5-3 GB RAM.",
              note="Research/non-commercial licence: not for monetised use without Alibaba Cloud's permission."),
]}


def get_spec(key: str) -> ModelSpec:
    if key not in REGISTRY:
        raise ModelError(f"Unknown model '{key}'. Known: {', '.join(REGISTRY)}")
    return REGISTRY[key]


def _fmt(n: float) -> str:
    return f"{n / 1048576:.0f} MiB" if n >= 1048576 else f"{n / 1024:.0f} KiB"


class ModelManager:
    def __init__(self, paths, cfg):
        self.dir = paths.models
        self.endpoint = cfg["models"]["hf_endpoint"].rstrip("/")
        self.manifest_path = self.dir / "manifest.json"

    # --- local state
    def path_of(self, spec: ModelSpec) -> Path: return self.dir / spec.kind / spec.filename

    def _manifest(self) -> dict:
        try: return json.loads(self.manifest_path.read_text("utf-8"))
        except (FileNotFoundError, json.JSONDecodeError): return {}

    def _save_manifest(self, m: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def installed(self, spec: ModelSpec) -> bool:
        m = self._manifest().get(spec.key)
        p = self.path_of(spec)
        return bool(m and p.exists() and p.stat().st_size == m["size"])

    def table(self) -> list[dict]:
        man = self._manifest()
        rows = []
        for s in REGISTRY.values():
            inst = self.installed(s)
            rows.append({"key": s.key, "kind": s.kind, "installed": inst,
                         "size": self.path_of(s).stat().st_size if inst else None,
                         "approx_mb": s.approx_mb, "license": s.license, "description": s.description, "note": s.note,
                         "commit": man.get(s.key, {}).get("commit") if inst else None})
        return rows

    # --- network
    def _url(self, spec): return f"{self.endpoint}/{spec.repo}/resolve/{spec.revision}/{spec.filename}"

    def remote_info(self, spec: ModelSpec) -> dict:
        """HEAD request: exact size, expected sha256 and commit (no download)."""
        req = urllib.request.Request(self._url(spec), method="HEAD", headers={"User-Agent": "LocalClipFactory"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                h = r.headers
                etag = (h.get("X-Linked-Etag") or "").strip('"')
                return {"size": int(h.get("X-Linked-Size") or h.get("Content-Length") or 0),
                        "sha256": spec.sha256 or (etag if len(etag) == 64 else None),
                        "commit": h.get("X-Repo-Commit")}
        except (urllib.error.URLError, TimeoutError) as e:
            raise ModelError(f"Cannot reach model host for '{spec.key}': {e}") from e

    def ensure(self, key: str, say: Callable[[str], None] = print,
               progress: Optional[Callable[[float], None]] = None, confirm=None) -> Path:
        """Return the model path, downloading (resumably, verified) if missing."""
        spec = get_spec(key)
        if self.installed(spec):
            return self.path_of(spec)
        info = self.remote_info(spec)
        size = info["size"] or spec.approx_mb * 1048576
        say(f"Model '{spec.key}' ({spec.license}) is not installed: {_fmt(size)} download from {spec.repo}")
        if spec.note:
            say(f"  NOTE: {spec.note}")
        if confirm and not confirm(spec, size):
            raise ModelError("Download declined.")
        dest = self.path_of(spec)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        self._download(self._url(spec), part, info["size"], progress)
        digest = hashlib.sha256()
        with open(part, "rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
        if info["sha256"] and digest.hexdigest() != info["sha256"]:
            part.unlink(missing_ok=True)
            raise ModelError(f"Checksum mismatch for '{spec.key}'; file discarded. Try again.")
        if not info["sha256"]:
            say("  warning: server gave no checksum; size check only.")
        os.replace(part, dest)
        man = self._manifest()
        man[spec.key] = {"size": dest.stat().st_size, "sha256": digest.hexdigest(), "commit": info["commit"],
                         "revision": spec.revision, "installed": time.time()}
        self._save_manifest(man)
        return dest

    def _download(self, url, part: Path, total: int, progress) -> None:
        have = part.stat().st_size if part.exists() else 0
        if total and have > total:
            part.unlink(); have = 0
        headers = {"User-Agent": "LocalClipFactory"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:      # server ignored Range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    done = have
                    while chunk := r.read(1 << 20):
                        if _proc.cancelled():
                            raise Cancelled("Cancelled.")
                        f.write(chunk)
                        done += len(chunk)
                        if progress and total:
                            progress(min(1.0, done / total))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ModelError(f"Download interrupted ({e}). Re-run to resume.") from e
        if total and part.stat().st_size != total:
            raise ModelError("Download incomplete. Re-run to resume.")

    def delete(self, key: str) -> bool:
        spec = get_spec(key)
        p = self.path_of(spec)
        existed = p.exists()
        p.unlink(missing_ok=True)
        p.with_name(p.name + ".part").unlink(missing_ok=True)
        man = self._manifest()
        if man.pop(spec.key, None) is not None:
            self._save_manifest(man)
        return existed

    def check_updates(self) -> dict[str, str]:
        """key -> 'up to date' | 'update available' for installed models (network)."""
        out, man = {}, self._manifest()
        for s in REGISTRY.values():
            if not self.installed(s):
                continue
            try:
                new = self.remote_info(s)["commit"]
            except ModelError as e:
                out[s.key] = f"unknown ({e})"; continue
            old = man[s.key].get("commit")
            out[s.key] = "up to date" if (not new or new == old) else "update available"
        return out
