"""Milestone 1 pipeline: acquire -> probe -> audio -> proxy. Each stage is resumable and idempotent."""
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Callable, Optional

from . import downloader, highlights as hl, media, transcribe as tr
from .llm import LlamaServer
from .models import ModelManager
from .errors import LCFError, VideoUnavailable

log = logging.getLogger("lcf.pipeline")
Progress = Callable[[str, float], None]   # (label, 0..1)


class Pipeline:
    def __init__(self, paths, cfg, db, progress: Optional[Progress] = None):
        self.paths, self.cfg, self.db = paths, cfg, db
        self.progress = progress or (lambda label, f: None)

    # ---- entry points -------------------------------------------------
    def process(self, target: str, force: bool = False) -> str:
        """target is a URL or an existing local file. Returns the video id."""
        local = Path(target)
        if local.is_file():
            vid = "local-" + hashlib.sha1(str(local.resolve()).encode()).hexdigest()[:10]
            self.db.upsert_video(vid, str(local.resolve()), title=local.stem)
            acquire = lambda: self._copy_local(vid, local)
        else:
            info = downloader.fetch_info(self.paths, self.cfg, target)
            vid = info["id"]
            limit = self.cfg["limits"]["max_video_duration_s"]
            if info["duration"] > limit:
                raise VideoUnavailable(f"video is {info['duration']/60:.0f} min; limit is {limit/60:.0f} min "
                                       f"(limits.max_video_duration_s)")
            self.db.upsert_video(vid, target, info["title"], info["channel"], info["duration"])
            acquire = lambda: downloader.download(self.paths, self.cfg, target,
                                                  self.paths.video_download_dir(vid),
                                                  lambda f: self.progress("download", f))
        self._run(vid, acquire, force)
        return vid

    # ---- stages --------------------------------------------------------
    def _run(self, vid: str, acquire, force: bool) -> None:
        work = self.paths.video_work_dir(vid)
        work.mkdir(parents=True, exist_ok=True)
        self.db.set_video_status(vid, "processing")
        try:
            src = self._stage(vid, "download", force, None, acquire)
            self.db.set_artifact(vid, "source", self.paths.rel(src))
            meta_path = work / "metadata.json"
            meta = self._stage(vid, "probe", force, meta_path, lambda: self._probe(src, meta_path))
            self.db.upsert_video(vid, self.db.get_video(vid)["source"], duration=meta["duration"])
            dur = meta["duration"]
            if not meta["audio"]:
                log.warning("%s has no audio stream; skipping audio extraction", vid)
            else:
                wav = work / "audio.wav"
                self._stage(vid, "audio", force, wav, lambda: self._audio(src, wav, dur))
                self.db.set_artifact(vid, "audio", self.paths.rel(wav))
            proxy = work / "proxy.mp4"
            self._stage(vid, "proxy", force, proxy, lambda: self._proxy(src, proxy, dur))
            self.db.set_artifact(vid, "proxy", self.paths.rel(proxy))
            self.db.set_artifact(vid, "metadata", self.paths.rel(meta_path))
            self.db.set_video_status(vid, "ready")
        except (LCFError, KeyboardInterrupt, Exception) as e:
            self.db.set_video_status(vid, "failed", str(e) or type(e).__name__)
            raise

    def _stage(self, vid, name, force, output: Optional[Path], fn):
        """Skip if recorded done and output still exists; otherwise run and record."""
        st = self.db.get_stage(vid, name)
        if not force and st and st["status"] == "done":
            if name == "download":
                existing = self._find_source(vid)
                if existing:
                    log.info("%s: stage %s already done", vid, name)
                    return existing
            elif output and output.exists():
                log.info("%s: stage %s already done", vid, name)
                return json.loads(output.read_text("utf-8")) if output.suffix == ".json" else output
        self.db.stage_start(vid, name)
        try:
            result = fn()
        except BaseException as e:
            self.db.stage_finish(vid, name, error=str(e) or type(e).__name__)
            raise
        self.db.stage_finish(vid, name)
        return result

    def _find_source(self, vid) -> Optional[Path]:
        d = self.paths.video_download_dir(vid)
        for p in sorted(d.glob("source.*")) if d.exists() else []:
            if p.suffix not in (".json", ".part"):
                return p
        return None

    def _copy_local(self, vid, src: Path) -> Path:
        d = self.paths.video_download_dir(vid)
        d.mkdir(parents=True, exist_ok=True)
        dst = d / ("source" + src.suffix.lower())
        if not dst.exists():
            part = dst.with_name(dst.name + ".part")
            shutil.copy2(src, part)          # original is only read, never modified
            part.replace(dst)
        return dst

    def _probe(self, src: Path, out: Path) -> dict:
        meta = media.probe(self.paths, self.cfg, src)
        meta["source_file"] = src.name
        out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def _audio(self, src, out, dur):
        media.extract_audio(self.paths, self.cfg, src, out, dur, lambda f: self.progress("audio", f))

    def _proxy(self, src, out, dur):
        media.make_proxy(self.paths, self.cfg, src, out, dur, lambda f: self.progress("proxy", f))

    # ---- Milestone 2: transcription ------------------------------------
    def transcribe(self, vid: str, model_key: Optional[str] = None, language: Optional[str] = None,
                   force: bool = False, say=print) -> dict:
        """Transcribe processing/<id>/audio.wav. Re-runs only if missing, forced, or model/language changed."""
        w = self.cfg["whisper"]
        model_key = model_key or w["model"]
        if language:
            w["language"] = language
        arts = self.db.artifacts(vid)
        if "audio" not in arts:
            raise LCFError(f"{vid} has no extracted audio (run `process` first; the video may have no audio track).")
        wav = self.paths.abs(arts["audio"])
        if not wav.exists():
            raise LCFError(f"Audio file missing: {arts['audio']}. Re-run `process --force`.")
        out = self.paths.video_work_dir(vid) / "transcript.json"
        st = self.db.get_stage(vid, "transcribe")
        if not force and st and st["status"] == "done" and out.exists():
            cur = json.loads(out.read_text("utf-8"))
            if cur.get("model") == model_key and cur.get("language_requested") == w["language"]:
                log.info("%s: transcript already done", vid)
                self.db.set_artifact(vid, "transcript", self.paths.rel(out))
                return cur
        mm = ModelManager(self.paths, self.cfg)
        model_path = mm.ensure(model_key, say=say, progress=lambda f: self.progress("model", f))
        self.db.stage_start(vid, "transcribe")
        try:
            result = tr.transcribe(self.paths, self.cfg, wav, model_path, model_key, out,
                                   lambda f: self.progress("whisper", f))
        except BaseException as e:
            self.db.stage_finish(vid, "transcribe", error=str(e) or type(e).__name__)
            raise
        self.db.stage_finish(vid, "transcribe")
        self.db.set_artifact(vid, "transcript", self.paths.rel(out))
        return result

    # ---- Milestone 3: highlight detection ------------------------------
    def highlights(self, vid: str, model_key: Optional[str] = None, count: Optional[int] = None,
                   force: bool = False, say=print, confirm=None) -> dict:
        """Transcript -> ranked clip candidates (candidates.json + DB). Skipped if inputs and settings are unchanged."""
        hc = self.cfg["highlights"]
        if count:
            hc["final_count"] = count
        model_key = model_key or self.cfg["llm"]["model"]
        arts = self.db.artifacts(vid)
        if "transcript" not in arts or not self.paths.abs(arts["transcript"]).exists():
            raise LCFError(f"{vid} has no transcript. Run `transcribe` first.")
        tpath = self.paths.abs(arts["transcript"])
        transcript = json.loads(tpath.read_text("utf-8"))
        meta = json.loads(self.paths.abs(arts["metadata"]).read_text("utf-8")) if "metadata" in arts else {}
        has_audio = "audio" in arts and self.paths.abs(arts["audio"]).exists()
        fingerprint = hashlib.sha1(json.dumps([hashlib.sha1(tpath.read_bytes()).hexdigest(), model_key, hc, self.cfg["llm"]["ctx"]],
                                              sort_keys=True).encode()).hexdigest()
        out = self.paths.video_work_dir(vid) / "candidates.json"
        st = self.db.get_stage(vid, "highlights")
        if not force and st and st["status"] == "done" and out.exists():
            cur = json.loads(out.read_text("utf-8"))
            if cur.get("fingerprint") == fingerprint:
                log.info("%s: highlights already done", vid)
                return cur
        mm = ModelManager(self.paths, self.cfg)
        model_path = mm.ensure(model_key, say=say, progress=lambda f: self.progress("model", f), confirm=confirm)
        self.db.stage_start(vid, "highlights")
        try:
            with LlamaServer(self.paths, self.cfg, model_path) as llm:
                result = hl.analyse(transcript["segments"], float(meta.get("duration") or 0), has_audio, hc, llm,
                                    model_key, lambda f: self.progress("analyse", f))
        except BaseException as e:
            self.db.stage_finish(vid, "highlights", error=str(e) or type(e).__name__)
            raise
        result["fingerprint"] = fingerprint
        part = out.with_suffix(".json.part")
        part.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(part, out)
        self.db.replace_candidates(vid, result["candidates"])
        self.db.set_artifact(vid, "candidates", self.paths.rel(out))
        self.db.stage_finish(vid, "highlights")
        return result
