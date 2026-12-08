"""Locate (and optionally install) ffmpeg, ffprobe and yt-dlp. tools/ wins over PATH."""
import hashlib
import io
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .errors import ToolMissing

EXE = ".exe" if os.name == "nt" else ""

FFMPEG_ZIP = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
FFMPEG_SHA = FFMPEG_ZIP + ".sha256"
YTDLP_EXE = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe"
YTDLP_SUMS = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/SHA2-256SUMS"


def _local(paths, name):
    p = paths.tools / (name + EXE)
    return str(p) if p.exists() else None


def find(paths, cfg, name: str) -> str:
    hit = _local(paths, name)
    if hit:
        return hit
    if cfg["tools"]["allow_system_tools"] and shutil.which(name):
        return shutil.which(name)
    raise ToolMissing(f"'{name}' not found in tools/ or PATH. Run: launch.bat tools install")


def find_whisper(paths, cfg) -> str:
    p = paths.tools / "whisper" / ("whisper-cli" + EXE)
    if p.exists():
        return str(p)
    if cfg["tools"]["allow_system_tools"] and shutil.which("whisper-cli"):
        return shutil.which("whisper-cli")
    raise ToolMissing("whisper-cli not found. Run: launch.bat tools install")


def find_llama_server(paths, cfg) -> str:
    p = paths.tools / "llama" / ("llama-server" + EXE)
    if p.exists():
        return str(p)
    if cfg["tools"]["allow_system_tools"] and shutil.which("llama-server"):
        return shutil.which("llama-server")
    raise ToolMissing("llama-server not found. Run: launch.bat tools install")


def ytdlp_cmd(paths, cfg) -> list[str]:
    """yt-dlp binary in tools/, else the pip module (dev mode), else PATH."""
    hit = _local(paths, "yt-dlp")
    if hit:
        return [hit]
    if cfg["tools"]["allow_system_tools"]:
        try:
            import yt_dlp  # noqa: F401
            return [sys.executable, "-m", "yt_dlp"]
        except ImportError:
            pass
        if shutil.which("yt-dlp"):
            return [shutil.which("yt-dlp")]
    raise ToolMissing("yt-dlp not found. Run: launch.bat tools install")


def status(paths, cfg) -> dict:
    out = {}
    for n in ("ffmpeg", "ffprobe"):
        try: out[n] = find(paths, cfg, n)
        except ToolMissing: out[n] = None
    try: out["whisper-cli"] = find_whisper(paths, cfg)
    except ToolMissing: out["whisper-cli"] = None
    try: out["llama-server"] = find_llama_server(paths, cfg)
    except ToolMissing: out["llama-server"] = None
    try: out["yt-dlp"] = " ".join(ytdlp_cmd(paths, cfg))
    except ToolMissing: out["yt-dlp"] = None
    from . import camera
    ver = camera.available(paths)
    out["opencv"] = f"OpenCV {ver} (optional: camera detection)" if ver else None
    return out


def _get(url: str, progress=None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "LocalClipFactory/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        buf, done = io.BytesIO(), 0
        while chunk := r.read(1 << 20):
            buf.write(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
        return buf.getvalue()


def _whisper_release(tag: str) -> dict:
    import json
    base = "https://api.github.com/repos/ggml-org/whisper.cpp/releases"
    if tag != "latest":
        return json.loads(_get(f"{base}/tags/{tag}"))
    for rel in json.loads(_get(base + "?per_page=30")):
        if any(a["name"] == "whisper-bin-x64.zip" for a in rel.get("assets", [])):
            return rel
    raise ToolMissing("No whisper.cpp release with a Windows x64 build found.")


def install_whisper(paths, cfg, say=print) -> None:
    """whisper.cpp CPU build (whisper-bin-x64.zip); verified against GitHub's published SHA-256 digest."""
    if os.name != "nt":
        raise ToolMissing("Automatic whisper.cpp download is Windows-only; build or install whisper-cli yourself.")
    rel = _whisper_release(cfg["whisper"]["release_tag"])
    asset = next((a for a in rel.get("assets", []) if a["name"] == "whisper-bin-x64.zip"), None)
    if not asset:
        raise ToolMissing(f"Release {rel.get('tag_name')} has no whisper-bin-x64.zip.")
    digest = (asset.get("digest") or "").removeprefix("sha256:")
    if len(digest) != 64:
        raise ToolMissing("GitHub gave no SHA-256 digest for the whisper.cpp asset; refusing to install unverified.")
    say(f"Downloading whisper.cpp {rel['tag_name']} ({asset['size'] >> 20} MiB) ...")
    data = _get(asset["browser_download_url"],
                lambda d, t: print(f"\r  whisper.cpp: {d * 100 // max(t, 1)}%   ", end="", flush=True))
    print()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ToolMissing("whisper.cpp checksum mismatch; not installed.")
    dest = paths.tools / "whisper"
    tmp = paths.tools / "whisper.new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.namelist():
            if m.endswith("/") or ".." in m:
                continue
            (tmp / Path(m).name).write_bytes(z.read(m))      # flatten Release/ into one folder
    if not (tmp / "whisper-cli.exe").exists():
        shutil.rmtree(tmp, ignore_errors=True)
        raise ToolMissing("whisper-cli.exe missing from the archive.")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    (dest / "VERSION.txt").write_text(rel["tag_name"] + "\n")


def install_llama(paths, cfg, say=print) -> None:
    """llama.cpp CPU build (win-cpu-x64 zip, includes llama-server); verified against GitHub's SHA-256 digest."""
    import json
    if os.name != "nt":
        raise ToolMissing("Automatic llama.cpp download is Windows-only; install llama-server yourself.")
    tag = cfg["llm"]["release_tag"]
    url = "https://api.github.com/repos/ggml-org/llama.cpp/releases/" + ("latest" if tag == "latest" else f"tags/{tag}")
    rel = json.loads(_get(url))
    asset = next((a for a in rel.get("assets", []) if a["name"].endswith("-bin-win-cpu-x64.zip")), None)
    if not asset:
        raise ToolMissing(f"llama.cpp release {rel.get('tag_name')} has no win-cpu-x64 build.")
    digest = (asset.get("digest") or "").removeprefix("sha256:")
    if len(digest) != 64:
        raise ToolMissing("GitHub gave no SHA-256 digest for the llama.cpp asset; refusing to install unverified.")
    say(f"Downloading llama.cpp {rel['tag_name']} ({asset['size'] >> 20} MiB) ...")
    data = _get(asset["browser_download_url"],
                lambda d, t: print(f"\r  llama.cpp: {d * 100 // max(t, 1)}%   ", end="", flush=True))
    print()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ToolMissing("llama.cpp checksum mismatch; not installed.")
    dest, tmp = paths.tools / "llama", paths.tools / "llama.new"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.namelist():
            if m.endswith("/") or ".." in m:
                continue
            (tmp / Path(m).name).write_bytes(z.read(m))
    if not (tmp / "llama-server.exe").exists():
        shutil.rmtree(tmp, ignore_errors=True)
        raise ToolMissing("llama-server.exe missing from the archive.")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    (dest / "VERSION.txt").write_text(rel["tag_name"] + "\n")


def install(paths, say=print) -> None:
    """Download Windows binaries into tools/ with SHA-256 verification. Windows only."""
    if os.name != "nt":
        raise ToolMissing("Automatic tool download is Windows-only; install ffmpeg/yt-dlp via your package manager.")
    paths.tools.mkdir(parents=True, exist_ok=True)

    def bar(label):
        def f(done, total):
            pct = f"{done * 100 // total}%" if total else f"{done >> 20} MiB"
            print(f"\r  {label}: {pct}   ", end="", flush=True)
        return f

    if not _local(paths, "yt-dlp"):
        say("Downloading yt-dlp.exe ...")
        data = _get(YTDLP_EXE, bar("yt-dlp"))
        print()
        sums = _get(YTDLP_SUMS).decode()
        want = next((l.split()[0] for l in sums.splitlines() if l.strip().endswith("yt-dlp.exe")), None)
        if not want or hashlib.sha256(data).hexdigest() != want:
            raise ToolMissing("yt-dlp.exe checksum mismatch; not installed.")
        (paths.tools / "yt-dlp.exe").write_bytes(data)

    if not _local(paths, "ffmpeg"):
        say("Downloading FFmpeg (essentials build, ~100 MB) ...")
        data = _get(FFMPEG_ZIP, bar("ffmpeg"))
        print()
        want = _get(FFMPEG_SHA).decode().split()[0].strip().lower()
        if hashlib.sha256(data).hexdigest() != want:
            raise ToolMissing("FFmpeg checksum mismatch; not installed.")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for m in z.namelist():
                base = Path(m).name
                if base in ("ffmpeg.exe", "ffprobe.exe"):
                    (paths.tools / base).write_bytes(z.read(m))
    say("Tools installed in tools/")
