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
    try: out["yt-dlp"] = " ".join(ytdlp_cmd(paths, cfg))
    except ToolMissing: out["yt-dlp"] = None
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
