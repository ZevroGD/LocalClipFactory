"""yt-dlp integration: metadata first (cheap checks), then download."""
import json
import re
from pathlib import Path
from typing import Callable, Optional

from . import tools
from .errors import DownloadError, VideoUnavailable
from .proc import run

_UNAVAILABLE = [
    (r"Private video", "video is private"),
    (r"Sign in to confirm your age|age-restricted|age restricted", "video is age-restricted (cookies required)"),
    (r"Video unavailable|has been removed|no longer available|does not exist", "video is unavailable or deleted"),
    (r"members-only|Join this channel", "video is members-only"),
    (r"live event will begin|is live|premieres in", "video is live or a scheduled premiere"),
]


def _classify(lines: list[str]) -> Exception:
    text = "\n".join(lines)
    for pat, msg in _UNAVAILABLE:
        if re.search(pat, text, re.I):
            return VideoUnavailable(msg)
    errs = [l for l in lines if l.startswith("ERROR")]
    return DownloadError(errs[-1] if errs else (lines[-1] if lines else "yt-dlp failed"))


def _base(paths, cfg) -> list[str]:
    cmd = [*tools.ytdlp_cmd(paths, cfg), "--no-playlist", "--no-warnings", "--ignore-config"]
    if cfg["download"].get("cookies_from_browser"):
        cmd += ["--cookies-from-browser", cfg["download"]["cookies_from_browser"]]
    return cmd


def fetch_info(paths, cfg, url: str) -> dict:
    code, lines = run([*_base(paths, cfg), "--dump-single-json", "--skip-download", url])
    if code != 0:
        raise _classify(lines)
    try:
        info = json.loads(next(l for l in reversed(lines) if l.startswith("{")))
    except (StopIteration, json.JSONDecodeError) as e:
        raise DownloadError("yt-dlp returned no metadata") from e
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming"):
        raise VideoUnavailable("video is live or a scheduled premiere")
    return {"id": info["id"], "title": info.get("title"), "channel": info.get("channel") or info.get("uploader"),
            "duration": float(info.get("duration") or 0)}


def download(paths, cfg, url: str, out_dir: Path, progress: Optional[Callable[[float], None]] = None) -> Path:
    """Returns the path of source.mp4. Safe to re-run: yt-dlp resumes .part files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h = int(cfg["download"]["max_height"])
    fmt = f"bv*[height<={h}]+ba/b[height<={h}]/b"
    template = str(out_dir / "source.%(ext)s")

    def on_line(line: str):
        m = re.match(r"download:\s*([\d.]+)%", line)
        if m and progress:
            progress(float(m.group(1)) / 100)

    code, lines = run([*_base(paths, cfg), "-f", fmt, "--merge-output-format", "mp4", "--newline",
                       "--progress-template", "download:%(progress._percent_str)s",
                       "--write-info-json", "-o", template, url], on_line)
    if code != 0:
        raise _classify(lines)
    src = out_dir / "source.mp4"
    if not src.exists():
        cands = [p for p in out_dir.glob("source.*") if p.suffix not in (".json", ".part")]
        if not cands:
            raise DownloadError("download finished but no media file was produced")
        src = cands[0]
    return src
