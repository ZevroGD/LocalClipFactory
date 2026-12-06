"""FFmpeg/ffprobe wrappers. Sources are only ever read; outputs are written atomically (.part -> final)."""
import json
import os
from pathlib import Path
from typing import Callable, Optional

from . import tools
from .errors import MediaError
from .proc import run


def probe(paths, cfg, src: Path) -> dict:
    code, lines = run([tools.find(paths, cfg, "ffprobe"), "-v", "error", "-print_format", "json",
                       "-show_format", "-show_streams", str(src)])
    if code != 0:
        raise MediaError(f"ffprobe failed on {src.name}: {' '.join(lines[-3:])}")
    try:
        raw = json.loads("\n".join(lines))
    except json.JSONDecodeError as e:
        raise MediaError("ffprobe returned unreadable output") from e
    v = next((s for s in raw.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in raw.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps = None
    if v and v.get("r_frame_rate", "0/0") not in ("0/0", ""):
        n, d = v["r_frame_rate"].split("/")
        fps = float(n) / float(d) if float(d) else None
    return {
        "duration": float(raw.get("format", {}).get("duration") or 0),
        "size_bytes": int(raw.get("format", {}).get("size") or 0),
        "container": raw.get("format", {}).get("format_name"),
        "video": {"codec": v.get("codec_name"), "width": v.get("width"), "height": v.get("height"), "fps": fps} if v else None,
        "audio": {"codec": a.get("codec_name"), "channels": a.get("channels"),
                  "sample_rate": int(a["sample_rate"]) if a.get("sample_rate") else None} if a else None,
    }


def _ffmpeg(paths, cfg, args: list[str], out: Path, duration: float,
            progress: Optional[Callable[[float], None]], cwd=None, threads=None) -> None:
    part = out.with_name(out.stem + ".part" + out.suffix)
    part.unlink(missing_ok=True)
    cmd = [tools.find(paths, cfg, "ffmpeg"), "-hide_banner", "-nostdin", "-y",
           "-threads", str(threads or cfg["preprocess"]["ffmpeg_threads"]), *args,
           "-progress", "pipe:1", "-nostats", str(part)]

    def on_line(line: str):
        if progress and duration > 0 and line.startswith("out_time_us="):
            try: progress(min(1.0, int(line.split("=")[1]) / 1e6 / duration))
            except ValueError: pass

    code, lines = run(cmd, on_line, cwd=cwd)
    if code != 0 or not part.exists():
        part.unlink(missing_ok=True)
        tail = [l for l in lines if "=" not in l][-4:]
        raise MediaError(f"ffmpeg failed ({out.name}): {' | '.join(tail)}")
    os.replace(part, out)


def extract_audio(paths, cfg, src: Path, out: Path, duration: float, progress=None) -> None:
    """Mono 16 kHz PCM WAV for whisper.cpp."""
    _ffmpeg(paths, cfg, ["-i", str(src), "-vn", "-map", "0:a:0", "-ac", "1",
                         "-ar", str(cfg["preprocess"]["audio_sample_rate"]), "-c:a", "pcm_s16le"],
            out, duration, progress)


def make_proxy(paths, cfg, src: Path, out: Path, duration: float, progress=None) -> None:
    """Low-res, low-fps, silent analysis proxy. Timestamps stay aligned with the source."""
    p = cfg["preprocess"]
    _ffmpeg(paths, cfg, ["-i", str(src), "-an", "-map", "0:v:0",
                         "-vf", f"scale=-2:{p['proxy_height']},fps={p['proxy_fps']}",
                         "-c:v", "libx264", "-preset", p["proxy_preset"], "-crf", str(p["proxy_crf"]),
                         "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            out, duration, progress)
