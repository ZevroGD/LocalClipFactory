"""whisper.cpp integration (whisper-cli subprocess). Output is normalised into our own transcript schema."""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

from . import live, tools
from .errors import LCFError
from .textclean import is_special, strip_special
from .proc import run


class TranscribeError(LCFError): pass


SCHEMA_VERSION = 1
SEGMENT_LINE = re.compile(r"^\[(\d+:\d{2}:\d{2}\.\d{3}) --> (\d+:\d{2}:\d{2}\.\d{3})\]\s*(.*)$")


def _hms(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _parse_segments(raw: dict, word_timestamps: bool) -> list[dict]:
    segs = []
    for s in raw.get("transcription", []):
        text = strip_special(s.get("text", "")).strip()
        if not text:
            continue
        seg = {"start": s["offsets"]["from"] / 1000.0, "end": s["offsets"]["to"] / 1000.0, "text": text}
        if word_timestamps and s.get("tokens"):
            seg["words"] = _words(s["tokens"])
        segs.append(seg)
    return segs


def _words(tokens: list[dict]) -> list[dict]:
    """Merge subword tokens into words: a token starting with a space (or the first) begins a new word."""
    words: list[dict] = []
    for t in tokens:
        text = t.get("text", "")
        if is_special(text) or "offsets" not in t:
            continue                                  # special tokens: [_BEG_], [_TT_123], ... (they carry offsets too)
        text = strip_special(text)
        start, end = t["offsets"]["from"] / 1000.0, t["offsets"]["to"] / 1000.0
        if words and not text.startswith(" "):
            w = words[-1]
            w["word"] += text; w["end"] = max(w["end"], end)
            w["p"] = min(w["p"], t.get("p", 1.0))
        elif text.strip():
            words.append({"word": text.strip(), "start": start, "end": end, "p": t.get("p", 1.0)})
    return words


def _fmt_srt(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_outputs(transcript: dict, base: Path) -> None:
    """transcript.json (full), transcript.txt (timestamped, readable), transcript.srt."""
    txt, srt = [], []
    for i, s in enumerate(transcript["segments"], 1):
        a, b = s["start"], s["end"]
        txt.append(f"[{int(a // 3600):02}:{int(a % 3600 // 60):02}:{a % 60:05.2f} -> "
                   f"{int(b // 3600):02}:{int(b % 3600 // 60):02}:{b % 60:05.2f}] {s['text']}")
        srt.append(f"{i}\n{_fmt_srt(a)} --> {_fmt_srt(b)}\n{s['text']}\n")
    for suffix, body in ((".txt", "\n".join(txt) + "\n"), (".srt", "\n".join(srt))):
        tmp = base.with_suffix(suffix + ".part")
        tmp.write_text(body, encoding="utf-8"); os.replace(tmp, base.with_suffix(suffix))


def transcribe(paths, cfg, wav: Path, model_path: Path, model_key: str, out_json: Path,
               progress: Optional[Callable[[float], None]] = None) -> dict:
    w = cfg["whisper"]
    exe = tools.find_whisper(paths, cfg)
    last_err = None
    for attempt in range(int(w["retries"]) + 1):
        with tempfile.TemporaryDirectory(dir=paths.cache, prefix="whisper_") as tmp:
            prefix = Path(tmp) / "out"
            cmd = [exe, "-m", str(model_path), "-f", str(wav), "-l", w["language"], "-t", str(w["threads"]), "-bs", str(w.get("beam_size", 1)),
                   "-pp", "-of", str(prefix), "-oj" if not w["word_timestamps"] else "-ojf"]

            def on_line(line: str):
                m = re.search(r"progress\s*=\s*(\d+)%", line)
                if m and progress:
                    progress(int(m.group(1)) / 100)
                seg = SEGMENT_LINE.match(line)
                if seg:                                      # whisper prints each segment as soon as it is decoded
                    text = strip_special(seg.group(3)).strip()
                    if text:
                        live.emit("segment", start=_hms(seg.group(1)), end=_hms(seg.group(2)), text=text)

            code, lines = run(cmd, on_line)
            produced = prefix.with_suffix(".json")
            if code == 0 and produced.exists():
                try:
                    raw = json.loads(produced.read_text("utf-8"))
                except json.JSONDecodeError as e:
                    last_err = f"whisper wrote invalid JSON: {e}"
                    continue
                segs = _parse_segments(raw, w["word_timestamps"])
                transcript = {
                    "schema": SCHEMA_VERSION, "model": model_key, "language_requested": w["language"],
                    "language_detected": raw.get("result", {}).get("language"),
                    "audio": wav.name, "segments": segs,
                }
                out_json.parent.mkdir(parents=True, exist_ok=True)
                part = out_json.with_suffix(".json.part")
                part.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(part, out_json)
                write_outputs(transcript, out_json)
                if progress: progress(1.0)
                return transcript
            last_err = " | ".join(l for l in lines if l.strip())[-300:] or f"exit code {code}"
    raise TranscribeError(f"whisper-cli failed after {int(w['retries']) + 1} attempt(s): {last_err}")
