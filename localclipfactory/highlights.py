"""Highlight detection. The LLM only *proposes* clips as ranges of numbered transcript lines; all timestamps come
from the transcript and every selection rule (duration, silence, overlap, ...) is deterministic code.
Scores are estimated content quality, not predicted views."""
import hashlib
import json
import logging
import re
from typing import Callable, Optional

from .errors import LCFError
from .llm import LLMError

log = logging.getLogger("lcf.highlights")

SCORE_KEYS = ("hook", "interest", "context", "ending", "humour", "emotion")
WEIGHTS = {"hook": .25, "interest": .20, "context": .20, "ending": .15, "humour": .10, "emotion": .10}
_NONSPEECH = re.compile(r"^\s*([\[\(\*♪＊].*[\]\)\*♪＊]|[\W_]*)\s*$", re.S)
_TERMINAL = tuple(".!?…。！？”\"'»)")
_CONTINUERS = {"and", "but", "so", "because", "then", "or", "which", "also", "however"}   # English-only heuristic


class HighlightError(LCFError): pass


# ---------------------------------------------------------------- transcript -> units
def clean_segments(segments: list[dict]) -> tuple[list[dict], dict]:
    """Drop non-speech annotations ([Music], *sad music*, ♪) and runaway repeats (whisper hallucinations)."""
    units, dropped, run = [], 0, 0
    last = None
    for s in segments:
        text = " ".join(s["text"].split())
        if not text or _NONSPEECH.match(text):
            dropped += 1; continue
        run = run + 1 if text.lower() == last else 1
        last = text.lower()
        if run > 2:
            dropped += 1; continue
        units.append({"id": len(units), "start": float(s["start"]), "end": float(s["end"]), "text": text})
    return units, {"dropped_segments": dropped, "speech_units": len(units),
                   "speech_seconds": round(sum(u["end"] - u["start"] for u in units), 1)}


def _ts(t: float) -> str:
    return f"{int(t // 60):02}:{int(t % 60):02}"


def _line(u: dict) -> str:
    return f"[{u['id']}] ({_ts(u['start'])}) {u['text'][:400]}"


def make_windows(units: list[dict], max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """Inclusive (first_id, last_id) windows that each fit the context; consecutive windows share `overlap` units."""
    out, i, n = [], 0, len(units)
    while i < n:
        j, chars = i, 0
        while j < n and (chars + len(_line(units[j])) + 1 <= max_chars or j == i):
            chars += len(_line(units[j])) + 1; j += 1
        out.append((i, j - 1))
        if j >= n: break
        i = max(j - overlap, i + 1)
    return out


# ---------------------------------------------------------------- LLM request / validation
def schema(max_clips: int, lo: int, hi: int) -> dict:
    score = {"type": "integer", "minimum": 0, "maximum": 10}
    return {"type": "object", "required": ["clips"], "properties": {"clips": {
        "type": "array", "maxItems": max_clips, "items": {
            "type": "object", "required": ["start_id", "end_id", "title", "hook", "reason", "scores"],
            "properties": {
                "start_id": {"type": "integer", "minimum": lo, "maximum": hi},
                "end_id": {"type": "integer", "minimum": lo, "maximum": hi},
                "title": {"type": "string", "maxLength": 100},
                "hook": {"type": "string", "maxLength": 200},
                "reason": {"type": "string", "maxLength": 300},
                "scores": {"type": "object", "required": list(SCORE_KEYS),
                           "properties": {k: score for k in SCORE_KEYS}}}}}}}


SYSTEM = ("You find standalone short-video moments in a transcript. Use ONLY the numbered lines provided. "
          "Never invent content, names or facts. Reply with JSON only.")


def build_messages(lines: str, hc: dict, max_clips: int) -> list[dict]:
    user = (
        f"Below is part of a video transcript. Each line is: [id] (mm:ss) text.\n"
        f"Pick up to {max_clips} moments that would work as independent short clips of about "
        f"{hc['min_s']}-{hc['max_s']} seconds (use the timestamps to judge length). Each clip is a consecutive range "
        f"of lines: start_id..end_id. It should start at a natural beginning, make sense without the rest of the "
        f"video, and end on a satisfying conclusion. Do not pick filler, greetings or sponsor reads. "
        f"If nothing is good, return an empty list.\n"
        f"For each clip give: title (accurate, in the transcript's language), hook (the strongest opening idea, "
        f"taken from the text), reason (one sentence), and scores 0-10 for hook, interest (surprising or "
        f"informative), context (understandable alone), ending (satisfying conclusion), humour, emotion.\n\n"
        f"Transcript:\n{lines}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_clips(raw: str, lo: int, hi: int) -> tuple[list[dict], list[str]]:
    """Strictly validate model output. Returns (valid clips, problems). Raises ValueError if unusable as a whole."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    obj = json.loads(text)                                    # JSONDecodeError is a ValueError
    if not isinstance(obj, dict) or not isinstance(obj.get("clips"), list):
        raise ValueError('expected an object with a "clips" array')
    good, problems = [], []
    for k, c in enumerate(obj["clips"]):
        try:
            a, b = c["start_id"], c["end_id"]
            if not (isinstance(a, int) and isinstance(b, int)) or isinstance(a, bool) or isinstance(b, bool):
                raise ValueError("start_id/end_id must be integers")
            if not (lo <= a <= b <= hi):
                raise ValueError(f"ids {a}..{b} outside window {lo}..{hi}")
            sc = c["scores"]
            for key in SCORE_KEYS:
                if not isinstance(sc[key], int) or isinstance(sc[key], bool) or not 0 <= sc[key] <= 10:
                    raise ValueError(f"score '{key}' must be an integer 0-10")
            for key in ("title", "hook", "reason"):
                if not isinstance(c[key], str) or not c[key].strip():
                    raise ValueError(f"'{key}' must be a non-empty string")
            good.append({"start_id": a, "end_id": b, "title": c["title"].strip(), "hook": c["hook"].strip(),
                         "reason": c["reason"].strip(), "scores": {key: sc[key] for key in SCORE_KEYS}})
        except (KeyError, TypeError, ValueError) as e:
            problems.append(f"clip {k} dropped: {e}")
    return good, problems


def ask_window(llm, hc: dict, units: list[dict], lo: int, hi: int, max_tokens=None) -> tuple[list[dict], list[str]]:
    """One window -> validated clips. Retries once at temperature 0 with the error fed back."""
    lines = "\n".join(_line(u) for u in units[lo:hi + 1])
    msgs = build_messages(lines, hc, hc["max_clips_per_window"])
    sch = schema(hc["max_clips_per_window"], lo, hi)
    notes: list[str] = []
    for attempt in range(2):
        raw = llm.chat(msgs, sch, max_tokens=max_tokens, temperature=None if attempt == 0 else 0.0)
        try:
            clips, problems = parse_clips(raw, lo, hi)
            return clips, notes + problems
        except ValueError as e:
            notes.append(f"attempt {attempt + 1}: unusable output ({e})")
            msgs = msgs + [{"role": "assistant", "content": raw[:2000]},
                           {"role": "user", "content": f"That reply was invalid: {e}. Reply again with only valid JSON "
                                                       f"matching the schema."}]
    raise HighlightError("; ".join(notes))


# ---------------------------------------------------------------- deterministic checks
def fit_range(units, a, b, hc) -> tuple[int, int, list[str]]:
    """Adjust whole-unit boundaries toward the min/max duration. Returns (a, b, notes); duration may still be out."""
    notes, lo, hi, gap = [], float(hc["min_s"]), float(hc["max_s"]), float(hc["max_internal_gap_s"])
    dur = lambda x, y: units[y]["end"] - units[x]["start"]
    if dur(a, b) > hi:
        cands = [k for k in range(a, b + 1) if dur(a, k) <= hi]
        if cands:
            terminal = [k for k in cands if units[k]["text"].endswith(_TERMINAL) and dur(a, k) >= lo]
            b = terminal[-1] if terminal else cands[-1]
            notes.append("trimmed to max duration")
    while dur(a, b) < lo and b + 1 < len(units) and dur(a, b + 1) <= hi \
            and units[b + 1]["start"] - units[b]["end"] <= gap:
        b += 1
        notes.append("extended to reach min duration") if "extended to reach min duration" not in notes else None
    return a, b, notes


def check_clip(units, a, b, video_duration: float, has_audio: bool, hc: dict) -> dict:
    """Deterministic checks -> {'hard': [reasons], 'penalties': [(points, reason)], 'metrics': {...}}."""
    seg = units[a:b + 1]
    start, end = seg[0]["start"], seg[-1]["end"]
    dur = end - start
    speech = sum(u["end"] - u["start"] for u in seg)
    gaps = [seg[i + 1]["start"] - seg[i]["end"] for i in range(len(seg) - 1)]
    max_gap = max(gaps) if gaps else 0.0
    ratio = speech / dur if dur > 0 else 0.0
    text = " ".join(u["text"] for u in seg)
    hard, pen = [], []
    if not has_audio: hard.append("no audio available")
    if not (0 <= start < end <= video_duration + 0.5): hard.append("invalid timestamps")
    if dur < hc["min_s"]: hard.append(f"too short ({dur:.0f}s < {hc['min_s']}s)")
    if dur > hc["max_s"]: hard.append(f"too long ({dur:.0f}s > {hc['max_s']}s)")
    if len(text.split()) < 20 and len(text) < 60: hard.append("too little speech")
    if ratio < 0.35: hard.append(f"mostly silence (speech ratio {ratio:.2f})")
    elif ratio < hc["min_speech_ratio"]: pen.append((10, f"low speech ratio {ratio:.2f}"))
    if max_gap > hc["max_internal_gap_s"]: hard.append(f"silence of {max_gap:.0f}s inside clip")
    elif max_gap > hc["warn_internal_gap_s"]: pen.append((10, f"{max_gap:.0f}s pause inside clip"))
    first = seg[0]["text"]
    first_word = re.sub(r"\W", "", first.split()[0]).lower() if first.split() else ""
    if first[:1].islower() or first_word in _CONTINUERS:
        pen.append((8, "starts mid-thought"))
    if not seg[-1]["text"].endswith(_TERMINAL):
        pen.append((8, "no clear ending (last line lacks closing punctuation)"))
    return {"hard": hard, "penalties": pen,
            "metrics": {"duration": round(dur, 2), "speech_ratio": round(ratio, 2), "max_gap": round(max_gap, 2)}}


def model_score(scores: dict) -> float:
    return round(10 * sum(WEIGHTS[k] * scores[k] for k in SCORE_KEYS), 1)


def _words(text: str) -> set:
    return set(re.findall(r"\w+", text.lower()))


def select(cands: list[dict], hc: dict) -> None:
    """Rank by final score; mark overlapping / near-duplicate / surplus candidates. Mutates `status`."""
    ok = sorted([c for c in cands if c["status"] == "valid"], key=lambda c: -c["final_score"])
    kept: list[dict] = []
    for c in ok:
        reason = None
        for k in kept:
            inter = min(c["end"], k["end"]) - max(c["start"], k["start"])
            if inter > 0 and inter / min(c["duration"], k["duration"]) > hc["overlap_limit"]:
                reason = f"overlaps {k['id']}"; break
            wa, wb = _words(c["transcript"]), _words(k["transcript"])
            if wa and wb and len(wa & wb) / len(wa | wb) > hc["similarity_limit"]:
                reason = f"near-duplicate of {k['id']}"; break
        if reason:
            c["status"], c["reject_reason"] = "dropped", reason
        else:
            kept.append(c)
    for rank, c in enumerate(kept, 1):
        c["rank"] = rank
        c["status"] = "selected" if rank <= hc["final_count"] else "reserve"


# ---------------------------------------------------------------- orchestration
def analyse(segments: list[dict], video_duration: float, has_audio: bool, hc: dict, llm, model_key: str,
            progress: Optional[Callable[[float], None]] = None) -> dict:
    units, stats = clean_segments(segments)
    words = sum(len(u["text"].split()) for u in units)
    if stats["speech_seconds"] < hc["min_speech_s"] or (words < 40 and sum(len(u["text"]) for u in units) < 120):
        raise HighlightError(
            f"Not enough speech to analyse ({stats['speech_seconds']:.0f}s of speech, {words} words after dropping "
            f"{stats['dropped_segments']} non-speech/repeated segments). Transcript-based clipping needs talking.")
    windows = make_windows(units, hc["window_chars"], hc["window_overlap_units"])
    proposals, window_log, failed = [], [], 0
    for w, (lo, hi) in enumerate(windows):
        try:
            clips, notes = ask_window(llm, hc, units, lo, hi)
            window_log.append({"window": [lo, hi], "proposed": len(clips), "notes": notes})
            proposals += clips
        except (HighlightError, LLMError) as e:
            failed += 1
            window_log.append({"window": [lo, hi], "error": str(e)})
            log.warning("window %d..%d failed: %s", lo, hi, e)
        if progress: progress((w + 1) / len(windows))
    if failed == len(windows):
        raise HighlightError("The model produced no usable output for any part of the transcript. "
                             "See logs; try --model qwen2.5-3b or --debug.")
    cands = []
    for p in proposals:
        a, b, notes = fit_range(units, p["start_id"], p["end_id"], hc)
        chk = check_clip(units, a, b, video_duration, has_audio, hc)
        seg = units[a:b + 1]
        ms = model_score(p["scores"])
        pen_total = sum(x for x, _ in chk["penalties"])
        cid = "c" + hashlib.sha1(f"{seg[0]['start']:.2f}-{seg[-1]['end']:.2f}".encode()).hexdigest()[:8]
        c = {"id": cid, "start": round(seg[0]["start"], 2), "end": round(seg[-1]["end"], 2),
             "duration": chk["metrics"]["duration"], "title": p["title"], "hook": p["hook"], "reason": p["reason"],
             "scores": p["scores"], "model_score": ms, "penalties": [{"points": x, "why": y} for x, y in chk["penalties"]],
             "final_score": max(0.0, round(ms - pen_total, 1)), "unit_range": [a, b], "adjustments": notes,
             "metrics": chk["metrics"], "transcript": " ".join(u["text"] for u in seg),
             "status": "rejected" if chk["hard"] else "valid", "reject_reason": "; ".join(chk["hard"]) or None}
        cands.append(c)
    # identical ranges proposed by two windows -> keep the better
    uniq: dict[str, dict] = {}
    for c in cands:
        if c["id"] not in uniq or c["final_score"] > uniq[c["id"]]["final_score"]:
            uniq[c["id"]] = c
    cands = list(uniq.values())
    select(cands, hc)
    cands.sort(key=lambda c: (c.get("rank") or 10_000, -c["final_score"]))
    return {"schema": 1, "model": model_key, "speech": stats, "windows": window_log, "candidates": cands,
            "note": "Scores are estimated content quality, not predicted views."}
