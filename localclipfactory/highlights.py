"""Highlight detection in three separate passes (instead of asking the model for clips in every window):

 1. SCAN      - the LLM points at *moments* (a line id + kind) anywhere in the transcript; zero per window is normal.
 2. GENERATE  - deterministic code builds a few candidate clips around each moment (natural start/end boundaries,
                duration limits) and prunes anything failing the hard checks. No LLM involved.
 3. EVALUATE  - each candidate is judged separately by the LLM against a strict rubric (is there a payoff? is it
                understandable alone?). Verdicts are verified in code (payoff line must exist, sit in the second half
                of the clip, be grounded in the transcript, scores above thresholds). Survivors are ranked.

If nothing clears the bar, fewer clips (possibly none) are selected. Scores are estimated content quality, not
predicted views. Everything (moments, raw verdicts, gate results) is saved for inspection and later training."""
import hashlib
import json
import logging
import re
from typing import Callable, Optional

from . import live
from .errors import LCFError
from .llm import LLMError
from .metadata import content_words, ungrounded
from .textclean import strip_special

log = logging.getLogger("lcf.highlights")

KINDS = ("joke_or_funny", "surprising_reveal", "story_climax", "strong_opinion", "emotional", "conflict",
         "insight", "other")
KIND_WEIGHT = {"other": 0.6}
REJECT_REASONS = ("none", "no_payoff", "needs_context", "chatter", "filler_thanks", "incoherent", "boring", "other")
EVAL_WEIGHTS = {"hook": .20, "payoff": .35, "standalone": .25, "interest": .20}
EVAL_KEYS = tuple(EVAL_WEIGHTS)
_NONSPEECH = re.compile(r"^\s*([\[\(\*♪＊].*[\]\)\*♪＊]|[\W_]*)\s*$", re.S)
_TERMINAL = tuple(".!?…。！？”\"'»)")
_CONTINUERS = {"and", "but", "so", "because", "then", "or", "which", "also", "however"}   # English-only heuristic


class HighlightError(LCFError): pass


# ================================================================ transcript -> units
def clean_segments(segments: list[dict]) -> tuple[list[dict], dict]:
    """Drop non-speech annotations ([Music], *sad music*, ♪) and runaway repeats (whisper hallucinations)."""
    units, dropped, run = [], 0, 0
    last = None
    for s in segments:
        text = " ".join(strip_special(s["text"]).split())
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


def _json_from(raw: str):
    return json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def call_json(llm, msgs: list[dict], sch: dict, parse: Callable, max_tokens: int):
    """Ask, validate with `parse(obj)` (raises ValueError), retry once at temperature 0 with the error fed back."""
    notes = []
    for attempt in range(2):
        raw = llm.chat(msgs, sch, max_tokens=max_tokens, temperature=0.0 if attempt else None)
        try:
            return parse(_json_from(raw)), notes
        except (ValueError, KeyError, TypeError) as e:       # JSONDecodeError is a ValueError
            notes.append(f"attempt {attempt + 1}: {e}")
            msgs = msgs + [{"role": "assistant", "content": raw[:1500]},
                           {"role": "user", "content": f"That reply was invalid: {e}. Reply again with only valid JSON "
                                                       f"matching the schema."}]
    raise HighlightError("; ".join(notes))


# ================================================================ pass 1: scan for moments
def scan_schema(max_moments: int, lo: int, hi: int) -> dict:
    return {"type": "object", "required": ["moments"], "properties": {"moments": {
        "type": "array", "maxItems": max_moments, "items": {
            "type": "object", "required": ["line_id", "kind", "why"], "properties": {
                "line_id": {"type": "integer", "minimum": lo, "maximum": hi},
                "kind": {"type": "string", "enum": list(KINDS)},
                "why": {"type": "string", "maxLength": 140}}}}}}


SCAN_SYSTEM = ("You scan a video transcript for moments that could make a good short clip. Use ONLY the numbered "
               "lines provided and never invent anything. Reply with JSON only.")


def scan_messages(lines: str, max_moments: int) -> list[dict]:
    user = (
        "Below is part of a transcript. Each line is: [id] (mm:ss) text.\n"
        f"Point at up to {max_moments} lines where something genuinely striking happens: a joke or funny reaction "
        "landing, a surprising reveal, the climax of a story, a strong opinion, real emotion, a conflict, or a "
        "useful insight. Give the id of the line where it PEAKS (the punchline, reveal or strongest statement).\n"
        "Do NOT mark: thank-yous, shout-outs, greetings, reading chat or donations, filler, repeated phrases, or "
        "setup with no payoff. Most stretches of a video contain nothing worth clipping; an empty list is a normal "
        "and good answer.\n\n"
        f"Transcript:\n{lines}")
    return [{"role": "system", "content": SCAN_SYSTEM}, {"role": "user", "content": user}]


def parse_moments(obj, lo: int, hi: int) -> list[dict]:
    if not isinstance(obj, dict) or not isinstance(obj.get("moments"), list):
        raise ValueError('expected an object with a "moments" array')
    out = []
    for m in obj["moments"]:
        try:
            if not _int(m["line_id"]) or not lo <= m["line_id"] <= hi:
                raise ValueError("line_id outside window")
            if m["kind"] not in KINDS:
                raise ValueError("unknown kind")
            out.append({"line_id": m["line_id"], "kind": m["kind"], "why": str(m["why"]).strip()})
        except (KeyError, TypeError, ValueError) as e:
            log.info("moment dropped: %s", e)
    return out


def merge_moments(raw: list[dict], units: list[dict], merge_s: float) -> list[dict]:
    """Cluster moments found close together (also across overlapping windows); more sightings = stronger."""
    raw = sorted(raw, key=lambda m: m["line_id"])
    clusters: list[list[dict]] = []
    for m in raw:
        t = units[m["line_id"]]["start"]
        if clusters and t - units[clusters[-1][-1]["line_id"]]["start"] <= merge_s:
            clusters[-1].append(m)
        else:
            clusters.append([m])
    out = []
    for cl in clusters:
        best = max(cl, key=lambda m: KIND_WEIGHT.get(m["kind"], 1.0))
        ids = {m["line_id"] for m in cl}
        out.append({"line_id": best["line_id"], "kind": best["kind"], "why": best["why"], "sightings": len(cl),
                    "strength": round(min(2.0, KIND_WEIGHT.get(best["kind"], 1.0) + 0.3 * (len(cl) - 1)), 2),
                    "lines": sorted(ids)})
    return out


# ================================================================ pass 2: generate candidates (no LLM)
def natural_start(units, i: int) -> bool:
    if i == 0:
        return True
    first = units[i]["text"]
    word = re.sub(r"\W", "", first.split()[0]).lower() if first.split() else ""
    if first[:1].islower() or word in _CONTINUERS:
        return False
    return units[i]["start"] - units[i - 1]["end"] >= 0.6 or units[i - 1]["text"].endswith(_TERMINAL)


def natural_end(units, j: int) -> bool:
    return j == len(units) - 1 or units[j]["text"].endswith(_TERMINAL)


def build_variants(units: list[dict], a: int, hc: dict) -> list[tuple[int, int, str]]:
    """Up to 3 (start, end, label) ranges around the moment at line `a`, all within min/max duration and
    starting/ending on natural boundaries. Labels say how the moment is used."""
    lo, hi, pref = float(hc["min_s"]), float(hc["max_s"]), float(hc["preferred_s"])
    n = len(units)
    dur = lambda s, e: units[e]["end"] - units[s]["start"]
    ends = [j for j in range(a, min(n, a + 4)) if natural_end(units, j)][:3]
    found: list[tuple[int, int, str]] = []
    for k, e in enumerate(ends):
        starts = [s for s in range(max(0, a - 40), a + 1) if natural_start(units, s) and lo <= dur(s, e) <= hi]
        if starts:
            s = min(starts, key=lambda s: abs(dur(s, e) - pref))
            found.append((s, e, "payoff_late" if k == 0 else "payoff_then_reaction"))
    # hook-first: start at (or just before) the moment, run forward to a natural end
    for s in range(a, max(-1, a - 3), -1):
        if natural_start(units, s):
            ends_f = [e for e in range(s, n) if natural_end(units, e) and lo <= dur(s, e) <= hi]
            if ends_f:
                found.append((s, min(ends_f, key=lambda e: abs(dur(s, e) - pref)), "hook_first"))
            break
    seen, out = set(), []
    for s, e, label in found:
        if (s, e) not in seen:
            seen.add((s, e)); out.append((s, e, label))
    return out[:3]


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
    if not natural_start(units, a): pen.append((8, "starts mid-thought"))
    if not seg[-1]["text"].endswith(_TERMINAL):
        pen.append((8, "no clear ending (last line lacks closing punctuation)"))
    return {"hard": hard, "penalties": pen,
            "metrics": {"duration": round(dur, 2), "speech_ratio": round(ratio, 2), "max_gap": round(max_gap, 2)}}


# ================================================================ pass 3: evaluate each candidate separately
def eval_schema(n: int) -> dict:
    sc = {"type": "integer", "minimum": 0, "maximum": 10}
    return {"type": "object",
            "required": ["what_happens", "hook_line", "payoff_line", "payoff", "standalone", "scores", "verdict",
                         "reject_reason"],
            "properties": {
                "what_happens": {"type": "string", "maxLength": 200},
                "hook_line": {"type": "integer", "minimum": 0, "maximum": n},
                "payoff_line": {"type": "integer", "minimum": 0, "maximum": n},
                "payoff": {"type": "string", "maxLength": 160},
                "standalone": {"type": "boolean"},
                "scores": {"type": "object", "required": list(EVAL_KEYS), "properties": {k: sc for k in EVAL_KEYS}},
                "verdict": {"type": "string", "enum": ["KEEP", "REJECT"]},
                "reject_reason": {"type": "string", "enum": list(REJECT_REASONS)}}}


EVAL_SYSTEM = ("You are a strict editor deciding whether a transcript excerpt works as a standalone short video. "
               "Most excerpts do NOT. Judge only from the lines given; never invent content. Reply with JSON only.")


def eval_messages(lines: str, n: int, duration: float) -> list[dict]:
    user = (
        f"Excerpt ({duration:.0f} seconds, {n} numbered lines):\n{lines}\n\n"
        "Answer in this order:\n"
        "- what_happens: one plain sentence describing what actually happens.\n"
        "- hook_line: number of a line in the first 3 lines that makes a viewer want to keep watching, or 0 if none.\n"
        "- payoff_line: number of the line where the excerpt PAYS OFF (punchline, reveal, resolution, a conclusion "
        "that answers the setup), or 0 if there is no clear payoff. The payoff must come in the second half.\n"
        "- payoff: what the payoff is, in your own words, or \"none\".\n"
        "- standalone: true only if a stranger would understand it without the rest of the video.\n"
        "- scores 0-10 for hook, payoff, standalone, interest. 0-2 = absent, 3-5 = weak, 6-8 = solid, 9-10 = "
        "exceptional and rare. Be harsh.\n"
        "- verdict: KEEP only if there is a clear payoff and it works alone; otherwise REJECT.\n"
        "- reject_reason: none (if KEEP), or no_payoff, needs_context, chatter, filler_thanks, incoherent, boring, other.\n"
        "Thank-yous, shout-outs, reading chat or donations, greetings, rambling, repeated phrases and setup without "
        "payoff must be REJECTED.")
    return [{"role": "system", "content": EVAL_SYSTEM}, {"role": "user", "content": user}]


def parse_eval(obj, n: int) -> dict:
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    for k in ("hook_line", "payoff_line"):
        if not _int(obj[k]) or not 0 <= obj[k] <= n:
            raise ValueError(f"{k} must be an integer 0..{n}")
    sc = obj["scores"]
    for k in EVAL_KEYS:
        if not _int(sc[k]) or not 0 <= sc[k] <= 10:
            raise ValueError(f"score '{k}' must be an integer 0-10")
    if obj["verdict"] not in ("KEEP", "REJECT") or obj["reject_reason"] not in REJECT_REASONS:
        raise ValueError("bad verdict / reject_reason")
    if not isinstance(obj["standalone"], bool):
        raise ValueError("standalone must be true/false")
    return {"what_happens": str(obj["what_happens"]).strip(), "hook_line": obj["hook_line"],
            "payoff_line": obj["payoff_line"], "payoff": str(obj["payoff"]).strip(), "standalone": obj["standalone"],
            "scores": {k: sc[k] for k in EVAL_KEYS}, "verdict": obj["verdict"], "reject_reason": obj["reject_reason"]}


def eval_score(scores: dict) -> float:
    return round(10 * sum(EVAL_WEIGHTS[k] * scores[k] for k in EVAL_KEYS), 1)


def gate(ev: dict, n_lines: int, clip_text: str, hc: dict) -> tuple[list[str], list[str]]:
    """Verify the model's verdict in code. Returns (hard_fails, soft_fails); soft = only score thresholds missed."""
    hard, soft = [], []
    if ev["verdict"] != "KEEP":
        hard.append(f"evaluator rejected: {ev['reject_reason']}")
    if ev["payoff_line"] < 1 or ev["payoff"].lower() in ("", "none", "n/a"):
        hard.append("no payoff identified")
    elif ev["payoff_line"] < (n_lines + 1) / 2:
        hard.append(f"payoff (line {ev['payoff_line']}/{n_lines}) is not in the second half")
    elif ungrounded(ev["payoff"], content_words(clip_text), 0.5):
        hard.append("claimed payoff is not supported by the transcript")
    if not ev["standalone"]:
        hard.append("does not stand alone")
    if ev["scores"]["payoff"] < hc["min_payoff"]: soft.append(f"payoff score {ev['scores']['payoff']} < {hc['min_payoff']}")
    if ev["scores"]["hook"] < hc["min_hook"]: soft.append(f"hook score {ev['scores']['hook']} < {hc['min_hook']}")
    if ev["scores"]["standalone"] < hc["min_standalone"]:
        soft.append(f"standalone score {ev['scores']['standalone']} < {hc['min_standalone']}")
    return hard, soft


def evaluate(llm, units: list[dict], a: int, b: int, hc: dict) -> dict:
    seg = units[a:b + 1]
    t0 = seg[0]["start"]
    lines = "\n".join(f"[{k}] ({_ts(u['start'] - t0)}) {u['text'][:300]}" for k, u in enumerate(seg, 1))
    n = len(seg)
    ev, notes = call_json(llm, eval_messages(lines, n, seg[-1]["end"] - t0), eval_schema(n),
                          lambda o: parse_eval(o, n), max_tokens=380)
    ev["notes"] = notes
    return ev


def _summary(c: dict) -> dict:
    return {"id": c["id"], "start": c["start"], "end": c["end"], "duration": c["duration"], "status": c["status"],
            "rank": c.get("rank"), "score": c["final_score"], "title": c["title"], "reason": c["reject_reason"],
            "kind": c["moment"]["kind"]}


# ================================================================ selection
def _words(text: str) -> set:
    return set(re.findall(r"\w+", text.lower()))


def select(cands: list[dict], hc: dict) -> None:
    """Rank survivors by final score; drop overlapping / near-duplicate ones; mark selected/reserve. Mutates `status`."""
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


# ================================================================ orchestration
def analyse(segments: list[dict], video_duration: float, has_audio: bool, hc: dict, llm, model_key: str,
            progress: Optional[Callable[[float], None]] = None) -> dict:
    units, stats = clean_segments(segments)
    words = sum(len(u["text"].split()) for u in units)
    if stats["speech_seconds"] < hc["min_speech_s"] or (words < 40 and sum(len(u["text"]) for u in units) < 120):
        raise HighlightError(
            f"Not enough speech to analyse ({stats['speech_seconds']:.0f}s of speech, {words} words after dropping "
            f"{stats['dropped_segments']} non-speech/repeated segments). Transcript-based clipping needs talking.")
    prog = lambda f: progress(min(1.0, f)) if progress else None

    # ---- pass 1: scan
    windows = make_windows(units, hc["window_chars"], hc["window_overlap_units"])
    raw_moments, window_log, failed = [], [], 0
    for w, (lo, hi) in enumerate(windows):
        lines = "\n".join(_line(u) for u in units[lo:hi + 1])
        live.set_task(f"Scanning the transcript for striking moments (part {w + 1}/{len(windows)}, "
                      f"{_ts(units[lo]['start'])}-{_ts(units[hi]['end'])})")
        try:
            ms, notes = call_json(llm, scan_messages(lines, hc["max_moments_per_window"]),
                                  scan_schema(hc["max_moments_per_window"], lo, hi),
                                  lambda o: parse_moments(o, lo, hi), max_tokens=500)
            window_log.append({"window": [lo, hi], "moments": len(ms), "notes": notes}); raw_moments += ms
        except (HighlightError, LLMError) as e:
            failed += 1; window_log.append({"window": [lo, hi], "error": str(e)}); log.warning("scan %d..%d: %s", lo, hi, e)
        prog(0.25 * (w + 1) / len(windows))
    if failed == len(windows):
        raise HighlightError("The model produced no usable output for any part of the transcript. "
                             "See logs; try --model qwen2.5-3b or --debug.")
    moments = merge_moments(raw_moments, units, hc["moment_merge_s"])
    live.emit("moments", items=[{"time": units[m["line_id"]]["start"], "kind": m["kind"], "why": m["why"],
                                 "strength": m["strength"]} for m in moments])

    # ---- pass 2: generate candidates around moments (no LLM)
    cands, seen = [], set()
    for m in sorted(moments, key=lambda m: -m["strength"]):
        for a, b, label in build_variants(units, m["line_id"], hc)[:hc["variants_per_moment"]]:
            if (a, b) in seen:
                continue
            seen.add((a, b))
            chk = check_clip(units, a, b, video_duration, has_audio, hc)
            seg = units[a:b + 1]
            cid = "c" + hashlib.sha1(f"{seg[0]['start']:.2f}-{seg[-1]['end']:.2f}".encode()).hexdigest()[:8]
            cands.append({
                "id": cid, "start": round(seg[0]["start"], 2), "end": round(seg[-1]["end"], 2),
                "duration": chk["metrics"]["duration"], "unit_range": [a, b], "variant": label,
                "moment": {k: m[k] for k in ("line_id", "kind", "why", "strength", "sightings")},
                "penalties": [{"points": x, "why": y} for x, y in chk["penalties"]], "metrics": chk["metrics"],
                "transcript": " ".join(u["text"] for u in seg), "title": "", "hook": "", "reason": "", "scores": {},
                "model_score": None, "final_score": 0.0, "evaluation": None,
                "status": "rejected" if chk["hard"] else "pending", "reject_reason": "; ".join(chk["hard"]) or None})

    for c in cands:
        live.emit("candidate", c=_summary(c))

    # ---- pass 3: evaluate each surviving candidate separately (budgeted, strongest moments first)
    queue = [c for c in cands if c["status"] == "pending"][:hc["max_evaluations"]]
    for c in cands:
        if c["status"] == "pending" and c not in queue:
            c["status"], c["reject_reason"] = "rejected", "not evaluated (evaluation budget reached)"
    for k, c in enumerate(queue):
        a, b = c["unit_range"]
        live.set_task(f"Judging candidate {k + 1}/{len(queue)} ({_ts(c['start'])}-{_ts(c['end'])}, "
                      f"{c['moment']['kind'].replace('_', ' ')})")
        try:
            ev = evaluate(llm, units, a, b, hc)
        except (HighlightError, LLMError) as e:
            c["status"], c["reject_reason"] = "rejected", f"evaluation failed: {e}"; log.warning("eval %s: %s", c["id"], e)
            live.emit("candidate", c=_summary(c))
            prog(0.25 + 0.75 * (k + 1) / len(queue)); continue
        hard, soft = gate(ev, b - a + 1, c["transcript"], hc)
        score = eval_score(ev["scores"])
        pen = sum(p["points"] for p in c["penalties"])
        seg = units[a:b + 1]
        c.update(evaluation={**ev, "hard_fails": hard, "soft_fails": soft}, scores=ev["scores"], model_score=score,
                 final_score=max(0.0, round(score - pen, 1)), title=ev["what_happens"][:100],
                 hook=seg[ev["hook_line"] - 1]["text"] if ev["hook_line"] else "",
                 reason=ev["payoff"] if ev["payoff"].lower() != "none" else ev["what_happens"])
        if hard:
            c["status"], c["reject_reason"] = "rejected", "; ".join(hard)
        elif soft or c["final_score"] < hc["min_score"]:
            near = c["final_score"] >= hc["min_score"] - 10
            c["status"] = "borderline" if near else "rejected"
            c["reject_reason"] = "; ".join(soft) or f"score {c['final_score']} below {hc['min_score']}"
        else:
            c["status"] = "valid"
        live.emit("candidate", c=_summary(c))
        prog(0.25 + 0.75 * (k + 1) / len(queue))
    select(cands, hc)
    for c in cands:
        live.emit("candidate", c=_summary(c))
    cands.sort(key=lambda c: ({"selected": 0, "reserve": 1, "borderline": 2, "dropped": 3, "rejected": 4}.get(c["status"], 5),
                              c.get("rank") or 10_000, -c["final_score"]))
    n_sel = sum(c["status"] == "selected" for c in cands)
    return {"schema": 2, "model": model_key, "speech": stats, "windows": window_log, "moments": moments,
            "candidates": cands, "selected": n_sel,
            "evaluated": len(queue),
            "note": "Scores are estimated content quality, not predicted views. Fewer clips than requested is normal; "
                    "0 means nothing cleared the quality bar." if n_sel == 0 else
                    "Scores are estimated content quality, not predicted views."}
