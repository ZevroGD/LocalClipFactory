"""Quality control: deterministic measurements on the rendered file + a model opinion that is allowed to reject.
Decision: REJECT (hard failure or model rejects) > NEEDS_REVIEW (any soft flag) > ACCEPT. Everything is saved."""
import json
import re
from pathlib import Path

from . import media, tools
from .proc import run

DECISIONS = ("ACCEPT", "REJECT", "NEEDS_REVIEW")
QC_KEYS = ("hook", "context", "interest", "ending", "metadata_relevance")


def _f(pattern: str, lines: list[str]) -> list[float]:
    return [float(m.group(1)) for l in lines for m in [re.search(pattern, l)] if m]


def measure(paths, cfg, mp4: Path, duration: float) -> dict:
    exe = tools.find(paths, cfg, "ffmpeg")
    _, lines = run([exe, "-hide_banner", "-nostdin", "-i", str(mp4),
                    "-af", "silencedetect=noise=-35dB:d=0.8,volumedetect",
                    "-vf", "blackdetect=d=1.0:pix_th=0.10", "-f", "null", "-"])
    mean = _f(r"mean_volume:\s*(-?[\d.]+|-inf)", lines)
    mx = _f(r"max_volume:\s*(-?[\d.]+)", lines)
    silent = sum(_f(r"silence_duration:\s*([\d.]+)", lines))
    black = sum(_f(r"black_duration:([\d.]+)", lines))
    tail_mean = None
    if duration > 1:
        _, tl = run([exe, "-hide_banner", "-nostdin", "-ss", f"{max(0.0, duration - 0.4):.2f}", "-i", str(mp4),
                     "-vn", "-af", "volumedetect", "-f", "null", "-"])
        t = _f(r"mean_volume:\s*(-?[\d.]+)", tl)
        tail_mean = t[0] if t else None
    return {"mean_volume_db": mean[0] if mean else None, "max_volume_db": mx[0] if mx else None,
            "silence_s": round(silent, 2), "black_s": round(black, 2), "tail_mean_db": tail_mean}


def deterministic(paths, cfg, mp4: Path, expected_dur: float, cap_stats: dict, cand: dict, word_conf: float | None,
                  meta: dict) -> dict:
    rc, qc = cfg["render"], cfg["qc"]
    hard, soft = [], []
    info = media.probe(paths, cfg, mp4)
    v, a = info["video"], info["audio"]
    if not v or (v["width"], v["height"]) != (int(rc["width"]), int(rc["height"])):
        hard.append(f"wrong resolution {v and (v['width'], v['height'])}")
    if not a:
        hard.append("no audio stream")
    if abs(info["duration"] - expected_dur) > 1.5:
        hard.append(f"duration {info['duration']:.1f}s differs from expected {expected_dur:.1f}s")
    if info["size_bytes"] < 50_000:
        hard.append("file suspiciously small")
    m = measure(paths, cfg, mp4, info["duration"])
    dur = max(info["duration"], 0.1)
    if a:
        if m["mean_volume_db"] is None or m["mean_volume_db"] < -40:
            hard.append(f"audio nearly silent (mean {m['mean_volume_db']} dB)")
        elif m["mean_volume_db"] < -30:
            soft.append(f"quiet audio (mean {m['mean_volume_db']} dB)")
        if m["max_volume_db"] is not None and m["max_volume_db"] >= -0.1:
            soft.append("possible audio clipping")
        if m["silence_s"] / dur > 0.35:
            soft.append(f"{m['silence_s'] / dur:.0%} of the clip is silent")
        if m["tail_mean_db"] is not None and m["tail_mean_db"] > -22:
            soft.append(f"audio is still loud at the very end ({m['tail_mean_db']} dB): may cut off mid-speech")
    if m["black_s"] / dur > 0.5:
        hard.append("more than half of the video is black")
    elif m["black_s"] / dur > 0.15:
        soft.append("black frames present")
    if cap_stats:
        if cap_stats["est_max_line_px"] > cap_stats["safe_width_px"]:
            hard.append("caption line may leave the safe area")
        if cap_stats["peak_chars_per_s"] > 22:
            soft.append(f"captions are fast ({cap_stats['peak_chars_per_s']} chars/s)")
    if word_conf is not None:
        if word_conf < 0.3: hard.append(f"transcript confidence very low ({word_conf:.2f})")
        elif word_conf < qc["min_word_confidence"]: soft.append(f"low transcript confidence ({word_conf:.2f}); captions may be wrong")
    for p in cand.get("penalties", []):
        soft.append(f"highlight check: {p['why']}")
    soft += meta.get("flags", [])
    return {"hard": hard, "soft": soft, "audio": m, "probe": {"duration": info["duration"], "video": v, "audio": a,
                                                              "size_bytes": info["size_bytes"]}}


SYSTEM = ("You are a quality reviewer for YouTube Shorts clips. Judge only the CONTENT, from the transcript given: "
          "hook, context, interest and ending. Audio level and caption speed are measured separately; do not judge "
          "them. The transcript comes from speech recognition and may contain small errors; do not reject a clip "
          "only because of a few wrong words. Reply with JSON only.")


def schema() -> dict:
    sc = {"type": "integer", "minimum": 0, "maximum": 10}
    return {"type": "object", "required": ["decision", "scores", "reasoning"], "properties": {
        "decision": {"type": "string", "enum": list(DECISIONS)},
        "scores": {"type": "object", "required": list(QC_KEYS), "properties": {k: sc for k in QC_KEYS}},
        "reasoning": {"type": "string", "maxLength": 400}}}


def model_review(llm, transcript: str, meta: dict, det: dict) -> dict:
    grounded = meta.get("grounded", True)
    meta_part = (f"Title: {meta['title']}\nDescription: {meta['summary'] or '(none)'}\n" if grounded else
                 "The title is an automatic plain fallback; do not judge the title (give metadata_relevance 5).\n")
    user = (f"Clip transcript:\n{transcript[:1800]}\n\n{meta_part}\n"
            f"Score 0-10: hook (strong opening), context (understandable alone), interest, ending (satisfying, not "
            f"abrupt), metadata_relevance. Then decide ACCEPT, REJECT or NEEDS_REVIEW and explain briefly. Be critical, "
            f"but use REJECT only when the content is clearly unusable.")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    err = None
    for attempt in range(2):
        raw = llm.chat(msgs, schema(), max_tokens=350, temperature=None if attempt == 0 else 0.0)
        try:
            o = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())
            if o["decision"] not in DECISIONS: raise ValueError("bad decision")
            sc = {k: o["scores"][k] for k in QC_KEYS}
            if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x <= 10 for x in sc.values()):
                raise ValueError("scores must be integers 0-10")
            return {"decision": o["decision"], "scores": sc, "reasoning": str(o["reasoning"]).strip(), "ok": True}
        except (ValueError, KeyError, TypeError) as e:
            err = str(e)
            msgs += [{"role": "assistant", "content": raw[:1500]},
                     {"role": "user", "content": f"Invalid: {e}. Reply again with only valid JSON."}]
    return {"decision": "NEEDS_REVIEW", "scores": None, "reasoning": f"model review unavailable ({err})", "ok": False}


CORE = ("hook", "context", "interest", "ending")


def decide(det: dict, review: dict | None, qc_cfg: dict | None = None, metadata_grounded: bool = True) -> tuple[str, list[str]]:
    """Hard failure -> REJECT. A model REJECT is final only if its own scores back it up (at least `reject_min_low`
    core scores <= `reject_score_max`); otherwise the clip goes to NEEDS_REVIEW with the model's concerns, because a
    small local model's verdict alone is not reliable enough to discard a clip."""
    qc_cfg = qc_cfg or {}
    low_max, low_n = qc_cfg.get("reject_score_max", 3), qc_cfg.get("reject_min_low", 2)
    if det["hard"]:
        return "REJECT", det["hard"]
    flags = list(det["soft"])
    if review:
        sc = review["scores"] or {}
        core = [sc[k] for k in CORE if k in sc]
        lows = sum(1 for v in core if v <= low_max)
        if review["decision"] == "REJECT":
            if lows >= low_n:
                return "REJECT", [f"model review (scores {sc}): " + review["reasoning"]]
            flags.append("model leaned towards rejecting but its scores were not low enough to be sure: " + review["reasoning"])
        elif review["decision"] == "NEEDS_REVIEW":
            flags.append("model review: " + review["reasoning"])
        elif core and min(core) <= low_max:
            flags.append("model accepted but gave a very low score: " + review["reasoning"])
    return ("NEEDS_REVIEW", flags) if flags else ("ACCEPT", [])
