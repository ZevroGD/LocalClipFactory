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


SYSTEM = ("You are a strict quality reviewer for YouTube Shorts clips. Judge only from the transcript and metadata "
          "given. Reject clips that need missing context, are incoherent, are mostly noise or shouting, or whose "
          "title does not match the content. Reply with JSON only.")


def schema() -> dict:
    sc = {"type": "integer", "minimum": 0, "maximum": 10}
    return {"type": "object", "required": ["decision", "scores", "reasoning"], "properties": {
        "decision": {"type": "string", "enum": list(DECISIONS)},
        "scores": {"type": "object", "required": list(QC_KEYS), "properties": {k: sc for k in QC_KEYS}},
        "reasoning": {"type": "string", "maxLength": 400}}}


def model_review(llm, transcript: str, meta: dict, det: dict) -> dict:
    issues = "; ".join(det["soft"] + det["hard"]) or "none"
    user = (f"Clip transcript:\n{transcript[:1800]}\n\nTitle: {meta['title']}\nDescription: {meta['summary'] or '(none)'}\n"
            f"Automatic checks found: {issues}\n\nScore 0-10: hook (strong opening), context (understandable alone), "
            f"interest, ending (satisfying, not abrupt), metadata_relevance (title/description match the content). "
            f"Then decide ACCEPT, REJECT or NEEDS_REVIEW and explain briefly. Be critical.")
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


def decide(det: dict, review: dict | None) -> tuple[str, list[str]]:
    reasons = []
    if det["hard"]:
        return "REJECT", det["hard"]
    if review and review["decision"] == "REJECT":
        return "REJECT", ["model review: " + review["reasoning"]]
    flags = list(det["soft"])
    if review:
        if review["decision"] == "NEEDS_REVIEW":
            flags.append("model review: " + review["reasoning"])
        elif review["scores"] and min(review["scores"].values()) <= 3:
            flags.append("model accepted but gave a very low score: " + review["reasoning"])
    return ("NEEDS_REVIEW", flags) if flags else ("ACCEPT", reasons)
