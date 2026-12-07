"""Caption building: transcript words -> short caption events -> ASS (styled) and SRT files.
Timings are relative to the start of the rendered clip. Line length is limited so text stays inside the
Shorts safe area (estimated from font size; exact glyph widths depend on the font)."""
import re
from typing import Optional

from .highlights import _NONSPEECH
from .textclean import strip_special

PRESETS = {
    "classic": dict(size=64, text="#FFFFFF", hl="#FFD400", outline="#000000", outline_w=4, shadow=1, box=False, highlight=False),
    "bold":    dict(size=76, text="#FFE500", hl="#FFFFFF", outline="#000000", outline_w=6, shadow=2, box=False, highlight=False),
    "boxed":   dict(size=60, text="#FFFFFF", hl="#FFD400", outline="#000000", outline_w=14, shadow=0, box=True, highlight=False),
    "karaoke": dict(size=70, text="#FFFFFF", hl="#FFD400", outline="#000000", outline_w=5, shadow=1, box=False, highlight=True),
}
_END = (".", "!", "?", "…", "。", "！", "？")
_NOSPACE_LANGS = {"zh", "ja", "ko", "th"}


def resolve_style(cc: dict) -> dict:
    if cc["preset"] not in PRESETS:
        raise ValueError(f"Unknown caption preset '{cc['preset']}'. Known: {', '.join(PRESETS)}")
    st = dict(PRESETS[cc["preset"]])
    for key, ck in (("size", "size"), ("text", "text_color"), ("hl", "highlight_color"),
                    ("outline", "outline_color"), ("highlight", "word_highlight")):
        if cc.get(ck) is not None:
            st[key] = cc[ck]
    st["font"] = cc["font"]
    return st


def gather_words(transcript: dict, a: float, b: float) -> list[dict]:
    """Words fully inside [a, b] (absolute seconds), skipping non-speech annotations, times relative to a."""
    out = []
    for seg in transcript["segments"]:
        seg_text = strip_special(seg["text"]).strip()
        if seg["end"] <= a - 0.05 or seg["start"] >= b + 0.05 or _NONSPEECH.match(seg_text or "."):
            continue
        words = seg.get("words")
        if not words:                                   # no word timing: spread the segment text by length
            toks = seg_text.split()
            total = sum(len(t) for t in toks) or 1
            t, words = seg["start"], []
            for tok in toks:
                d = (seg["end"] - seg["start"]) * len(tok) / total
                words.append({"word": tok, "start": t, "end": t + d, "p": 1.0}); t += d
        for w in words:
            word = strip_special(w["word"]).strip()           # also repairs transcripts written by older versions
            if word and w["start"] >= a - 0.05 and w["end"] <= b + 0.1:
                out.append({"word": word, "start": max(0.0, w["start"] - a), "end": max(0.0, min(b, w["end"]) - a),
                            "p": w.get("p", 1.0)})
    return out


def _clean(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\\", "/").replace("\n", " ")


def wrap_groups(words: list[str], max_chars: int, joiner: str) -> list[list[int]]:
    """Greedy line wrap; returns word indices per line."""
    groups, cur, cur_len = [], [], 0
    for i, w in enumerate(words):
        add = len(w) + (len(joiner) if cur else 0)
        if cur and cur_len + add > max_chars:
            groups.append(cur); cur, cur_len = [i], len(w)
        else:
            cur.append(i); cur_len += add
    if cur: groups.append(cur)
    return groups


def effective_max_chars(cc: dict, style: dict, width: int, height: int) -> int:
    size = style["size"] * height / 1920
    safe_w = width * (1 - 2 * cc["safe_margin_x"])
    return max(8, min(int(cc["max_chars"]), int(safe_w / (0.6 * size))))


def build_events(words: list[dict], cc: dict, style: dict, width: int, height: int, lang: Optional[str]) -> list[dict]:
    joiner = "" if (lang or "")[:2] in _NOSPACE_LANGS else " "
    max_chars = effective_max_chars(cc, style, width, height)
    events, cur = [], []

    def lines_of(ws): return wrap_groups([w["word"] for w in ws], max_chars, joiner)

    def flush():
        nonlocal cur
        if cur:
            events.append({"words": cur, "start": cur[0]["start"], "end": cur[-1]["end"]}); cur = []

    for w in words:
        if cur:
            gap = w["start"] - cur[-1]["end"]
            if (gap > 0.7 or cur[-1]["word"].endswith(_END) and len(cur) >= 2
                    or w["end"] - cur[0]["start"] > 3.2 or len(lines_of(cur + [w])) > cc["max_lines"]):
                flush()
        cur.append(w)
    flush()
    for i, e in enumerate(events):
        nxt = events[i + 1]["start"] if i + 1 < len(events) else float("inf")
        e["end"] = min(max(e["end"] + 0.25, e["start"] + 0.4), nxt)
        e["groups"] = lines_of(e["words"])
        e["lines"] = [joiner.join(e["words"][i]["word"] for i in g) for g in e["groups"]]
        e["text"] = joiner.join(w["word"] for w in e["words"])
    return events


def _ass_color(hexcolor: str, alpha: int = 0) -> str:
    h = hexcolor.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _t(sec: float) -> str:
    cs = int(round(sec * 100)); h, cs = divmod(cs, 360000); m, cs = divmod(cs, 6000); s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def write_ass(events: list[dict], cc: dict, style: dict, width: int, height: int, lang: Optional[str], path) -> None:
    size = round(style["size"] * height / 1920)
    mlr = int(width * cc["safe_margin_x"]); mv = int(height * (1 - cc["position_y"]))
    outline = round(style["outline_w"] * height / 1920) if not style["box"] else round(style["outline_w"] * height / 1920)
    if style["box"]:
        border, back, outc = 3, _ass_color("#000000", 0x70), _ass_color("#000000", 0x70)
    else:
        border, back, outc = 1, _ass_color("#000000", 0x80), _ass_color(style["outline"])
    primary = _ass_color(style["hl"] if style["highlight"] else style["text"])
    secondary = _ass_color(style["text"])
    joiner = "" if (lang or "")[:2] in _NOSPACE_LANGS else " "
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{style['font']},{size},{primary},{secondary},{outc},{back},-1,0,0,0,100,100,0,0,"
        f"{border},{outline},{style['shadow']},2,{mlr},{mlr},{mv},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    rows = []
    for e in events:
        if style["highlight"]:
            parts, ws = [], e["words"]
            for i, w in enumerate(ws):
                nxt = ws[i + 1]["start"] if i + 1 < len(ws) else e["end"]
                parts.append(f"{{\\k{max(1, int(round((nxt - w['start']) * 100)))}}}{_clean(w['word'])}")
            body = "\\N".join(joiner.join(parts[i] for i in g) for g in e["groups"])
        else:
            body = "\\N".join(_clean(l) for l in e["lines"])
        rows.append(f"Dialogue: 0,{_t(e['start'])},{_t(e['end'])},Default,,0,0,0,,{body}")
    path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")


def _srt_t(sec: float) -> str:
    ms = int(round(sec * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(events: list[dict], path) -> None:
    path.write_text("\n".join(f"{i}\n{_srt_t(e['start'])} --> {_srt_t(e['end'])}\n" + "\n".join(e["lines"]) + "\n"
                              for i, e in enumerate(events, 1)), encoding="utf-8")


def stats(events: list[dict], max_chars: int, style: dict, cc: dict, width: int, height: int) -> dict:
    size = style["size"] * height / 1920
    longest = max((len(l) for e in events for l in e["lines"]), default=0)
    words = sum(len(e["words"]) for e in events)
    span = (events[-1]["end"] - events[0]["start"]) if events else 0
    chars = sum(len(e["text"]) for e in events)
    cps = max((len(e["text"]) / max(e["end"] - e["start"], 0.1) for e in events), default=0)
    return {"events": len(events), "words": words, "max_line_chars": longest, "max_chars_allowed": max_chars,
            "est_max_line_px": round(longest * 0.6 * size), "safe_width_px": round(width * (1 - 2 * cc["safe_margin_x"])),
            "peak_chars_per_s": round(cps, 1), "chars": chars, "span_s": round(span, 1)}
