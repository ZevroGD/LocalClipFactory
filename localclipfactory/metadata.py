"""YouTube metadata from the clip transcript, using the same local LLM. Output is validated and *grounded*:
words in the title/description/hashtags must come from the transcript or the source video's own title/channel,
otherwise we retry once and then fall back to deterministic text and flag the clip for review."""
import json
import re
from typing import Optional

STOP = set("""the and for that this with have from your you are was were will what when where which their there about
into just like they them then than been being also very more most some such only over make made does done dont
can't cant its it's who how why not but all any out our get got one two""".split())
ALLOWED_TAGS = {"shorts", "clips", "highlights", "short"}


def schema(cfg_md: dict) -> dict:
    return {"type": "object", "required": ["title", "summary", "hashtags", "pinned_comment"], "properties": {
        "title": {"type": "string", "maxLength": cfg_md["title_max"]},
        "summary": {"type": "string", "maxLength": 400},
        "hashtags": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 30}},
        "pinned_comment": {"type": "string", "maxLength": 200}}}


SYSTEM = ("You write YouTube Shorts metadata. Use ONLY facts stated in the transcript. Never invent names, numbers, "
          "events or claims, and no clickbait that the clip does not deliver. Write in the transcript's language. "
          "Reply with JSON only.")


def build_messages(ctx: dict) -> list[dict]:
    user = (f"Source video title: {ctx['source_title']}\nChannel: {ctx['channel'] or 'unknown'}\n"
            f"Clip length: {ctx['duration']:.0f}s (from {ctx['start']:.0f}s to {ctx['end']:.0f}s of the source)\n"
            f"Earlier rough suggestion (may be wrong): {ctx['hint']}\n\nClip transcript:\n{ctx['transcript'][:1800]}\n\n"
            f"Write: title (specific and accurate, at most 70 characters), summary (1-2 plain sentences describing "
            f"what happens, no hype), hashtags (3-5 relevant topic words, no spaces), pinned_comment (one short "
            f"friendly line or question about the clip; empty string if nothing fits).")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def content_words(text: str) -> set:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) >= 4 and w not in STOP and not w.isdigit()}


def ungrounded(text: str, allowed: set, threshold: float = 0.6) -> list[str]:
    """Content words of `text` missing from `allowed`; empty list if enough of them are grounded."""
    words = content_words(text)
    if not words:
        return []
    missing = sorted(w for w in words if not any(w == a or (len(w) >= 5 and (w[:5] in a or a.startswith(w[:5])))
                                                  for a in allowed))
    return missing if len(words) - len(missing) < threshold * len(words) else []


def clean_title(t: str, limit: int) -> str:
    t = re.sub(r"#\w+", "", t).strip().strip("\"'“”`").strip()
    t = " ".join(t.split())
    if len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0].rstrip(",;:-")
    return t


def clean_tags(tags: list, allowed: set, limit: int) -> tuple[list[str], list[str]]:
    keep, dropped, seen = [], [], set()
    for raw in tags:
        tag = re.sub(r"[^\w]", "", str(raw).lstrip("#"), flags=re.U)
        if len(tag) < 2 or tag.lower() in seen:
            continue
        seen.add(tag.lower())
        words = {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|\w+", tag)} | {tag.lower()}
        if tag.lower() in ALLOWED_TAGS or any(any(w[:5] == a[:5] and len(w) >= 3 for a in allowed) for w in words if len(w) >= 3):
            keep.append("#" + tag)
        else:
            dropped.append(tag)
    return keep[:limit], dropped


def fallback_title(ctx: dict, limit: int) -> str:
    first = re.split(r"(?<=[.!?])\s", ctx["transcript"].strip())[0]
    return clean_title(first if len(first) >= 12 else ctx["transcript"], min(limit, 70))


def generate(llm, ctx: dict, cfg_md: dict) -> dict:
    """ctx: source_title, channel, source_url, transcript, hint, duration, start, end."""
    allowed = content_words(" ".join([ctx["transcript"], ctx["source_title"] or "", ctx["channel"] or ""]))
    msgs, notes, result = build_messages(ctx), [], None
    for attempt in range(2):
        raw = llm.chat(msgs, schema(cfg_md), max_tokens=450, temperature=None if attempt == 0 else 0.0)
        try:
            obj = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())
            title = clean_title(str(obj["title"]), cfg_md["title_max"])
            summary = " ".join(str(obj["summary"]).split())
            tags_in, pin = list(obj["hashtags"]), " ".join(str(obj["pinned_comment"]).split())
            if not title or not summary:
                raise ValueError("empty title or summary")
        except (ValueError, KeyError, TypeError) as e:
            notes.append(f"attempt {attempt + 1}: invalid output ({e})")
            msgs += [{"role": "assistant", "content": raw[:1500]},
                     {"role": "user", "content": f"Invalid: {e}. Reply again with only valid JSON."}]
            continue
        bad = ungrounded(title, allowed) + ungrounded(summary, allowed)
        if bad:
            notes.append(f"attempt {attempt + 1}: words not found in the transcript: {', '.join(bad[:8])}")
            msgs += [{"role": "assistant", "content": raw[:1500]},
                     {"role": "user", "content": "The title/summary contain words that are not in the transcript "
                                                 f"({', '.join(bad[:8])}). Rewrite using only what the transcript says."}]
            continue
        result = (title, summary, tags_in, pin)
        break
    flags = []
    if result is None:
        title = ctx["hint"] if ctx["hint"] and not ungrounded(ctx["hint"], allowed) else fallback_title(ctx, cfg_md["title_max"])
        summary, tags_in, pin = "", [], ""
        flags.append("metadata fallback: model output was invalid or not grounded in the transcript")
    else:
        title, summary, tags_in, pin = result
    if pin and ungrounded(pin, allowed):
        pin = ""
    tags, dropped = clean_tags(tags_in, allowed, cfg_md["max_hashtags"])
    if cfg_md["add_shorts_tag"] and "#shorts" not in [t.lower() for t in tags]:
        tags.append("#Shorts")
    lines = [summary] if summary else []
    credit = f"Clipped from: {ctx['source_title']}" + (f" ({ctx['channel']})" if ctx["channel"] else "")
    if ctx["source_url"].startswith("http"):
        credit += f"\n{ctx['source_url']}"
    description = "\n\n".join(lines + [credit, " ".join(tags)]).strip()
    return {"title": title, "description": description, "summary": summary, "hashtags": tags,
            "pinned_comment": pin or None, "dropped_hashtags": dropped, "notes": notes, "flags": flags,
            "grounded": result is not None}
