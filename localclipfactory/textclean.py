"""whisper.cpp special tokens ([_BEG_], [_TT_374], [_SOT_], <|en|> ...) must never reach captions or prompts."""
import re

SPECIAL = re.compile(r"\[_[A-Za-z0-9_]*\]|<\|[^|<>]*\|>")


def is_special(token_text: str) -> bool:
    return SPECIAL.fullmatch(token_text.strip()) is not None


def strip_special(text: str) -> str:
    """Remove special tokens wherever they appear (also glued to a word, e.g. 'world[_TT_374]')."""
    return SPECIAL.sub("", text)
