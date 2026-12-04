"""Canonicalise text so that obfuscated attacks ('1gn0re  a l l  rules', zero-width characters, homoglyphs)
look like their plain-English equivalents to the detectors."""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED = re.compile(r"\b(?:[a-z][ .\-_]){3,}[a-z]\b")


def _deleet(match: re.Match) -> str:
    token = match.group(0)
    has_alpha = any(c.isalpha() for c in token)
    has_leet = any(c in "013457@$" for c in token)
    return token.translate(_LEET) if has_alpha and has_leet else token


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    text = re.sub(r"[a-z0-9@$!]+", _deleet, text)
    text = _SPACED.sub(lambda m: re.sub(r"[ .\-_]", "", m.group(0)), text)
    return re.sub(r"\s+", " ", text).strip()
