"""Vietnamese text normalisation (review 01, §4.4).

``nfc`` is applied to ALL training text. ``match_key`` is used ONLY to build
dedup and contamination keys: it also lowercases, collapses whitespace and maps
old-style tone placement (hoà, thuỷ) to new-style (hòa, thủy), so the same word
written two ways matches.
"""
from __future__ import annotations

import re
import unicodedata

_TONE_FIX = {"oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
             "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
             "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy"}  # extend from a word list
_TONE_RE = re.compile("|".join(_TONE_FIX))
_WS = re.compile(r"\s+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def match_key(text: str) -> str:
    t = _TONE_RE.sub(lambda m: _TONE_FIX[m.group(0)], nfc(text).lower())
    return _WS.sub(" ", t).strip()
