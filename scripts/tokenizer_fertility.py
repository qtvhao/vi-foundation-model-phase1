"""Measure tokenizer efficiency on Vietnamese text and how numbers are split.

Review 01 (F9): ``text.split()`` units in Vietnamese are SYLLABLES, not words
("mô hình" is one word, two syllables), so we report tokens per 1,000 syllables
and UTF-8 bytes per token. Use >= 5 MB of held-out text per domain (news,
Wikipedia, forum, legal); the bundled data/vi_sample.txt is only a smoke test.

BPB/bytes-per-token are comparable across tokenizers WITHIN a language, never
across languages (Vietnamese letters with diacritics take 2-3 UTF-8 bytes).

Usage:
    pip install transformers
    python scripts/tokenizer_fertility.py --text data/vi_sample.txt \
        --tokenizers <hf-tokenizer-id-1> <hf-tokenizer-id-2>
"""
from __future__ import annotations

import argparse
import json
import unicodedata

# Includes Vietnamese number formatting: '.' thousands separator, ',' decimal mark.
NUMBERS = ["8139881", "8.139.881", "5003", "1627", "123456789012", "3,14", "3.14159", "2026"]


def stats(tokenizer, text: str) -> dict:
    text = unicodedata.normalize("NFC", text)
    syllables = len(text.split())
    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    return {"syllables": syllables, "bytes": n_bytes, "tokens": n_tokens,
            "tokens_per_1000_syllables": 1000 * n_tokens / max(1, syllables),
            "bytes_per_token": n_bytes / max(1, n_tokens)}


def number_splits(tokenizer) -> dict:
    return {n: tokenizer.tokenize(n) for n in NUMBERS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--tokenizers", nargs="+", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer  # imported late so --help works without it

    text = open(args.text, encoding="utf-8").read()
    out = {}
    for name in args.tokenizers:
        tok = AutoTokenizer.from_pretrained(name)
        out[name] = {**stats(tok, text), "number_splits": number_splits(tok)}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
