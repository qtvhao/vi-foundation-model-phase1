"""Measure tokenizer fertility on Vietnamese text and how numbers are split.

Fertility = tokens per 1,000 words. Training compute per word, Mac latency per
word and context usage all scale with it (compute-budget doc, section 5.3).

Usage:
    pip install transformers
    python scripts/tokenizer_fertility.py --text data/vi_sample.txt \
        --tokenizers <hf-tokenizer-id-1> <hf-tokenizer-id-2>
"""
from __future__ import annotations

import argparse
import json

NUMBERS = ["8139881", "5003", "1627", "123456789012", "3.14159", "2026"]


def fertility(tokenizer, text: str) -> dict:
    words = text.split()
    n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    return {"words": len(words), "tokens": n_tokens, "tokens_per_1000_words": 1000 * n_tokens / max(1, len(words))}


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
        out[name] = {**fertility(tok, text), "number_splits": number_splits(tok)}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
