"""Train/eval contamination check for gate G7 (review 01, §4.5).

13-gram overlap on ``match_key``-normalised text. Items shorter than 13
syllables (e.g. generated arithmetic prompts) are checked by exact normalised
string. Policy: drop contaminated items from the EVAL set and report clean-subset
scores; never edit the training run.
"""
from __future__ import annotations

import json
from typing import Iterable

from vifm.data.normalize import match_key


def ngrams(text: str, n: int = 13) -> set[str]:
    t = match_key(text).split()
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}


def build_eval_index(eval_texts: dict[str, str], n: int = 13):
    index: dict[str, set[str]] = {}
    exact: dict[str, set[str]] = {}
    for item_id, text in eval_texts.items():
        grams = ngrams(text, n)
        if grams:
            for g in grams:
                index.setdefault(g, set()).add(item_id)
        else:
            exact.setdefault(match_key(text), set()).add(item_id)
    return index, exact


def scan_shard(lines: Iterable[str], index, exact, n: int = 13) -> set[str]:
    hit: set[str] = set()
    for line in lines:
        for g in ngrams(line, n):
            hit |= index.get(g, set())
        key = match_key(line)
        for short, ids in exact.items():
            if short and short in key:
                hit |= ids
    return hit


def report(eval_sets: dict[str, dict[str, str]], shards: dict[str, Iterable[str]], n: int = 13) -> dict:
    out = {}
    for name, items in eval_sets.items():
        index, exact = build_eval_index(items, n)
        hits: set[str] = set()
        for lines in shards.values():
            hits |= scan_shard(lines, index, exact, n)
        out[name] = {"items": len(items), "contaminated": sorted(hits), "clean": len(items) - len(hits)}
    return out


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Contamination report: eval JSONL files vs training text files.")
    ap.add_argument("--eval", nargs="+", required=True, help="JSONL with 'prompt' fields")
    ap.add_argument("--train", nargs="+", required=True, help="plain-text training shards")
    a = ap.parse_args()
    evals = {}
    for path in a.eval:
        with open(path, encoding="utf-8") as f:
            evals[path] = {str(i): json.loads(l)["prompt"] for i, l in enumerate(f) if l.strip()}
    shards = {p: open(p, encoding="utf-8") for p in a.train}
    print(json.dumps(report(evals, shards), ensure_ascii=False, indent=2))
