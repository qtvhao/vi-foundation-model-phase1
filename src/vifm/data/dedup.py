"""MinHash-LSH near-duplicate detection on syllable 5-grams (review 01, §4.4).

16 bands x 8 rows: candidate threshold ~0.71 Jaccard, catches ~95% of pairs at
s >= 0.8. Reference implementation and test oracle; use a compiled tool with the
same shingling and parameters for tens of millions of documents.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

from .normalize import match_key

NUM_PERM, BANDS, ROWS = 128, 16, 8
_P = np.uint64((1 << 31) - 1)  # Mersenne prime; a*x < 2^62 fits in uint64
_rng = np.random.default_rng(1234)
_A = _rng.integers(1, int(_P), NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, int(_P), NUM_PERM, dtype=np.uint64)


def shingles(text: str, k: int = 5) -> set[int]:
    toks = match_key(text).split()  # Vietnamese: space-separated syllables
    grams = (" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1)))
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") % int(_P)
            for g in grams}


def minhash(sh: set[int]) -> np.ndarray:
    x = np.fromiter(sh, dtype=np.uint64)
    return ((_A[:, None] * x[None, :] + _B[:, None]) % _P).min(axis=1)


def estimated_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float((a == b).mean())


def candidate_pairs(signatures: dict[str, np.ndarray]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for b in range(BANDS):
        buckets: dict[bytes, list[str]] = defaultdict(list)
        for doc_id, sig in signatures.items():
            buckets[sig[b * ROWS:(b + 1) * ROWS].tobytes()].append(doc_id)
        for ids in buckets.values():
            pairs.update((a, c) for i, a in enumerate(ids) for c in ids[i + 1:])
    return pairs


def dedup(docs: dict[str, str], threshold: float = 0.7) -> dict[str, str]:
    """Keep one document per near-duplicate cluster (the longest), via union-find."""
    sigs = {k: minhash(shingles(v)) for k, v in docs.items()}
    parent = {k: k for k in docs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in candidate_pairs(sigs):
        if estimated_jaccard(sigs[a], sigs[b]) >= threshold:
            parent[find(a)] = find(b)
    clusters: dict[str, list[str]] = defaultdict(list)
    for k in docs:
        clusters[find(k)].append(k)
    keep = {max(ids, key=lambda i: len(docs[i])) for ids in clusters.values()}
    return {k: docs[k] for k in docs if k in keep}
