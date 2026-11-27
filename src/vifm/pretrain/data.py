"""Resumable token stream over a flat uint16 memmap (review 01, §4.2).

The batch for a global step depends only on (seed, step), so resuming after a
Colab disconnect is exact and needs no loader state.
"""
from __future__ import annotations

import numpy as np
import torch


class TokenStream:
    def __init__(self, path: str, seq_len: int, batch_size: int, seed: int = 0):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len, self.batch_size = seq_len, batch_size
        n_windows = (len(self.tokens) - 1) // seq_len
        if n_windows < 1:
            raise ValueError("token file shorter than one window")
        self.order = np.random.default_rng(seed).permutation(n_windows)

    def window_ids(self, step: int) -> np.ndarray:
        start = (step * self.batch_size) % len(self.order)
        return np.take(self.order, np.arange(start, start + self.batch_size), mode="wrap")

    def batch(self, step: int):
        idx = self.window_ids(step)
        rows = np.stack([self.tokens[i * self.seq_len: i * self.seq_len + self.seq_len + 1] for i in idx])
        return (torch.from_numpy(rows[:, :-1].astype(np.int64)),
                torch.from_numpy(rows[:, 1:].astype(np.int64)))


def write_tokens(path: str, ids) -> None:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.min() < 0 or arr.max() > np.iinfo(np.uint16).max:
        raise ValueError("token ids must fit in uint16 (vocab <= 65,535)")
    arr.astype(np.uint16).tofile(path)
