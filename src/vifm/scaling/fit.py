"""Scaling-law fit L(N, D) = E + A/N^alpha + B/D^beta (review 01, §4.6).

Fitted in log space with a Huber loss over a grid of initialisations. Fit on
HELD-OUT loss per language at the end of each WSD decay branch.

Warning from the review: naive bootstrap intervals are too narrow. Calibrate
them with the backtest (fit S1-S3, predict S4) before pre-registering S5.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _huber(r, delta=1e-3):
    a = np.abs(r)
    return np.where(a < delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))


def fit(N, D, L, inits=None) -> np.ndarray:
    N, D, L = map(lambda v: np.asarray(v, float), (N, D, L))

    def obj(th):
        a, b, e, alpha, beta = th
        pred = logsumexp([a - alpha * np.log(N), b - beta * np.log(D), np.full_like(L, e)], axis=0)
        return _huber(pred - np.log(L)).sum()

    grid = inits or [(a, b, e, 0.3, 0.3) for a in (0, 5, 10) for b in (0, 5, 10) for e in (-1, 0.5)]
    return min((minimize(obj, g, method="L-BFGS-B") for g in grid), key=lambda r: r.fun).x


def predict(th, N, D):
    a, b, e, alpha, beta = th
    return np.exp(a) / np.asarray(N, float) ** alpha + np.exp(b) / np.asarray(D, float) ** beta + np.exp(e)


def bootstrap_interval(N, D, L, N_t, D_t, n_boot=200, seed=0, q=(10, 90)):
    rng = np.random.default_rng(seed)
    N, D, L = map(lambda v: np.asarray(v, float), (N, D, L))
    th0 = fit(N, D, L)
    preds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(L), len(L))
        if len(set(N[i])) >= 3:
            preds.append(predict(fit(N[i], D[i], L[i], inits=[tuple(th0)]), N_t, D_t))
    return float(predict(th0, N_t, D_t)), tuple(float(x) for x in np.percentile(preds, q))


def naive_prediction(C_small, L_small, C_target) -> float:
    """Power law in compute through the two largest fitted rungs only (the baseline G3 must beat)."""
    (c1, c2), (l1, l2) = C_small[-2:], L_small[-2:]
    slope = np.log(l2 / l1) / np.log(c2 / c1)
    return float(l2 * (C_target / c2) ** slope)


def g3_pass(observed: float, point: float, interval: tuple, naive: float, seed_std: float,
            unexplained_spikes: bool = False) -> dict:
    """Four-part G3 rule from review 01 §3.1."""
    rel_err = float(abs(observed - point) / point)
    checks = {
        "inside_preregistered_interval": bool(interval[0] <= observed <= interval[1]),
        "error_within_tolerance": bool(rel_err <= max(0.015, 3 * seed_std / point)),
        "beats_naive": bool(abs(observed - point) < abs(observed - naive)),
        "no_unexplained_spikes": not unexplained_spikes,
        "hard_fail_over_3pct": bool(rel_err > 0.03),
    }
    checks["pass"] = (checks["inside_preregistered_interval"] and checks["error_within_tolerance"]
                      and checks["beats_naive"] and checks["no_unexplained_spikes"]
                      and not checks["hard_fail_over_3pct"])
    checks["relative_error"] = rel_err
    return checks


def write_preregistration(path: str, th, point, interval, naive, data_commit: str, config_hash: str) -> None:
    """Commit this file and `git tag s5-prediction` BEFORE launching S5; the tag timestamp is the proof."""
    with open(path, "w") as f:
        json.dump({"fit_params": [float(x) for x in th], "point": point, "interval_80": interval,
                   "naive": naive, "data_commit": data_commit, "config_hash": config_hash}, f, indent=2)
