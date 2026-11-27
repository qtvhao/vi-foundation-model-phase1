"""Verifiable number-theory eval (phase-1 gates G4, G5, G6).

Replaces the single anecdote "largest prime divisor of 8139881" with a seeded,
stratified, exactly-graded item set plus the statistics needed to report it
honestly (Wilson intervals, paired bootstrap, LLM-judge correction).

Reproducible: every random choice goes through one ``random.Random(seed)``.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
from sympy import factorint, isprime, nextprime

DEFAULT_DIGITS = (4, 6, 8, 10, 12)
QUESTION_KINDS = ("largest_prime_factor", "is_prime", "factorization")


@dataclass(frozen=True)
class Item:
    n: int
    digits: int
    kind: str
    answer: str  # canonical string answer, compared exactly

    def prompt(self, lang: str = "en") -> str:
        if lang == "vi":
            q = {
                "largest_prime_factor": f"Ước nguyên tố lớn nhất của {self.n} là gì?",
                "is_prime": f"{self.n} có phải là số nguyên tố không? Trả lời có hoặc không.",
                "factorization": f"Phân tích {self.n} ra thừa số nguyên tố.",
            }[self.kind]
            return q + " Ghi đáp án cuối cùng trong \\boxed{}."
        else:
            q = {
                "largest_prime_factor": f"What is the largest prime divisor of {self.n}?",
                "is_prime": f"Is {self.n} a prime number? Answer yes or no.",
                "factorization": f"Give the prime factorization of {self.n}.",
            }[self.kind]
        return q + " Put the final answer in \\boxed{}."


def canonical_factorization(n: int) -> str:
    """'2^3*3*5' style string, primes ascending."""
    parts = []
    for p, e in sorted(factorint(n).items()):
        parts.append(f"{p}^{e}" if e > 1 else str(p))
    return "*".join(parts)


def _random_prime(rng: random.Random, lo: int, hi: int) -> int:
    """Seeded prime in [lo, hi). Raises if the range has no prime."""
    for _ in range(1000):
        p = nextprime(rng.randrange(lo, hi) - 1)
        if p < hi:
            return p
    raise ValueError(f"no prime found in [{lo}, {hi})")


def _semiprime(rng: random.Random, digits: int) -> int:
    lo, hi = 10 ** (digits - 1), 10 ** digits
    half = digits // 2
    while True:
        p = _random_prime(rng, 10 ** (half - 1), 10 ** half)
        q_lo, q_hi = max(2, -(-lo // p)), max(3, hi // p)
        if q_lo >= q_hi:
            continue
        try:
            q = _random_prime(rng, q_lo, q_hi)
        except ValueError:
            continue
        n = p * q
        if lo <= n < hi:
            return n


def _composite(rng: random.Random, digits: int) -> int:
    lo, hi = 10 ** (digits - 1), 10 ** digits
    while True:
        n = rng.randrange(lo, hi)
        if not isprime(n):
            return n


def make_items(n_per_bucket: int = 200, digits=DEFAULT_DIGITS, seed: int = 2026,
               kind: str = "largest_prime_factor") -> list[Item]:
    """Exactly ``n_per_bucket`` items per digit length: half semiprimes, half composites.

    For ``kind='is_prime'`` the second half are primes instead of composites, so the
    yes/no classes are balanced.
    """
    if kind not in QUESTION_KINDS:
        raise ValueError(f"kind must be one of {QUESTION_KINDS}")
    rng = random.Random(seed)
    items: list[Item] = []
    for d in digits:
        for i in range(n_per_bucket):
            if i % 2 == 0:
                n = _semiprime(rng, d)
            elif kind == "is_prime":
                n = _random_prime(rng, 10 ** (d - 1), 10 ** d)
            else:
                n = _composite(rng, d)
            if kind == "largest_prime_factor":
                ans = str(max(factorint(n)))
            elif kind == "is_prime":
                ans = "yes" if isprime(n) else "no"
            else:
                ans = canonical_factorization(n)
            items.append(Item(n=n, digits=d, kind=kind, answer=ans))
    return items


def make_divisibility_probe(n: int = 200, seed: int = 7) -> list[dict]:
    """Single-step items (4-digit ÷ 2-digit) that estimate per-step accuracy p."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randrange(1000, 10000), rng.randrange(11, 100)
        out.append({"prompt": f"Is {a} divisible by {b}? Answer yes or no. Put the final answer in \\boxed{{}}.",
                    "answer": "yes" if a % b == 0 else "no"})
    return out


# One nesting level so 2^{3} is captured (review 01, F6).
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_FINAL = re.compile(r"(?:final answer|đáp án cuối cùng|đáp án)\s*[:=]?\s*([^\n]+)", re.IGNORECASE)
_YES, _NO = {"yes", "có", "đúng", "phải"}, {"no", "không", "sai"}


def _normalise(s: str) -> str:
    """Canonical answer: thousands separators dropped (5.003 / 5,003), vi/en yes-no mapped,
    factorisations made order-insensitive with exponents merged."""
    s = s.strip().lower().replace(" ", "").replace("×", "*").replace("·", "*").replace("\\times", "*")
    s = s.replace("{", "").replace("}", "").rstrip(".")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):
        s = re.sub(r"[.,]", "", s)
    if s in _YES:
        return "yes"
    if s in _NO:
        return "no"
    if "*" in s or "^" in s:
        c: Counter = Counter()
        for part in s.split("*"):
            p, _, e = part.partition("^")
            if not p.isdigit() or (e and not e.isdigit()):
                return s
            c[int(p)] += int(e or 1)
        return "*".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(c.items()))
    return s


def extract_answers(output: str) -> set[str]:
    found = _BOXED.findall(output) or _FINAL.findall(output)
    return {_normalise(x) for x in found}


def grade(output: str, answer: str) -> int:
    """1 iff exactly one distinct final answer is extracted and it equals ``answer``."""
    found = extract_answers(output)
    return int(len(found) == 1 and _normalise(answer) in found)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(centre - half), float(centre + half)


def paired_bootstrap(a, b, n_boot: int = 10_000, seed: int = 0):
    """Mean(b) - mean(a) and its 95% percentile interval over items."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("a and b must be scored on the same items in the same order")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(b.mean() - a.mean()), (float(lo), float(hi))


def judge_corrected_rate(p_obs: float, tpr: float, tnr: float) -> float:
    """Correct an LLM-judge pass rate for its measured error rates."""
    denom = tpr + tnr - 1
    if denom <= 0:
        raise ValueError("judge is no better than chance (tpr + tnr <= 1)")
    return float(np.clip((p_obs + tnr - 1) / denom, 0, 1))


def accuracy_by_digits(items: list[Item], scores: list[int]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for it, s in zip(items, scores):
        d = out.setdefault(it.digits, {"k": 0, "n": 0})
        d["k"] += s
        d["n"] += 1
    for d in out.values():
        d["acc"] = d["k"] / d["n"]
        d["ci95"] = wilson(d["k"], d["n"])
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the verifiable number-theory eval set as JSONL.")
    ap.add_argument("--n-per-bucket", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--kind", choices=QUESTION_KINDS, default="largest_prime_factor")
    ap.add_argument("--lang", choices=("en", "vi"), default="en")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()
    items = make_items(args.n_per_bucket, seed=args.seed, kind=args.kind)
    lines = [json.dumps({**asdict(it), "prompt": it.prompt(args.lang)}, ensure_ascii=False) for it in items]
    if args.out == "-":
        print("\n".join(lines))
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
