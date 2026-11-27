from sympy import factorint, isprime

from vifm.evals.factor_eval import (
    Item, canonical_factorization, grade, judge_corrected_rate, make_divisibility_probe,
    make_items, paired_bootstrap, wilson,
)


def test_anchor_question():
    assert factorint(8139881) == {1627: 1, 5003: 1}
    assert canonical_factorization(8139881) == "1627*5003"


def test_items_exact_count_digits_and_answers():
    items = make_items(n_per_bucket=20, seed=1)
    assert len(items) == 5 * 20
    for it in items:
        assert len(str(it.n)) == it.digits
        assert int(it.answer) == max(factorint(it.n))
        assert not isprime(it.n)


def test_items_are_reproducible():
    assert make_items(10, seed=3) == make_items(10, seed=3)
    assert make_items(10, seed=3) != make_items(10, seed=4)


def test_is_prime_balanced():
    items = make_items(10, seed=5, kind="is_prime")
    yes = sum(it.answer == "yes" for it in items)
    assert yes == len(items) // 2


def test_factorization_kind():
    items = make_items(4, digits=(6,), seed=2, kind="factorization")
    for it in items:
        prod = 1
        for part in it.answer.split("*"):
            p, _, e = part.partition("^")
            prod *= int(p) ** int(e or 1)
        assert prod == it.n


def test_grade_rules():
    assert grade("so the answer is \\boxed{5003}", "5003") == 1
    assert grade("\\boxed{1627} or maybe \\boxed{5003}", "5003") == 0  # conflicting answers rejected
    assert grade("Final answer: 5003", "5003") == 1
    assert grade("no answer here", "5003") == 0
    assert grade("\\boxed{1627 * 5003}", "1627*5003") == 1


import pytest


@pytest.mark.parametrize("output,answer", [
    ("\\boxed{5003*1627}", "1627*5003"),      # factor order
    ("\\boxed{2^{3}*3}", "2^3*3"),            # nested braces
    ("\\boxed{5.003}", "5003"),               # Vietnamese thousands separator
    ("\\boxed{không}", "no"),                 # Vietnamese yes/no
    ("Đáp án: 5003", "5003"),                 # Vietnamese final-answer marker
    ("\\boxed{2*2*2*3}", "2^3*3"),            # repeated factors merged
])
def test_grade_review01_f6_cases(output, answer):
    assert grade(output, answer) == 1


def test_grade_still_rejects_conflicts_vi():
    assert grade("\\boxed{1627} hoặc \\boxed{5003}", "5003") == 0


def test_prompts_vi():
    it = Item(n=8139881, digits=7, kind="largest_prime_factor", answer="5003")
    assert "8139881" in it.prompt("vi") and "\\boxed{}" in it.prompt("vi")


def test_divisibility_probe():
    probe = make_divisibility_probe(50)
    assert len(probe) == 50 and {p["answer"] for p in probe} <= {"yes", "no"}


def test_stats():
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60
    delta, (lo, hi) = paired_bootstrap([0] * 100, [1] * 100, n_boot=200)
    assert delta == 1.0 and lo == hi == 1.0
    assert abs(judge_corrected_rate(0.5, 0.9, 0.9) - 0.5) < 1e-9
