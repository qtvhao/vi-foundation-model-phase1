import pytest

from vifm.budget.cost_model import (
    GOODPUT, a100_hours, measure_mfu, rent_vs_buy, scenario_total, train_flops, variance_bridge,
)


def test_150m_rung_is_about_six_a100_hours():
    assert abs(train_flops(150e6, 3e9) - 2.7e18) < 1e12
    assert 5.9 < a100_hours(train_flops(150e6, 3e9)) < 6.1


def test_base_scenario_matches_review01_budget():
    # Budget doc v1 had 89.3 useful h / US$164 (Pro); review 01 §3.4 redesigns Track A -> 101.0 h.
    pro = scenario_total("base", GOODPUT["pro"])
    assert abs(pro["useful_h"] - 101.0) < 0.1
    assert round(pro["usd"]) == 186
    assert round(scenario_total("base", GOODPUT["pro_plus"])["usd"]) == 164


def test_attention_inclusive_flops():
    from vifm.budget.cost_model import flops_per_token, measure_mfu_from_flops
    s5 = flops_per_token(14, 896)
    assert abs(s5 - 1.14e9) < 0.01e9
    assert s5 / (6 * (12 * 14 * 896 ** 2 + 32768 * 896)) == pytest.approx(1.156, abs=0.01)  # +16% (review table)
    assert measure_mfu_from_flops(s5, 110e3, "A100") == pytest.approx(0.40, abs=0.01)


def test_variance_bridge_example():
    v = variance_bridge(40, 0.75, 12.0, 32, 52, 12.5)
    assert round(v["static"], 2) == 63.94
    assert round(v["flexible"], 2) == 51.15
    assert round(v["actual"], 2) == 64.94


def test_rent_vs_buy_break_even():
    r = rent_vs_buy()
    # Budget doc section 9.2 prints US$7,901; the exact annuity is US$7,900.15 (rounding erratum).
    assert round(r["capital_per_month"]) == 7900
    assert 0.70 < r["break_even_utilisation"] < 0.72


def test_measure_mfu():
    # 150M params at 100k tokens/s on an A100: 9e16 / 3.12e14 ≈ 28.8%
    assert abs(measure_mfu(150e6, 1e5, "A100") - 0.288) < 0.001
