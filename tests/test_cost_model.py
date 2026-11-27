from vifm.budget.cost_model import (
    GOODPUT, a100_hours, measure_mfu, rent_vs_buy, scenario_total, train_flops, variance_bridge,
)


def test_150m_rung_is_about_six_a100_hours():
    assert abs(train_flops(150e6, 3e9) - 2.7e18) < 1e12
    assert 5.9 < a100_hours(train_flops(150e6, 3e9)) < 6.1


def test_base_scenario_matches_budget_doc():
    pro = scenario_total("base", GOODPUT["pro"])
    assert abs(pro["useful_h"] - 89.3) < 0.1
    assert round(pro["cu"]) == 1643 and round(pro["usd"]) == 164
    pro_plus = scenario_total("base", GOODPUT["pro_plus"])
    assert round(pro_plus["usd"]) == 145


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
