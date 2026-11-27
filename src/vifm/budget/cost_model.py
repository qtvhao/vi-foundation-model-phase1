"""Phase-1 compute cost model (see docs/budget/compute-budget.en.md).

Standard library only, so it runs in Colab or on the Mac without installs.
Every rate below is an ASSUMPTION. Overwrite it with what you measure: the CU/h
shown in the Colab resource panel, tokens/s from your own runs, your invoices.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

USD_PER_CU = 9.99 / 100                                # Colab Pro / pay-as-you-go, verify locally
PEAK = {"T4": 65e12, "L4": 121e12, "A100": 312e12}     # dense fp16/bf16 FLOP/s (spec sheets)
MFU = {"T4": 0.25, "L4": 0.35, "A100": 0.40}           # assumed; replace with measure_mfu()
CU_PER_HOUR = {"T4": 1.8, "L4": 4.8, "A100": 12.0}     # assumed; read from the Colab UI
GOODPUT = {"pro": 0.75, "pro_plus": 0.85, "rented_vm": 0.95}
BUFFER = 0.15                                          # reruns and failed experiments


def train_flops(params: float, tokens: float) -> float:
    """Dense-transformer rule of thumb: 6 x N x D."""
    return 6.0 * params * tokens


def a100_hours(flops: float, mfu: float = MFU["A100"]) -> float:
    return flops / (PEAK["A100"] * mfu * 3600)


def measure_mfu(params: float, tokens_per_second: float, gpu: str) -> float:
    """MFU = achieved model FLOP/s / peak FLOP/s. Feed it tokens/s from your first 500 steps."""
    return train_flops(params, tokens_per_second) / PEAK[gpu]


@dataclass
class Job:
    name: str
    hours: dict  # scenario -> useful A100-hours (before goodput and buffer)


def _ladder(extra: float) -> float:
    return a100_hours(train_flops(20e6, 0.4e9) + train_flops(60e6, 1.2e9)) + extra


JOBS = [
    Job("A: smoke + 20M/60M ladder", {"lean": _ladder(1), "base": _ladder(2), "stretch": _ladder(3)}),
    Job("A: 150M x 3B tokens (predicted rung)", {s: a100_hours(train_flops(150e6, 3e9)) for s in ("lean", "base", "stretch")}),
    Job("A: 400M x 8B tokens", {"lean": 0.0, "base": 0.0, "stretch": a100_hours(train_flops(400e6, 8e9))}),
    Job("A: Vietnamese-share ablation at 60M", {"lean": a100_hours(2 * train_flops(60e6, 1.2e9)),
                                                "base": a100_hours(4 * train_flops(60e6, 1.2e9)),
                                                "stretch": a100_hours(4 * train_flops(60e6, 1.2e9))}),
    Job("B: Vietnamese continued pretraining of ~1B base", {"lean": a100_hours(train_flops(1e9, 0.5e9)),
                                                            "base": a100_hours(train_flops(1e9, 1e9)),
                                                            "stretch": a100_hours(train_flops(1e9, 2e9))}),
    Job("B: SFT incl. tool calls (vi + en)", {"lean": 4, "base": 7, "stretch": 10}),
    Job("B: RLVR, 3 seeds", {"lean": 15, "base": 30, "stretch": 45}),
    Job("Omni: vision adapter", {"lean": 4, "base": 8, "stretch": 16}),
    Job("Omni: Vietnamese speech adapter", {"lean": 4, "base": 8, "stretch": 16}),
    Job("GPU evals", {"lean": 6, "base": 10, "stretch": 15}),
]


def scenario_total(scenario: str, goodput: float, buffer: float = BUFFER,
                   cu_per_hour: float = CU_PER_HOUR["A100"], usd_per_cu: float = USD_PER_CU) -> dict:
    useful = sum(j.hours[scenario] for j in JOBS)
    paid = useful / goodput * (1 + buffer)
    cu = paid * cu_per_hour
    return {"useful_h": useful, "paid_h": paid, "cu": cu, "usd": cu * usd_per_cu}


def useful_flop_per_pack(gpu: str, goodput: float = GOODPUT["pro"], cu: float = 100) -> float:
    """Useful training FLOP bought by one 100-CU pack (US$9.99) on a given GPU."""
    return PEAK[gpu] * MFU[gpu] * 3600 * goodput * cu / CU_PER_HOUR[gpu]


def variance_bridge(budget_work, budget_goodput, budget_rate, actual_work, actual_paid_h, actual_rate,
                    usd_per_cu: float = USD_PER_CU) -> dict:
    """Static budget -> flexible budget -> actual (USD). Work = useful A100-hours of kept progress."""
    static = budget_work / budget_goodput * budget_rate * usd_per_cu
    flexible = actual_work / budget_goodput * budget_rate * usd_per_cu
    actual = actual_paid_h * actual_rate * usd_per_cu
    efficiency = (actual_paid_h - actual_work / budget_goodput) * budget_rate * usd_per_cu
    rate = (actual_rate - budget_rate) * actual_paid_h * usd_per_cu
    assert abs(flexible + efficiency + rate - actual) < 1e-9
    return {"static": static, "volume_var": flexible - static, "flexible": flexible,
            "efficiency_var": efficiency, "rate_var": rate, "actual": actual}


def rent_vs_buy(server_price=300_000, months=48, monthly_rate=0.01, kw=10.2, pue=1.3,
                usd_per_kwh=0.10, colo=1_500, gpus=8, rent_per_gpu_hour=2.50) -> dict:
    """Break-even utilisation of an owned server vs renting the same GPUs on demand."""
    capital = server_price * monthly_rate / (1 - (1 + monthly_rate) ** -months)
    power = kw * pue * 730 * usd_per_kwh
    owned = capital + power + colo
    rented_full = gpus * rent_per_gpu_hour * 730
    return {"capital_per_month": capital, "power_per_month": power, "owned_per_month": owned,
            "rent_full_month": rented_full, "break_even_utilisation": owned / rented_full}


def main() -> None:
    ap = argparse.ArgumentParser(description="Print the phase-1 compute budget.")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    report = {
        "per_pack": {g: {"hours": 100 / CU_PER_HOUR[g], "useful_flop": useful_flop_per_pack(g)} for g in PEAK},
        "scenarios": {s: {plan: scenario_total(s, GOODPUT[plan]) for plan in ("pro", "pro_plus")}
                      for s in ("lean", "base", "stretch")},
        "rent_vs_buy": rent_vs_buy(),
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return
    for g, v in report["per_pack"].items():
        print(f"{g:>4}: {v['hours']:.1f} h per 100 CU, {v['useful_flop']:.2e} useful FLOP per US$9.99")
    for s, plans in report["scenarios"].items():
        for plan, t in plans.items():
            print(f"{s:>7} {plan:>8}: useful {t['useful_h']:.1f} h, paid {t['paid_h']:.0f} h, "
                  f"{t['cu']:.0f} CU, US${t['usd']:.0f}")
    print(f"rent vs buy break-even utilisation: {report['rent_vs_buy']['break_even_utilisation']:.0%}")


if __name__ == "__main__":
    main()
