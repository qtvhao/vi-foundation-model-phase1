# G3: pre-registered scaling prediction

Source: review 01 (pretraining research), §3. Code: [`src/vifm/scaling/fit.py`](../../src/vifm/scaling/fit.py).

## Why the old G3 was not enough

The v1 plan fitted 20M and 60M and predicted 150M within ±3%. Two points cannot pin a law with ≥ 3 free parameters, the jump was 6.25× in compute, ±3% had no noise floor and no naive baseline, small models were not LR-tuned, and nothing proved the prediction came before the run.

## Protocol

| ID | Question | Arms | Seeds | Output |
|---|---|---|---|---|
| E0 | Real MFU and goodput | S2, 500 steps per GPU type | 1 | tokens/s, MFU (attention-inclusive FLOPs), peak memory |
| E1 | Tokenizer | 32k / 48k / 64k + 2 existing | – | bytes/token (vi, en); pick the smallest vocab within 3% of the best vi bytes/token |
| E2 | LR per size | S1×3, S2×3, S3×2 | 1 | fit log LR* vs log width, use for S4–S5 |
| E3 | Ladder | S1–S4 at best LR, WSD decay branches at 25/50/100% of budget | 1 | 12 (N, D, L) points, held-out BPB per language |
| E7 | Noise floor | 2nd seed of S2, S3 | 2 | seed std of final loss |
| Backtest | Calibration | fit S1–S3 → predict S4 | – | error, interval coverage; widen the band if S4 falls outside |
| **E4** | **Pre-registered prediction** | fit S1–S4 → predict S5 | 1 | `predictions/S5.json` + git tag `s5-prediction` pushed **before** S5 starts |
| E5 | Vietnamese share | 30% vs 70% at S2 | 2 | vi BPB, en BPB trade-off |

## Ladder (vocab 32,768, context 2,048, 20 tokens per total parameter)

| Size | L | d | N non-emb | N total | Tokens | FLOPs/token (incl. attention) | A100-h @40% MFU |
|---|---|---|---|---|---|---|---|
| S1 | 6 | 384 | 10.6M | 23.2M | 0.46B | +20% vs 6N | 0.17 |
| S2 | 8 | 512 | 25.2M | 41.9M | 0.84B | +20% | 0.56 |
| S3 | 10 | 640 | 49.2M | 70.1M | 1.40B | +19% | 1.56 |
| S4 | 12 | 768 | 84.9M | 110.1M | 2.20B | +17% | 3.79 |
| **S5** | 14 | 896 | 134.9M | 164.2M | 3.28B | +16% | **8.33** |
| S6 (stretch) | 20 | 1152 | 318.5M | 356.3M | 7.13B | +13% | 38.4 |

Configs: `vifm.pretrain.model.ladder_config("S1".."S6")`. Constant 256k tokens per step (128 × 2,048) across rungs. Measure MFU at S4–S5 only; small rungs are overhead-bound.

## Pass rule (replaces "±3%")

G3 passes only if all hold (`vifm.scaling.fit.g3_pass`):

1. S5 held-out loss is inside the **pre-registered** 80% interval.
2. Absolute error ≤ max(1.5%, 3 × measured seed std).
3. The fit beats the naive predictor (power law in compute through S3 and S4 only).
4. No unexplained loss spikes ([stability runbook](stability-runbook.md)).

Error > 3% is a hard fail.

> Caution (reviewer's synthetic test, reproduced in `tests/test_data_and_contamination.py`): the point prediction can be within ~1–2% while the naive bootstrap band misses the truth, and the fit does not always beat the naive predictor. The backtest is mandatory, not optional.

## Pre-registration template (`predictions/S5.json`)

```json
{"fit_params": [a, b, e, alpha, beta], "point": 0.0, "interval_80": [0.0, 0.0],
 "naive": 0.0, "data_commit": "<sha>", "config_hash": "<sha256 of S5 config>"}
```

Then `git tag s5-prediction && git push origin s5-prediction`. The tag timestamp is the proof.
