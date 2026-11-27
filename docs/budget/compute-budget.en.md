# Google Colab at US$9.99 for Phase 1: What It Buys, What It Cannot Do, and the Compute Budget to Run

> **Update after review 01.** Track A is redesigned (S1–S5, LR sweep, noise floor, pre-registered S5): base plan **101.0 useful A100-h**, **US$186 on Pro / US$164 on Pro+**, still under the US$250 cap. FLOPs now include attention (`vifm.budget.cost_model.flops_per_token`). Two headline figures, both correct: "US$145–165" = compute on Pro+/Pro only (v1); "~US$185–195" = plan of record incl. rented VM time. See [`ERRATA.md`](ERRATA.md).

**Audience:** founding team, and whoever approves hardware for the next phase.
**Question:** "What if we use Google Colab? US$9.99?" This follows the earlier phase-1 plan (prove the team can build and scale a model, demo it on a Mac Mini M2), with three answers now fixed by the team: **8 GB Mac Mini M2, Vietnamese is in scope, Omni (multimodal) stays in scope.**

**Short answer.**
1. **US$9.99 (one month of Colab Pro, 100 compute units) is about 8 A100-hours.** At assumed efficiency that is enough to train **one** compute-optimal 150M-parameter model once, or to calibrate costs and run the small rungs of the scaling ladder. It is about **6% of the base phase-1 workload** below.
2. **Money is not the binding constraint; monthly allowance and session reliability are.** The full base plan (Vietnamese + Omni + RLVR) costs roughly **US$145–165 of compute** at Colab rates. On one US$9.99 subscription per month that would take **about 16 months**; the plan has 10 weeks.
3. **Recommendation:** start with **Colab Pro at US$9.99 for one calibration month**, then move to **Colab Pro+ (historically US$49.99 for 500 units, with background execution)** for about three months, and rent a GPU by the hour only for jobs that need more than ~20 uninterrupted hours. Set a **hard phase-1 compute cap of US$250** (base plan plus contingency). Expected compute cash: about **US$185–195** (US$160 of subscriptions plus US$25–35 of rented VM time), plus roughly US$10/month of storage. That is small next to one week of team time lost to a slower schedule.
4. **Do not let Colab shape the hardware ask.** Colab is a good price for single-GPU experiments and a poor capacity contract: no guaranteed GPU, no multi-GPU, sessions end. The phase-2 ask should be written in FLOPs, GPU-hours and dollars derived from your measured phase-1 numbers (Section 9).

All prices, compute-unit burn rates, session limits and hardware figures below are **assumptions from historical public information, not current quotes**. Section 1 lists exactly what to check and where.

---

## 1. Assumptions and what to verify

| # | Assumption (used in all numbers) | Value used | How to verify |
|---|---|---|---|
| A1 | Colab Pro price and allowance | US$9.99 / month for 100 compute units (CU) → US$0.0999 per CU | Colab "Choose a plan" page, from a Vietnamese account: local price, VAT and card FX can differ from the US price |
| A2 | Colab Pro+ | US$49.99 / month for 500 CU, adds background execution | Same page; check whether Pro+ is sold in Vietnam |
| A3 | Pay-as-you-go packs | US$9.99 per 100 CU, US$49.99 per 500 CU | Same page |
| A4 | CU expiry | Units expire after about 90 days; plan units may not roll over indefinitely | Colab FAQ |
| A5 | CU burn per hour | T4 ≈ 1.8, L4 ≈ 4.8, A100 ≈ 12 CU/h | The resource panel in a live notebook shows the current rate per runtime. Rates have changed over time; record them weekly |
| A6 | Peak dense FLOP/s (spec sheets) | T4 65 T (fp16), L4 121 T (bf16), A100 312 T (bf16) | NVIDIA data sheets |
| A7 | Model FLOPs utilisation (MFU) | T4 25%, L4 35%, A100 40% | Measure tokens/s on the first 500 steps; MFU = 6·N·tokens/s ÷ peak |
| A8 | Goodput (share of paid GPU time that ends as kept training progress) | 0.75 on Pro, 0.85 on Pro+, 0.95 on a rented VM | Log every session: start, end, last checkpoint, reason for stop |
| A9 | Rerun / failed-experiment buffer | +15% on all jobs | Replace with your measured ratio after month 1 |
| A10 | Training compute | 6 × parameters × tokens (dense transformer rule of thumb) | Standard approximation; attention and multimodal encoders add a little |
| A11 | Team cost | Not given. Used only qualitatively: one engineer-week is worth far more than US$40 | Put your real loaded monthly cost in the model |

H100 availability on Colab and its CU rate are not assumed; if the runtime menu offers it, measure tokens/s and CU/h and add it as a fourth GPU type.

---

## 2. What US$9.99 buys

Driver formula (per GPU type):

- Paid hours per 100 CU = 100 ÷ CU per hour
- Useful FLOP per hour = peak × MFU × 3,600 × goodput
- Useful FLOP per US$9.99 = useful FLOP per hour × paid hours

| GPU | Paid hours for 100 CU | Effective $/GPU-hour | Useful FLOP per US$9.99 (goodput 0.75) | Roughly equivalent to |
|---|---|---|---|---|
| T4 | 55.6 | 0.18 | 2.4 × 10^18 | Debugging, tokenizer work, small evals; fp16 only, 16 GB |
| L4 | 20.8 | 0.48 | 2.4 × 10^18 | SFT on small models, eval sweeps, 4-bit QLoRA on 1B |
| A100 | 8.3 | 1.20 | 2.8 × 10^18 | Timed training runs |

Reading the table:
- Per dollar, the three GPUs are within ~20% of each other, so **choose the GPU by wall-clock and memory, not by price**. Use T4/L4 for code that is still breaking, A100 only for runs that are already debugged.
- **2.8 × 10^18 useful FLOP ≈ one 150M-parameter model on 3B tokens** (6 × 1.5×10^8 × 3×10^9 = 2.7 × 10^18). That is the single most useful sentence for the team: one Pro month = one rung of the ladder, once, with no reruns.
- The Mac Mini costs nothing extra per token. At an assumed ~30 W under load and ~80 tokens/s for a 4-bit 1B model, one million tokens takes about 3.5 hours and ~0.1 kWh, i.e. cents. Inference cost is not a phase-1 issue; training compute is.

---

## 3. Driver-based phase-1 compute model (Vietnamese + Omni included)

### 3.1 Workload ledger

Useful A100-hours, before goodput and buffer. FLOP-based jobs use 6·N·D at 312 TFLOP/s × 40% MFU = 4.49 × 10^17 FLOP per hour. RL, SFT, adapters and evals are estimated in hours because rollouts and data loading dominate; replace them with measured values after their first 50 steps.

| Job | Lean | Base | Stretch | Driver |
|---|---|---|---|---|
| Track A: smoke runs + 20M (0.4B tok) and 60M (1.2B tok) rungs | 2.1 | 3.1 | 4.1 | 6ND + debugging hours |
| Track A: 150M × 3B tokens (the predicted rung) | 6.0 | 6.0 | 6.0 | 6ND |
| Track A: 400M × 8B tokens | 0 | 0 | 42.7 | 6ND |
| Track A: Vietnamese-share ablation at 60M | 1.9 (2 runs) | 3.8 (2 arms × 2 seeds) | 3.8 | 6ND |
| Track B: Vietnamese continued pretraining of the ~1B base | 6.7 (0.5B tok) | 13.4 (1B tok) | 26.7 (2B tok) | 6ND |
| Track B: SFT incl. tool calls, Vietnamese + English | 4 | 7 | 10 | measured later |
| Track B: RLVR, 3 seeds | 15 | 30 | 45 | rollouts dominate |
| Omni: vision adapter (frozen image encoder + projector) | 4 | 8 | 16 | tokens through the 1B LM |
| Omni: speech adapter (frozen audio encoder + projector, Vietnamese ASR) | 4 | 8 | 16 | audio hours |
| GPU evals (bf16 reference, checkpoint sweeps) | 6 | 10 | 15 | items × checkpoints |
| **Total useful A100-hours** | **49.7** | **89.3** | **185.3** | |

### 3.2 From useful hours to cash and calendar

Paid hours = useful ÷ goodput × 1.15; CU = paid hours × 12; US$ = CU × 0.0999.

| Scenario | Paid A100-h (Pro, g = 0.75) | CU | US$ | Months on Pro alone (100 CU/month) | Paid A100-h (Pro+, g = 0.85) | US$ on Pro+ | Months on Pro+ (500 CU/month) |
|---|---|---|---|---|---|---|---|
| Lean | 76 | 914 | 91 | 9.1 | 67 | 81 | 1.6 |
| Base | 137 | 1,643 | 164 | 16.4 | 121 | 145 | 2.9 |
| Stretch | 284 | 3,411 | 341 | 34.1 | 251 | 301 | 6.0 |

For comparison, the base plan on a rented single A100 VM at an assumed US$1.50–2.00 per hour and 0.95 goodput costs US$162–216: about the same cash, but persistent disks and no forced disconnects.

**What changes the answer most** (rank-ordered sensitivities, base plan):

| Driver | Change | Effect on base cost |
|---|---|---|
| RLVR hours | 30 → 45 h | +US$28 (Pro rates) |
| Goodput | 0.75 → 0.60 | +25% (US$164 → US$205) |
| MFU | 40% → 30% on FLOP-based jobs | +US$15 (only ~24 of 89 h are FLOP-based) |
| Vietnamese tokenizer fertility | +30% tokens per word for the same text | +30% on CPT and ablation compute (~US$10) and +30% Mac latency per word |
| Omni scope | adapters → native multimodal pretraining | out of phase-1 budget; becomes a phase-2 line |
| CU rate for A100 | 12 → 15 CU/h | +25% on all A100 work |

The cost model is dominated by **goodput and RL hours**, not by the price per unit. Spend effort on checkpointing and on measuring RL iteration cost early.

---

## 4. Colab plan versus alternatives: terms and break-evens

### 4.1 Contract-term comparison

| Term | Colab Free | Colab Pro (US$9.99) | Colab Pro+ (US$49.99) | Pay-as-you-go | Rented GPU VM (hourly marketplace or cloud) |
|---|---|---|---|---|---|
| Compute included | none guaranteed | 100 CU/month | 500 CU/month | what you buy | what you rent |
| Price per CU | — | ~US$0.10 | ~US$0.10 | ~US$0.10 | n/a (US$/GPU-h, assumed 1.5–2.0 for A100) |
| GPU guaranteed | no | no | no (priority) | no | yes, for the rental |
| Background execution (browser closed) | no | no | yes | no | yes |
| Max single session | short | limited (check) | longer (check) | per plan | unlimited |
| Multi-GPU | no | no | no | no | yes (at higher price) |
| Persistent disk | no | no | no | no | yes |
| Exit cost | none | cancel monthly | cancel monthly | units expire ~90 days | stop the VM, pay storage |

### 4.2 Break-evens

**Pro versus pay-as-you-go.** Same unit price, and Pro adds higher memory and priority. If you will use at least 100 CU in the month, Pro weakly dominates. If usage is sporadic, pay-as-you-go avoids paying for idle months.

**Pro+ versus Pro plus top-ups.** 500 CU costs US$49.99 on Pro+ versus US$9.99 + 4 × US$9.99 = US$49.95 on Pro plus packs: the unit price is identical. **Pro+ is worth buying only for background execution and longer sessions**, i.e. for goodput. Rule: buy Pro+ in any month where planned usage is ≥ 500 CU **and** at least one job runs unattended for more than ~3 hours. With the assumed goodput change from 0.75 to 0.85, the base plan saves US$19 of compute, and much more in calendar time and overnight runs.

**Colab A100 versus a rented A100.** Cost per useful hour = price per paid hour ÷ goodput.
- Colab: 1.20 ÷ 0.75 = **US$1.60 per useful A100-hour**.
- Rented: r ÷ 0.95. Break-even r = 1.60 × 0.95 = **US$1.52 per hour**.
- If you can rent an A100 for less than ~US$1.50/hour (verify current marketplace quotes), renting is cheaper even before counting engineer time. Above that, Colab is cheaper in cash, and renting is still better for long contiguous jobs.

**Job-length rule (the practical one).** Use a rented VM for any job whose expected wall-clock exceeds ~20 hours on one GPU: in the base plan that is the 1B Vietnamese continued pretraining (13–27 useful hours) and, in stretch, the 400M run (43 hours). Everything else fits on Colab.

**Commitments.** Do not prepay long rentals or reserved capacity in phase 1. A commitment pays only if expected utilisation of the committed capacity exceeds the committed price ÷ on-demand price; with a 10-week research programme whose demand is uncertain by ±2×, that test cannot be passed with confidence. Revisit in phase 2, once a monthly baseline exists.

### 4.3 Hidden costs that are larger than US$9.99

| Item | Why it matters | Estimate (assumed) | Action |
|---|---|---|---|
| Checkpoint storage | A full training checkpoint of a 1B model with Adam states is ~16 bytes/param ≈ 16 GB; weights-only bf16 ≈ 2 GB | Keep 3 full + weights-only history: ~60–100 GB → Google One 2 TB tier (historically US$9.99/month) or a cloud bucket (verify per-GB price) | Budget a storage line; delete old optimizer states automatically |
| Data staging | Copying tens of GB from Drive into each new session costs 10–30 min of paid GPU time | 5–10% of GPU hours if done naively | Pre-shard and pre-tokenize; stream from a bucket; keep shards on the VM for long jobs |
| Engineer time on disconnects | Each forced stop costs restart time plus progress since last checkpoint | With a 20-minute checkpoint interval, ~10 min of lost GPU time plus ~15 min of human time per stop | Track disconnects per day; switch plan if > 1/day |
| Local payment frictions | Card, VAT and FX for a Vietnamese account | Check the first invoice | Record the actual VND cost per CU in the ledger |

---

## 5. Can Omni and Vietnamese fit inside this budget and the 8 GB Mac?

### 5.1 Scope that fits phase 1

Keep Omni, but as **adapters on the text model**, not as native multimodal pretraining:
- Vision: a frozen pretrained image encoder + small projector into the ~1B language model, trained on Vietnamese and English captions and chart/screenshot QA.
- Speech: a frozen pretrained speech encoder + projector, trained on Vietnamese speech-transcript pairs (public Vietnamese speech sets exist; verify each licence before use).
- Output stays text. Speech output (text-to-speech) is a phase-2 item.

Cap Omni at **~20% of phase-1 compute** (16 of 89 useful hours in base). If the text gates slip, Omni is the first line cut, because the hardware case rests on scaling and post-training evidence, not on modality count.

### 5.2 Memory budget on the 8 GB Mac Mini M2 (estimates; measure peak memory)

| Component | Approx. size |
|---|---|
| macOS + demo app | ~3.0 GB (assumed) |
| 1B LM, 4-bit weights | ~0.6–0.7 GB |
| Image encoder (~0.1–0.4B params, fp16) | ~0.2–0.8 GB |
| Speech encoder (~0.1B params, fp16) | ~0.2 GB |
| KV cache, 4k context (depends on layers/heads) | ~0.1–0.5 GB |
| **Total** | **~4.1–5.2 GB**, below 8 GB with headroom |

A 3B multimodal model at 4-bit plus encoders is borderline on 8 GB and risks swap during the demo; keep the Omni demo on the ~1B model.

### 5.3 Vietnamese as a cost driver

Measure **tokenizer fertility**: tokens per 1,000 Vietnamese words on a held-out sample, for each candidate tokenizer. Training compute per word, Mac latency per word and context usage all scale with it. If an English-centric tokenizer produces ~1.3× more tokens than a tokenizer extended for Vietnamese, every Vietnamese job costs ~30% more. A one-day tokenizer study is the highest-return Vietnamese task in phase 1.

### 5.4 Additional gates (added to the earlier eight)

| Gate | What must be true | Proposed threshold |
|---|---|---|
| G9 Omni works on the Mac | Image QA and Vietnamese speech transcription run locally in one app | Peak memory ≤ 6 GB; image answer ≤ 5 s; Vietnamese word error rate better than the frozen-encoder baseline with 95% CI on a held-out set† |
| G10 Vietnamese is real | Vietnamese capability improves from continued pretraining without breaking English | Held-out Vietnamese bits-per-byte improves; English guardrail drop ≤ 2 pp |
| G11 Cost discipline | The team knows its unit costs | Measured cost per useful A100-hour, goodput and CU per experiment reported monthly; phase-1 compute within the US$250 cap |

† Set relative to the baseline measured in month 1.

---

## 6. Recommended plan of record (capacity plan by month)

| Month | Plan | CU available | Main work | Decision at month end |
|---|---|---|---|---|
| 1 | Colab Pro, US$9.99 | 100 | Calibrate: CU/h per GPU, tokens/s, MFU, goodput, disconnect rate; tokenizer fertility study; 20M/60M rungs; eval harness; diagnostic ladder | Update every assumption in Section 1. If goodput < 0.7 or > 1 disconnect/day, go to Pro+ |
| 2 | Pro+ US$49.99 (+ rented VM for the 1B CPT) | 500 + ~20 rented h | 150M predicted rung; Vietnamese ablation; SFT; start RLVR | Did the scaling prediction hold within ±3%? |
| 3 | Pro+ US$49.99 | 500 | RLVR 3 seeds; Omni adapters; quantise to 4-bit; Mac tests G1/G2/G9 | Are G4 and G10 passing? If not, cut Omni first |
| 4 | Pro+ US$49.99 or Pro US$9.99, by measured need | 100–500 | Final evals on freshly generated sets; evidence pack; interpretability study | Write the phase-2 ask |

Cash forecast (base): US$9.99 + 3 × US$49.99 = **US$160** for 1,600 CU, plus ~US$25–35 of rented VM time for the long CPT job (16 paid hours at US$1.50–2.00) = **~US$185–195**. Storage (~US$10/month) is budgeted separately. **Compute cap: US$250.** Lean variant: Pro + 2 months of Pro+ = US$110 for 1,100 CU.

**Stop-loss rules.**
- Any single job overrunning its estimate by > 50% is paused and re-estimated before more CU are spent.
- If cumulative spend reaches 60% of the cap before the 150M prediction gate (G3) is evaluated, stop new Omni and RLVR work until G3 is read.

---

## 7. Monthly budget pack and variance bridge

### 7.1 Ledger (one row per session; a spreadsheet is enough at this scale)

Columns: date, person, job ID, git commit, GPU type, CU balance before and after, CU/h shown in the panel, start time, end time, last checkpoint step, tokens processed, stop reason (finished / disconnect / OOM / bug / manual), and notes. From this ledger compute weekly: CU used, paid GPU-hours by type, goodput, tokens/s, MFU, and CU per job versus estimate.

### 7.2 Variance bridge (flexible budget)

Measure output as **useful A100-hours of kept progress** (work), input as paid GPU-hours, and "price" as CU per hour.

- Static budget = budgeted work ÷ budgeted goodput × budgeted CU/h × US$/CU
- Flexible budget = actual work ÷ budgeted goodput × budgeted CU/h × US$/CU
- Volume variance = flexible − static (less or more work done than planned)
- Efficiency variance = (actual paid hours − actual work ÷ budgeted goodput) × budgeted CU/h × US$/CU
- Rate variance = (actual CU/h − budgeted CU/h) × actual paid hours × US$/CU
- Check: flexible + efficiency + rate = actual

**Illustrative month (hypothetical numbers):** budget 40 useful hours at goodput 0.75 and 12 CU/h; actual 32 useful hours from 52 paid hours at 12.5 CU/h.

| Line | US$ | CU |
|---|---|---|
| Static budget (40 ÷ 0.75 × 12) | 63.94 | 640 |
| Volume variance (8 fewer useful hours) | −12.79 (favourable on cash, but a 20% schedule slip) | −128 |
| Flexible budget | 51.15 | 512 |
| Efficiency variance (52 paid h vs 42.7 allowed) | +11.19 unfavourable | +112 |
| Rate variance (12.5 vs 12 CU/h) | +2.60 unfavourable | +26 |
| **Actual** | **64.94** | **650** |

The headline "US$1 over budget" hides the two facts that matter: the team did 20% less work and goodput fell from 0.75 to 0.62. Always report all three variances, plus work done against plan.

### 7.3 Forecasting each month

- Forecast CU for next month = Σ (planned useful hours per job × optimism factor) ÷ measured goodput × measured CU/h.
- **Optimism factor:** the median ratio of actual to estimated hours over completed jobs (start at 1.3 until you have data). Engineers estimating their own runs tend to anchor on the best case.
- Track accuracy: absolute percentage error of the monthly CU forecast, and compare against a naive benchmark ("next month = this month's actual"). If your bottom-up forecast does not beat the naive one after two months, simplify it.
- Reconcile bottom-up job estimates with the top-down cap every month; when they disagree, change scope, not the cap.

### 7.4 Controls checklist

- [ ] Every number in the cost model is tagged "measured" or "assumed", with the date measured.
- [ ] CU/h per GPU type re-read weekly from the resource panel.
- [ ] Each job has an ID, an estimate before start, and an actual after.
- [ ] Checkpoint interval ≤ 20 minutes on Colab; resume tested once per week.
- [ ] Old optimizer states deleted automatically; storage reviewed monthly.
- [ ] Spend against the US$250 cap reported weekly; stop-loss rules applied.
- [ ] Invoices in VND reconciled to CU purchased.

---

## 8. Unit economics to report

| Unit | Formula | Why the funder cares |
|---|---|---|
| Cost per useful A100-hour | US$ spent ÷ useful hours | Shows operating efficiency; target ≤ US$1.60 on Colab |
| Goodput | useful hours ÷ paid hours | Proves the team can run reliable training, a core infrastructure skill |
| Cost per billion training tokens (per model size) | US$ ÷ (tokens/10^9) | Feeds directly into the phase-2 cost estimate |
| Cost per completed experiment | US$ per job, including reruns | Shows research velocity per dollar |
| Cost per gate passed | phase spend ÷ gates passed | Simple summary for the pitch |
| Mac cost per million tokens | energy × electricity price | Shows local deployment is essentially free at this scale |

Measured base example to fill in after month 1: if the 150M run on 3B tokens costs ~US$10 at Colab rates (6 useful h ÷ 0.75 × US$1.20), the cost is ~US$3.3 per billion tokens at 150M parameters, and it scales roughly linearly with parameter count at fixed hardware efficiency.

---

## 9. Translating phase 1 into the hardware ask

### 9.1 What the next phase would cost (rented, single training run, assumed rates)

Assumed H100 at 989 TFLOP/s dense bf16 × 35% MFU and US$2.50 per GPU-hour (verify current quotes).

| Phase-2 option | Training FLOP (6ND) | A100-hours at 40% MFU | H100-hours at 35% MFU | Single-run cost at US$2.50/H100-h |
|---|---|---|---|---|
| 1B on 20B tokens (from scratch, Vietnamese-inclusive) | 1.2 × 10^20 | 267 | 96 | ~US$240 |
| 3B on 60B tokens | 1.1 × 10^21 | 2,404 | 867 | ~US$2,200 |
| 7B on 140B tokens | 5.9 × 10^21 | 13,088 | 4,719 | ~US$11,800 |

A programme is never one run. Multiply by **3–5×** for ablations, failed runs, post-training and evals: a 3B programme is roughly US$7–11k of compute and a 7B programme roughly US$35–60k, before storage, data processing and people. **The 1B from-scratch run is cheap in dollars but impossible on Colab** (267 A100-hours of contiguous single-GPU time); it needs an 8-GPU node for one to two days. This is the clearest way to show the funder that the constraint is capacity, not cash.

### 9.2 Rent versus buy for phase 2 (illustrative; verify every input)

Owned 8×H100 server, assumed price US$300k, 4-year life, 12% annual cost of capital (1% per month), 10.2 kW at full load, PUE 1.3, US$0.10/kWh, colocation US$1,500/month:
- Capital charge (annuity) = 300,000 × 0.01 ÷ (1 − 1.01^−48) = **US$7,901/month**
- Power = 10.2 × 1.3 × 730 × 0.10 = **US$968/month**
- Total owned ≈ **US$10,370/month**
- Renting 8 H100 at US$2.50 for every hour of the month = 8 × 2.50 × 730 = US$14,600
- **Break-even utilisation = 10,370 ÷ 14,600 ≈ 71%**

A small team in its first scaling phase is unlikely to keep 8 GPUs above 70% busy for four years, and hardware lives for AI accelerators are uncertain (economic obsolescence may come before physical failure). **Recommendation: ask for rented or credit-based capacity for phase 2, structured as staged tranches**, and revisit buying once 6 months of utilisation data exist. Check depreciation lives and tax treatment against current local accounting rules.

### 9.3 Structure the ask as staged options

| Tranche | Unlocked by | Compute | Indicative cost (assumed rates) |
|---|---|---|---|
| T1 | Phase-1 gates G1–G4, G7 passed; scaling prediction error ≤ 3% | 1B from scratch + post-training | ~US$1–2k |
| T2 | 1B lands within the predicted loss band; Vietnamese and tool-use gains reproduce | 3B programme | ~US$7–11k |
| T3 | 3B shows non-floor scores on the first agentic benchmark subsets | 7B programme, multimodal pretraining | ~US$35–60k+ |

Staging limits the funder's downside to the next tranche and gives the team a clear target. Each tranche request should state: the predicted loss and capability at that size (from your own scaling fit), the FLOP and GPU-hour estimate using **measured** MFU and goodput, and the gate that will be read at the end.

---

## 10. Cost-model code

Python ≥ 3.10, standard library only, so it runs in Colab or on the Mac without installs. Replace all rates with measured values.

```python
"""Phase-1 compute cost model: Colab compute units, scenarios, variance bridge.
Standard library only (Python >= 3.10). All rates are ASSUMPTIONS: overwrite
them with the values shown in your own Colab resource panel and billing page."""
from dataclasses import dataclass

USD_PER_CU = 9.99 / 100          # Pro / pay-as-you-go pack price, verify locally
PEAK = {"T4": 65e12, "L4": 121e12, "A100": 312e12}   # dense fp16/bf16 FLOP/s
MFU = {"T4": 0.25, "L4": 0.35, "A100": 0.40}         # assumed, measure
CU_PER_HOUR = {"T4": 1.8, "L4": 4.8, "A100": 12.0}   # assumed, read from UI

def train_flops(params: float, tokens: float) -> float:
    return 6.0 * params * tokens                     # dense transformer rule

@dataclass
class Job:
    name: str
    a100_hours: dict  # scenario -> useful A100-hours (before goodput/buffer)

def a100h(flops: float) -> float:
    return flops / (PEAK["A100"] * MFU["A100"] * 3600)

JOBS = [
    Job("A smoke + 20M/60M ladder", {"lean": a100h(train_flops(20e6, .4e9) + train_flops(60e6, 1.2e9)) + 1,
                                     "base": a100h(train_flops(20e6, .4e9) + train_flops(60e6, 1.2e9)) + 2,
                                     "stretch": a100h(train_flops(20e6, .4e9) + train_flops(60e6, 1.2e9)) + 3}),
    Job("A 150M x 3B tokens", {s: a100h(train_flops(150e6, 3e9)) for s in ("lean", "base", "stretch")}),
    Job("A 400M x 8B tokens", {"lean": 0, "base": 0, "stretch": a100h(train_flops(400e6, 8e9))}),
    Job("A vi-share ablation 60M", {"lean": a100h(2 * train_flops(60e6, 1.2e9)),
                                    "base": a100h(4 * train_flops(60e6, 1.2e9)),
                                    "stretch": a100h(4 * train_flops(60e6, 1.2e9))}),
    Job("B vi continued pretraining 1B", {"lean": a100h(train_flops(1e9, .5e9)),
                                          "base": a100h(train_flops(1e9, 1e9)),
                                          "stretch": a100h(train_flops(1e9, 2e9))}),
    Job("B SFT + tool calls", {"lean": 4, "base": 7, "stretch": 10}),
    Job("B RLVR 3 seeds", {"lean": 15, "base": 30, "stretch": 45}),
    Job("Omni vision adapter", {"lean": 4, "base": 8, "stretch": 16}),
    Job("Omni speech adapter (vi ASR)", {"lean": 4, "base": 8, "stretch": 16}),
    Job("GPU evals", {"lean": 6, "base": 10, "stretch": 15}),
]

def scenario_total(scenario: str, goodput: float, buffer: float = 0.15) -> dict:
    useful = sum(j.a100_hours[scenario] for j in JOBS)
    paid = useful / goodput * (1 + buffer)
    cu = paid * CU_PER_HOUR["A100"]
    return {"useful_h": useful, "paid_h": paid, "cu": cu, "usd": cu * USD_PER_CU}

def variance_bridge(budget_work, budget_goodput, budget_rate,
                    actual_work, actual_paid_h, actual_rate, usd_per_cu=USD_PER_CU):
    """Static budget -> flexible budget -> actual, in USD (work = useful A100-hours)."""
    static = budget_work / budget_goodput * budget_rate * usd_per_cu
    flexible = actual_work / budget_goodput * budget_rate * usd_per_cu
    actual = actual_paid_h * actual_rate * usd_per_cu
    efficiency = (actual_paid_h - actual_work / budget_goodput) * budget_rate * usd_per_cu
    rate = (actual_rate - budget_rate) * actual_paid_h * usd_per_cu
    assert abs(flexible + efficiency + rate - actual) < 1e-9
    return {"static": static, "volume_var": flexible - static, "flexible": flexible,
            "efficiency_var": efficiency, "rate_var": rate, "actual": actual}

if __name__ == "__main__":
    for gpu in PEAK:
        flop_per_pack = PEAK[gpu] * MFU[gpu] * 3600 * 0.75 * 100 / CU_PER_HOUR[gpu]
        print(f"{gpu}: {100 / CU_PER_HOUR[gpu]:.1f} h per 100 CU, {flop_per_pack:.2e} useful FLOP per $9.99")
    for s in ("lean", "base", "stretch"):
        for plan, g in (("Pro", 0.75), ("Pro+", 0.85)):
            t = scenario_total(s, g)
            print(s, plan, {k: round(v) for k, v in t.items()})
    print({k: round(v, 2) for k, v in variance_bridge(40, 0.75, 12.0, 32, 52, 12.5).items()})
```

Running it reproduces the tables in Sections 2, 3.2 and 7.2 (base on Pro: 1,643 CU, US$164; variance bridge: 63.94 → 51.15 → 64.94).

**Colab training-loop requirements (they protect goodput):** checkpoint model, optimizer, scheduler, RNG states and data-loader position every ≤ 20 minutes to a bucket or Drive; resume by global step; write the git commit and config into each checkpoint; log tokens/s and CU balance to the ledger at session start and end.

---

## 11. Leadership narrative (one paragraph for the pitch)

"Phase 1 runs on rented single-GPU time at about US$1.60 per useful A100-hour. The whole programme, including Vietnamese and multimodal adapters, needs about 90 useful GPU-hours and under US$250 of compute. We measure cost per useful hour, goodput and scaling-prediction error every month. What blocks us is not money but capacity: our next model needs hundreds to thousands of contiguous GPU-hours on multi-GPU nodes, which no notebook service provides. We therefore request staged compute tranches, each priced from our own measured efficiency and each released only when the previous size lands inside its predicted loss band."

---

## 12. Data to collect in month 1

1. CU/h per GPU type, read from the resource panel weekly.
2. Tokens/s and peak memory for each model size on each GPU type; compute MFU.
3. Session log with stop reasons; compute goodput and disconnects per day.
4. RL iteration time and rollout share of time for the first 50 RLVR steps.
5. Tokenizer fertility on Vietnamese held-out text for each candidate tokenizer.
6. Mac Mini peak memory, tokens/s and time to first token for the 1B model with and without encoders loaded.
7. Actual local invoice (VND, tax) per 100 CU.
8. Current quotes for hourly A100/H100 rentals from at least three providers, saved with date.

## 13. Limitations

- Colab prices, unit allowances, burn rates, GPU availability and session limits change without notice and differ by country; every figure here is an assumption to verify.
- Hardware prices, rental rates, depreciation lives and power costs for AI accelerators move quickly; the rent-versus-buy example is illustrative.
- RL, SFT, adapter and eval hours are estimates; replace them with measured values after their first steps.
- This is a planning and budgeting analysis, not investment, tax or legal advice; check the service terms and local accounting and tax rules before committing funds.
