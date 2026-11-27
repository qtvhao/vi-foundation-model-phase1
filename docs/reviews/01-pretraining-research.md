# Pretraining review of `qtvhao/vi-foundation-model-phase1`

**Reviewer role:** research engineer for language-model pretraining (model architecture, optimisers, data processing, training systems).
**Reviewed:** `https://github.com/qtvhao/vi-foundation-model-phase1`, commit `8b996aa` ("Link repo in outreach post"). The repo has two commits.
**Purpose:** a list of changes the maintainers can copy straight into the docs and code on GitHub.
**Phase-1 goal, from the original message:** *"In this phase we need to show the model has potential and that we have mastered the technology, so we can raise hardware for later phases."*

---

## 0. Verdict in one page

**What is already strong.** The plan is better than most phase-1 pitches I have seen. Its gates are pass/fail and they come with confidence intervals and seeds. It uses a generated, exactly graded eval instead of one anecdote. It has a driver-based compute budget with goodput and a variance bridge. It asks for compute in stages (T1–T3). Its claims are honest: "from scratch with the OLMo recipe" is kept apart from "fine-tuned open model", and frontier benchmarks are called "at floor". The code is small and clean. I installed it and ran it: **22/22 tests pass** (Python 3, sympy 1.14, numpy 2.5). The cost model reproduces the budget tables.

**The core problem.** The hardware case rests on **G3, "we can train from scratch and predict scaling"**. Yet the repo contains **no pretraining code**: no tokenizer training, no Vietnamese data pipeline, no deduplication, no model, no training loop, no scaling-law fit and no contamination check. Today the repo shows mastery of *evaluation and budgeting*. It does not show mastery of *pretraining*, and pretraining is the half a hardware funder will probe first. The protocol for G3 is also statistically weaker than the rest of the plan. As written, the "fit" uses two points (20M, 60M) to predict a model with 6× more compute. The ±3% threshold has no noise floor and no naive baseline to beat. There is no learning-rate tuning per rung. And the prediction is not pre-registered.

**Top 10 actions, in priority order** (details in §2–§8):

| # | Action | Where | Effort | Unblocks |
|---|---|---|---|---|
| 1 | Add Track A pretraining code: GPT model, resumable memmap data loader, training loop with WSD schedule and atomic checkpoints | `src/vifm/pretrain/` (§4.1–4.3) | 3–4 days | G3, the "mastery" claim |
| 2 | Rewrite G3 as a pre-registered scaling-prediction protocol: 4 fitted sizes + 1 predicted size, LR sweep, 2 seeds, backtest, prediction committed to git before launch | `docs/pretrain/scaling-prediction.md`, `src/vifm/scaling/fit.py` (§3, §4.6) | 1 day + compute | G3, T1 tranche |
| 3 | Build the Vietnamese data pipeline: NFC normalisation, language ID, quality filters, MinHash-LSH dedup, data card with licences | `src/vifm/data/`, `docs/data/vi-data-card.md` (§5) | 3–5 days | G7, G10, Track A |
| 4 | Add the contamination check promised by G7 (13-gram overlap on normalised text) | `src/vifm/evals/contamination.py` (§4.5) | 0.5 day | G7 |
| 5 | Fix grader bugs that will mark correct Vietnamese answers wrong (`5.003`, `không`, factor order, `2^{3}`) | `src/vifm/evals/factor_eval.py` (§2, F6) | 2 h | G4–G6 |
| 6 | Replace `6·N·D` with a FLOP count that includes attention, and define N; recompute MFU and the Track A ledger | `cost_model.py`, budget §3.1 (§3.2) | 2 h | G11, the T1 ask |
| 7 | Train your own Vietnamese+English tokenizer for Track A with single-digit splitting; report fertility and bytes per token | `scripts/`, `docs/data/` (§5.4) | 1 day | Track A, G3 |
| 8 | Fix the tool loop: render prompts through the chat template, add a sampler so G5 can run at temperature 0.7 | `src/vifm/agent/tool_loop.py` (F7) | 0.5 day | G5 |
| 9 | Stop using 8139881 as evidence: it is now public, so it is contaminated by construction; let the audience pick fresh numbers at demo time | plan G5, README (F8) | 1 h | G5, credibility |
| 10 | Reconcile docs: the plan still says "Vietnamese not required" (A5), "Omni not in phase 1" and "eight gates" | plan en/vi (F10) | 1 h | Reader trust |

**Budget impact.** My suggested Track A protocol costs **~24.6 useful A100-hours instead of 12.9**. Applying the repo's own goodput and buffer, that adds **≈ US$19–22**. The base plan becomes about US$164 (Pro+) to US$186 (Pro) of compute, still well under the US$250 cap (§3.4).

---

## 1. Scope, method and assumptions

**What I did:** cloned the repo, read every file (README, plan en, budget en, errata, policy note, outreach draft, all code and tests), and ran `pytest -q`. I timed the tool sandbox's worst case: `factorint` on random 30-digit semiprimes with two 15-digit primes took 0.3–1.7 s, so `MAX_DIGITS = 30` is safe for a live demo. I wrote and ran every code sketch in this review: a CPU smoke test of the model and training loop, including a stop-and-resume run; unit checks of the grader fix, the dedup and the contamination code; and a synthetic test of the scaling fit.

**What I did not do:** I did not read the Vietnamese copies of the plan and budget line by line. I assume they mirror the English. I did not train on real data, and I did not check the external facts in the policy note.

**Assumptions** (label: **[A]** = assumed, to be replaced by measurement):

| ID | Assumption | Used for | How to confirm |
|---|---|---|---|
| A1 | Track A tokenizer vocabulary 32,768, context 2,048 tokens | §3 ladder arithmetic | Tokenizer study (§5.4) |
| A2 | A100 bf16 dense peak 312 TFLOP/s, MFU 40% (the repo's own assumption) | Hours per rung | First 500 steps of S2 |
| A3 | Tokens per parameter = 20, counting *total* parameters, tied embeddings | Ladder token budgets | Fixed by protocol; state it in the doc |
| A4 | Seed-to-seed std of final held-out loss at 25–50M params is ~0.5% | Choosing the G3 threshold | Measure with the 2-seed runs in E7 |
| A5 | Enough licensed Vietnamese web text exists in public multilingual corpora (e.g. FineWeb-2 `vie_Latn`, CulturaX, HPLT, MADLAD-400) for ≥ 2B Vietnamese tokens after dedup | Data plan | Check each dataset card and licence; count tokens after the pipeline |
| A6 | PyTorch ≥ 2.4 (for `nn.RMSNorm`, fused AdamW, SDPA flash kernels, `torch.compile`). I tested on a newer build | Code in §4 | `python -c "import torch; print(torch.__version__)"` on Colab; pin the version in `pyproject.toml` |

---

## 2. Findings, ranked

Severity: **Critical** = blocks the hardware claim; **High** = will produce wrong numbers in the evidence pack; **Medium** = weakens credibility or wastes compute; **Low** = hygiene.

### F1 (Critical): the repo has no pretraining code, so "we have mastered the technology" is unsupported

- **Evidence:** `src/vifm/` contains only `evals/`, `agent/` and `budget/`. The README marks "Training Track A / Track B" as "not started: needs compute". Nothing in the repo tokenizes, filters, dedups, trains or fits.
- **Why it matters:** compute is not what blocks Track A at small scale. The 20M–60M rungs cost under 1 A100-hour each, and the smallest ones can be debugged on a free T4. A funder who opens the repo will see an evaluation-and-budget project. The cheapest, strongest evidence of mastery is a working training stack that already ran the small rungs.
- **Fix:** add `src/vifm/pretrain/{model,data,train}.py` (§4.1–4.3), a `configs/ladder/*.yaml` per size, and a `tests/test_pretrain_smoke.py` that trains a 2-layer model for 60 steps on CPU, stops, resumes and checks the step counter and loss. I ran exactly this: loss falls from ~6.2 to 0.011 on a periodic toy sequence, and resume continues from step 60. Then run S1 and S2 on Colab Pro in month 1 and commit the logs. **This turns the README's "⏳" into evidence.**

### F2 (Critical): the G3 scaling-prediction protocol cannot support the claim it is meant to support

- **Evidence:** plan §3 and G3 say "fit loss vs compute on the smaller sizes, predict the next size's final loss". With ladder 20M → 60M → 150M, the fit has **two points** for a law with at least three free parameters (`L(C) = E + A·C^(−α)`). The jump from the 60M rung (6·60M·1.2B = 4.3×10¹⁷ FLOP) to the 150M rung (2.7×10¹⁸) is **6.25×** in compute. "±3%" is not tied to any noise floor. There is no per-size LR tuning. No artefact proves the prediction came before the run.
- **Why it matters:** with two points, any curve fits, and a hit within 3% may be luck. A 3% window is ±0.1 nat at a loss of ~3.3 nats, and that is a wide target. A skeptical reviewer will ask: "What would a naive extrapolation have predicted? Is the interval calibrated? Were the small models even tuned?" Untuned small models bend the curve, because the optimal LR changes with width.
- **Fix:** see §3 for the full protocol. In short: 4 fitted sizes (S1–S4) with WSD cool-down branches, so each size gives 3 token budgets (12 points for a 5-parameter `L(N, D)` fit). Add an LR sweep at S1–S3, 2 seeds at S2–S3 to measure the noise floor, a **backtest** (fit S1–S3, predict S4) to calibrate the interval, and a **pre-registered prediction** for S5, committed and tagged in git before the S5 run starts. G3 then passes if the S5 held-out loss falls inside the pre-registered 80% interval **and** beats the naive "power law through the two largest points" predictor.

### F3 (Critical): Vietnamese is now mandatory, but there is no Vietnamese data pipeline and the recipe still points to English-centric data

- **Evidence:** README "Decisions fixed: Vietnamese is required". Plan §2.2/§3 still say "OLMo-style data" (Dolma and OLMo mixes are overwhelmingly English). `data/vi_sample.txt` is 7 sentences (977 bytes).
- **Why it matters:** in Vietnamese web text, data quality is decided by things the plan never mentions:
  1. **Unicode form.** The same word can appear precomposed (NFC) or with combining marks (NFD). The two forms produce different tokens and different hashes, which breaks the tokenizer, dedup and contamination checks.
  2. **Tone-mark placement.** "hoà" vs "hòa" and "thuỷ" vs "thủy" are both valid NFC strings but different code points.
  3. **Boilerplate.** Vietnamese news sites syndicate heavily, so near-duplicate rates are high.
  4. **Machine-translated and SEO-spam pages** are common.
- **Fix:** §5 gives the pipeline with concrete thresholds, plus code for normalisation, MinHash-LSH dedup and a data card. Track A should be **bilingual** (e.g. 50% Vietnamese / 50% English for the main ladder). The vi-share ablation (E5) then tests 30% vs 70%.

### F4 (High): `6·N·D` underestimates compute by 13–20% at these sizes, so MFU and hours are biased

- **Evidence:** `cost_model.py:21` `train_flops = 6·N·D`; `measure_mfu` uses the same. N is never defined (total vs non-embedding).
- **Calculation:** per training token, FLOPs ≈ `6·N_total` (with tied embeddings, this covers the logit matmul) **+ `6·L·T·d`** for attention scores and the attention-weighted sum, using causal kernels that skip the masked half. The full-matrix convention is `12·L·T·d`. With T = 2,048, the attention term adds **+20% at S1–S2, +16% at S5, +13% at 356M** (table in §3.2). For the "20M" rung, the embedding matrix (V·d = 12.6M at V = 32k, d = 384) is bigger than all transformer blocks combined (10.6M). Whether "20M" means total or non-embedding changes the token budget and the fit.
- **Fix:** add `train_flops_per_token(cfg)` (§4.1) and use it in `a100_hours` and `measure_mfu`. Report N as both total and non-embedding in every table. Fit scaling laws on one stated definition (I recommend total parameters with tied embeddings, and showing both). Fold the corrected hours into budget §3.1 (§3.4).

### F5 (High): G7 promises a contamination report, but no contamination code exists

- **Evidence:** G7 requires an "n-gram overlap check between training data and every eval set". Nothing implements it.
- **Fix:** `src/vifm/evals/contamination.py` (§4.5) builds a 13-gram index of every eval item on normalised text, streams each training shard once, and writes `reports/contamination.json` with per-eval hit counts and item IDs. Apply the same normalisation key as dedup (NFC, lowercase, one tone-mark convention). Otherwise a Vietnamese item written "hoà" will not match the training text "hòa".

### F6 (High): the grader will mark correct Vietnamese answers wrong

I reproduced each case against `factor_eval.grade` at commit `8b996aa`:

| Model output | Expected | Current grade | Cause (`factor_eval.py`) |
|---|---|---|---|
| `\boxed{5003*1627}` | `1627*5003` | 0 | Factorisation compared as a string, so order matters |
| `\boxed{2^{3}*3}` | `2^3*3` | 0 | `_BOXED = \\boxed\{([^{}]*)\}` (line 130) rejects nested braces |
| `\boxed{5.003}` | `5003` | 0 | Vietnamese writes thousands with `.`; `_normalise` (line 134) only strips a trailing dot |
| `\boxed{không}` | `no` | 0 | Vietnamese prompt (line 35) asks "Trả lời yes hoặc no", but a Vietnamese answer is not mapped |
| `Đáp án: 5003` | `5003` | 0 | `_FINAL` only matches English "final answer" |

These failures would show up as "reasoning errors" in G4–G6, and they hit the Vietnamese track hardest. The plan's own §6.7 ("most surprising results are pipeline errors") applies here. **Fix:** replace `_BOXED`, `_FINAL` and `_normalise` with the version in §4.7 (tested on all five cases, and it still rejects conflicting answers). Add the five cases to `tests/test_factor_eval.py`. Also change the Vietnamese `is_prime` prompt to "Trả lời có hoặc không" and accept both languages.

### F7 (High): the tool loop cannot measure G5 as G5 is defined

- **Evidence:** G5 requires "8139881 answered correctly in ≥ 19/20 sampled runs at temperature 0.7". `hf_backend` uses `do_sample=False` (line 88), and `mlx_backend` passes no sampler (line 73), so both decode greedily and 20 runs give 20 identical answers. `run()` builds a raw `User: … Assistant:` transcript (line 43) and never applies the model's chat template. An SFT'd chat model will see a prompt format it was not trained on, and its tool-call validity will drop for reasons unrelated to capability.
- **Fix:**
  1. Add a `render(messages) -> str` hook that defaults to `tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)`. Generate the SFT tool-call data with **the same renderer**, so there is one source of truth for the format.
  2. Add `temperature` and `seed` parameters to both backends. For MLX, recent `mlx-lm` takes a `sampler=` built by `mlx_lm.sample_utils.make_sampler(temp=...)`; verify against your pinned version, because this API has changed between releases.
  3. Stop generation at `</tool_call>` with a stop sequence rather than post-hoc string splitting, so the model cannot write a fake `<tool_result>`.
  4. Log per-run seeds into `Trace`.

### F8 (Medium): the anchor question is now contaminated by publication

`8139881 = 1627 × 5003` appears in the README, the plan, `data/vi_sample.txt`, the tests and the outreach post. Any open base model trained on a later crawl, or any corpus that includes GitHub, may have seen it. **Fix:** keep it as the "story" example, but measure G5 on freshly generated numbers, and at the live demo let the audience type a number. Add `data/vi_sample.txt` and the repo's own docs to the contamination blocklist (§4.5).

### F9 (Medium): the tokenizer study measures the wrong unit and uses too little text

`tokenizer_fertility.py:20` counts `text.split()` units. In Vietnamese these are **syllables**, not words ("mô hình" is one word written as two syllables), so the label "tokens per 1,000 words" is misleading. A 977-byte sample gives a noisy estimate. **Fix:** report tokens per 1,000 syllables **and** UTF-8 bytes per token, on ≥ 5 MB of held-out text per domain (news, Wikipedia, forum, legal). Add the number-split check for Vietnamese formatting (`8.139.881`, `3,14`). See §5.4 for the Track A tokenizer itself.

### F10 (Medium): the documents contradict each other

- Plan §0 A5: "Vietnamese … not required"; plan §2.4: Omni "Not in phase 1"; plan §4 heading "eight gates". The README overrides all three (Vietnamese required, Omni kept as adapters, 11 gates).
- Budget §0 says compute "US$145–165", while the README says "~185–195". Both are right (compute on Pro+ vs. compute + rented VM), but the reader cannot tell.
- **Fix:** put a "Superseded decisions" box at the top of both plan files that links to README "Decisions fixed". Rename §4 to "Gates G1–G8 (G9–G11 in the budget doc §5.4)". Add one sentence in the budget summary explaining the two figures.

### F11 (Medium): Track B continued pretraining lacks the three settings that decide whether it works

The budget has 0.5–2B tokens of Vietnamese CPT on a ~1B open base, but no recipe. **Fix:** document it in `docs/pretrain/track-b-cpt.md`:

1. **Replay:** mix 20–30% of the base model's original-language data (English/code) to protect G10's English guardrail; ablate 10% vs 30% on a 0.2B-token pilot.
2. **LR:** re-warm to 10–30% of the base model's peak LR, then decay. A full re-warm to peak on a small CPT budget usually causes forgetting.
3. **Tokenizer:** if the base tokenizer's Vietnamese fertility is > 1.3× that of the best candidate, either pick a base with a better multilingual tokenizer or extend the vocabulary. New embeddings start as the mean of the old sub-token embeddings, and embeddings + LM head train first for ~5% of the tokens.

Choose the base by measured Vietnamese BPB on your held-out set, not by reputation. Candidates in the ~0.5–1.7B range from the OLMo, Qwen, Llama and Gemma families exist, but **verify each licence** (some carry use restrictions or attribution clauses).

### F12 (Low): small hygiene items

- `pyproject.toml`: pin upper bounds or a lock file for `torch`, `transformers`, `mlx-lm`. Add `scipy>=1.11` when the scaling fit lands.
- The CI should also run `python -m vifm.evals.factor_eval --lang vi --n-per-bucket 4` to exercise the Vietnamese path, plus the new pretraining smoke test on CPU.
- `pytest-asyncio` emits a deprecation warning in some environments; set `asyncio_default_fixture_loop_scope` or drop the plugin.
- `docs/reviews/README.md` has an empty table. Add this review as a row (§8).

---

## 3. Track A, redesigned so G3 is convincing

### 3.1 The experiment set

| ID | Question | Arms | Seeds | Primary metric | Decision rule |
|---|---|---|---|---|---|
| E0 | What MFU and goodput do we really get? | S2, 500 steps, each GPU type | 1 | tokens/s, MFU (corrected FLOPs), peak memory | Replace A2 in budget §1 |
| E1 | Which tokenizer? | 3 candidate vocabularies (32k/48k/64k) + 2 existing tokenizers | n/a (no GPU) | bytes per token on vi and en held-out text; embedding share of params at S1 | Pick the smallest vocab within 3% of the best vi bytes/token |
| E2 | What LR per size? | S1 ×3 LRs, S2 ×3, S3 ×2 (around the S2 optimum) | 1 | held-out loss at end of WSD decay | Fit `log LR*` vs `log width`; use it for S4–S5 |
| E3 | Ladder | S1–S4 at best LR, each with WSD cool-down branches at 25%, 50% and 100% of the token budget | 1 | held-out BPB (vi, en separately) | Gives 12 `(N, D, L)` points |
| E7 | Noise floor | 2nd seed of S2 and S3 | 2 | std of final loss | Sets the minimum meaningful prediction error |
| Backtest | Is the fit calibrated? | Fit S1–S3 → predict S4 | – | error and interval coverage | If S4 falls outside the 80% band, widen the band (or fix the fit) before predicting S5 |
| E4 | **The pre-registered prediction** | Fit S1–S4 → predict S5; commit `predictions/S5.json` and tag it before launch | 1 | `|L_obs − L_pred| / L_pred`; coverage | G3 pass rule below |
| E5 | Does the vi share matter? | Vietnamese share 30% vs 70% at S2 | 2 | vi BPB, en BPB | Report the trade-off; choose the mix for T1 |

**New G3 rule (replaces "±3%"):** pass if all four hold:

1. S5's held-out loss lies inside the pre-registered 80% interval.
2. Its absolute error is ≤ 1.5%, or ≤ 3× the measured seed std, whichever is larger.
3. The fit beats the naive predictor (a power law in compute through S3 and S4 only).
4. No unexplained loss spikes appear (runbook §6).

Keep "> 3% = fail" as the hard line. I tested the fit on synthetic data drawn from a known law with 0.3% noise. It predicted the 164M point to within −0.8%, but the plain bootstrap 80% band **did not contain the truth**. Naive bootstrap bands are too narrow, which is why the backtest step is not optional.

### 3.2 Ladder arithmetic **[A1–A3]**

Model sizes use `N_nonemb = 12·L·d²` (attention 4d² + SwiGLU ≈ 8d²) and `N_total = N_nonemb + V·d` (tied). FLOPs per token = `6·N_total + 6·L·T·d` (causal attention). Hours are at 312 TFLOP/s × 40% MFU = 1.25×10¹⁴ FLOP/s.

| Size | Layers | d_model | Heads | N non-emb | N total | Tokens (20×N_total) | 6·N·D | Corrected FLOPs | Attention adds | A100-h | tok/s needed at 40% MFU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | 6 | 384 | 6 | 10.6M | 23.2M | 0.46B | 6.5×10¹⁶ | 7.8×10¹⁶ | +20% | 0.17 | 745k |
| S2 | 8 | 512 | 8 | 25.2M | 41.9M | 0.84B | 2.1×10¹⁷ | 2.5×10¹⁷ | +20% | 0.56 | 413k |
| S3 | 10 | 640 | 10 | 49.2M | 70.1M | 1.40B | 5.9×10¹⁷ | 7.0×10¹⁷ | +19% | 1.56 | 250k |
| S4 | 12 | 768 | 12 | 84.9M | 110.1M | 2.20B | 1.5×10¹⁸ | 1.7×10¹⁸ | +17% | 3.79 | 161k |
| **S5 (predicted)** | 14 | 896 | 14 | 134.9M | 164.2M | 3.28B | 3.2×10¹⁸ | 3.7×10¹⁸ | +16% | **8.33** | 110k |
| S6 (stretch) | 20 | 1152 | 18 | 318.5M | 356.3M | 7.13B | 1.5×10¹⁹ | 1.7×10¹⁹ | +13% | 38.4 | 52k |

Reading the table:

- **S5 is 5.3× S3's compute and 2.2× S4's.** The backtest (S3 → S4) is a 2.4× extrapolation, and the final prediction (from S4) is another 2.2×. With 400M (S6) as the stretch target, the extrapolation from S4 becomes ~10×, which is a more impressive chart but needs a rented VM (38 h contiguous, beyond the repo's 20-hour rule).
- **The small rungs cannot reach 40% MFU on one A100.** 745k tokens/s for a 23M model is unrealistic, because kernel-launch and optimizer overheads dominate. This is harmless, since they cost minutes, but **measure MFU at S4–S5 only** and don't let small-rung MFU drive the budget.
- **Batch size:** keep a constant 256k tokens per step (128 × 2,048) for all rungs, so batch size does not confound the fit. That gives 1.8k steps at S1 and 12.5k at S5. On an A100 40 GB, S5 fits as micro-batch 16 × 2,048 with 8 accumulation steps in bf16 with SDPA. Confirm peak memory in E0.

### 3.3 Why WSD (warmup–stable–decay) instead of cosine

With cosine, every token budget needs its own run. With WSD, one run at constant LR can branch into short linear decays (20% of the branch's tokens) at 25%, 50% and 100% of the budget. Each size then yields three `(N, D)` points for ~15% extra compute instead of 75%. That turns 4 sizes into 12 points, enough to fit `L(N, D) = E + A/N^α + B/D^β` rather than a curve through 2–3 points. Check the WSD literature (e.g. the MiniCPM report and later "scaling laws with WSD" papers) for how the decay length affects final loss. Validate on S2 that WSD-100% matches a cosine run within the seed noise before relying on it.

### 3.4 Revised Track A compute and budget

| Job | Useful A100-h |
|---|---|
| Smoke and debugging | 2.0 |
| E2 LR sweep (S1×3 = 0.51, S2×3 = 1.68, S3×2 = 3.12); the best-LR runs double as ladder points | 5.3 |
| E3 S4 run 3.79 + WSD branches on S1–S4 (+15% = 0.91) | 4.7 |
| E7 second seeds S2 + S3 | 2.1 |
| E4 S5 predicted rung | 8.3 |
| E5 vi-share ablation at S2 (2 arms × 2 seeds) | 2.2 |
| **Total Track A** | **24.6** (the repo's base has 3.1 + 6.0 + 3.8 = 12.9) |

The new base total is 89.3 + 11.7 = **101.0 useful A100-h**. Using the repo's formula (useful ÷ goodput × 1.15 × 12 CU/h × US$0.0999):

- Pro+ (goodput 0.85): 136.6 paid h, 1,640 CU, **US$164** (currently US$145).
- Pro (goodput 0.75): 154.9 paid h, 1,859 CU, **US$186** (currently US$164).

That is +US$19–22. The plan of record (1,600 CU) needs one or two extra US$9.99 packs. The total stays under the US$250 cap. If money is tight, drop E5 to one seed (−1.1 h) before touching E2 or E7: the noise floor and the LR sweep are what make G3 believable.

---

## 4. Code to add (tested sketches)

All snippets ran in my environment. Pin and verify: **PyTorch ≥ 2.4** (`nn.RMSNorm`, `fused=True` AdamW, SDPA), **numpy ≥ 1.26**, **scipy ≥ 1.11** (scaling fit). Proposed layout:

```
src/vifm/pretrain/model.py      GPT + FLOP counter          (§4.1)
src/vifm/pretrain/data.py       resumable memmap stream      (§4.2)
src/vifm/pretrain/train.py      loop, WSD, checkpoints       (§4.3)
src/vifm/data/normalize.py      NFC + match keys             (§4.4)
src/vifm/data/dedup.py          MinHash-LSH                  (§4.4)
src/vifm/evals/contamination.py 13-gram overlap              (§4.5)
src/vifm/scaling/fit.py         L(N,D) fit + bootstrap       (§4.6)
configs/ladder/S1..S6.yaml      one file per rung
predictions/S5.json             committed before the S5 run
tests/test_pretrain_smoke.py, test_dedup.py, test_contamination.py, test_scaling_fit.py
```

### 4.1 Model (`src/vifm/pretrain/model.py`)

This is a pre-norm decoder with RMSNorm, rotary positions, SwiGLU, QK-norm (bounds attention logits, a cheap guard against the logit growth that causes late spikes), tied embeddings (essential at S1–S3, where the embedding matrix is a large share of parameters), depth-scaled init on residual output projections, and z-loss.

```python
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    n_layer: int = 14
    d_model: int = 896
    n_head: int = 14
    seq_len: int = 2048
    rope_theta: float = 10_000.0
    ffn_mult: float = 8 / 3          # SwiGLU hidden = mult * d, keeps ~8 d^2 FFN params


def rope_cache(cfg, device=None):
    hd = cfg.d_model // cfg.n_head
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=device).float() / hd))
    freqs = torch.outer(torch.arange(cfg.seq_len, device=device).float(), inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):                          # x: (B, H, T, hd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[: x.shape[-2]], sin[: x.shape[-2]]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h, self.hd = cfg.n_head, cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)   # QK-norm

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = int(cfg.ffn_mult * cfg.d_model / 64 + 0.5) * 64
        self.gate_up = nn.Linear(cfg.d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.attn = nn.RMSNorm(cfg.d_model), Attention(cfg)
        self.n2, self.mlp = nn.RMSNorm(cfg.d_model), SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = nn.RMSNorm(cfg.d_model)
        cos, sin = rope_cache(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():       # scale residual-branch outputs by depth
            if name.endswith(("proj.weight", "down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, z_loss: float = 1e-4):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        logits = F.linear(self.norm(x), self.emb.weight).float()      # tied unembedding
        if targets is None:
            return logits, None, None
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        z = torch.logsumexp(logits, dim=-1).pow(2).mean()               # z-loss keeps logits bounded
        return logits, ce + z_loss * z, ce

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "non_embedding": total - self.emb.weight.numel()}


def train_flops_per_token(cfg: GPTConfig, causal: bool = True) -> float:
    """6*N_total (tied logits included) + attention matmuls (12*L*T*d, halved for causal kernels)."""
    n_total = 12 * cfg.n_layer * cfg.d_model ** 2 + cfg.vocab_size * cfg.d_model
    attn = 12 * cfg.n_layer * cfg.seq_len * cfg.d_model * (0.5 if causal else 1.0)
    return 6 * n_total + attn
```

`train_flops_per_token(GPTConfig())` returns 1.14×10⁹ for S5, matching the §3.2 table. In `cost_model.py`, change `measure_mfu(params, tok_s, gpu)` to `measure_mfu(flops_per_token, tok_s, gpu)` and keep a deprecated wrapper so the existing tests still pass.

### 4.2 Resumable data stream (`src/vifm/pretrain/data.py`)

Tokens are stored once as a flat `uint16` memmap (vocab ≤ 65,535), with documents joined by an end-of-text token. The batch for a global step depends only on `(seed, step)`, so resume after a Colab disconnect is exact and needs no loader state.

```python
import numpy as np
import torch


class TokenStream:
    def __init__(self, path: str, seq_len: int, batch_size: int, seed: int = 0):
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len, self.batch_size = seq_len, batch_size
        n_windows = (len(self.tokens) - 1) // seq_len
        self.order = np.random.default_rng(seed).permutation(n_windows)

    def batch(self, step: int):
        start = (step * self.batch_size) % len(self.order)
        idx = np.take(self.order, np.arange(start, start + self.batch_size), mode="wrap")
        rows = np.stack([self.tokens[i * self.seq_len: i * self.seq_len + self.seq_len + 1] for i in idx])
        return (torch.from_numpy(rows[:, :-1].astype(np.int64)),
                torch.from_numpy(rows[:, 1:].astype(np.int64)))
```

Copy the shard to the Colab VM's local disk at session start rather than reading through the Drive FUSE mount. A 3.3B-token shard is 6.6 GB at 2 bytes per token. Log the batch indices of any step whose loss spikes, so the batch can be replayed (§6).

### 4.3 Training loop core (`src/vifm/pretrain/train.py`)

```python
import os, random, time
import numpy as np
import torch
from .model import GPT, GPTConfig
from .data import TokenStream


def wsd_lr(step, total, peak, warmup, decay_frac=0.2, floor=0.0):
    if step < warmup:
        return peak * (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return peak
    return floor + (peak - floor) * (total - step) / max(1, total - decay_start)


def param_groups(model, wd=0.1):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "emb" in n else decay).append(p)   # no WD on norms/embeddings
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def save_ckpt(path, model, opt, step, cfg):
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg.__dict__,
             "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                     "python": random.getstate(),
                     "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
             "git_commit": os.environ.get("GIT_COMMIT", "unknown")}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)                  # atomic: never a half-written checkpoint


def train(data_path, ckpt_path, cfg=GPTConfig(), total_steps=12_500, batch_size=16, accum=8,
          peak_lr=3e-3, warmup=500, ckpt_every_s=1200, device="cuda", seed=0, max_steps=None):
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(param_groups(model), lr=peak_lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=(device == "cuda"))
    step = 0
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
        torch.set_rng_state(st["rng"]["torch"]); np.random.set_state(st["rng"]["numpy"])
        random.setstate(st["rng"]["python"])
    stream = TokenStream(data_path, cfg.seq_len, batch_size, seed=seed)
    cmodel = torch.compile(model) if device == "cuda" else model
    last = time.time()
    end = total_steps if max_steps is None else min(total_steps, step + max_steps)
    while step < end:
        for g in opt.param_groups:
            g["lr"] = wsd_lr(step, total_steps, peak_lr, warmup)
        ce_sum = 0.0
        for micro in range(accum):
            x, y = (t.to(device, non_blocking=True) for t in stream.batch(step * accum + micro))
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                _, loss, ce = cmodel(x, y)
            (loss / accum).backward()
            ce_sum += ce.item() / accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            raise FloatingPointError(f"non-finite grad norm at step {step}: roll back")
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 50 == 0:
            print(f"step {step} ce {ce_sum:.4f} gnorm {gnorm:.3f} lr {opt.param_groups[0]['lr']:.2e}")
        if time.time() - last > ckpt_every_s or step == end:
            save_ckpt(ckpt_path, model, opt, step, cfg); last = time.time()
    return model
```

Notes:

- `ce.item()` forces a GPU sync on every micro-step. In production, accumulate on device and sync every 50 steps.
- Starting hyperparameters (verify against the published OLMo-2 configs for small models): AdamW β = (0.9, 0.95), weight decay 0.1 on matrices only, clip 1.0, warmup ≈ 2% of steps, z-loss 1e-4, peak LR from E2. Sweep E2 around 1e-3–6e-3 at S1, since small models tolerate high LRs.
- Profile once at S4 with `torch.profiler` (CUDA activities, 5 active steps after 10 warmup steps). Export a Chrome trace and check that data loading and `optimizer.step` are < 5% of step time, and that `torch.compile` reports no graph breaks (`TORCH_LOGS=graph_breaks`). On Colab, the usual MFU killers are the Drive mount, a too-small micro-batch, and running in fp32 because autocast was not entered.

### 4.4 Normalisation and dedup (`src/vifm/data/normalize.py`, `dedup.py`)

```python
import re, unicodedata

_TONE_FIX = {"oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
             "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
             "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy"}   # extend from a word list
_TONE_RE = re.compile("|".join(_TONE_FIX))
_WS = re.compile(r"\s+")

def nfc(text: str) -> str:                 # apply to ALL training text
    return unicodedata.normalize("NFC", text)

def match_key(text: str) -> str:           # ONLY for dedup / contamination keys
    t = _TONE_RE.sub(lambda m: _TONE_FIX[m.group(0)], nfc(text).lower())
    return _WS.sub(" ", t).strip()
```

```python
import hashlib
from collections import defaultdict
import numpy as np
from .normalize import match_key

NUM_PERM, BANDS, ROWS = 128, 16, 8             # LSH threshold ~ (1/16)^(1/8) = 0.71 Jaccard
_P = np.uint64((1 << 31) - 1)                  # Mersenne prime; a*x < 2^62 fits in uint64
_rng = np.random.default_rng(1234)
_A = _rng.integers(1, int(_P), NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, int(_P), NUM_PERM, dtype=np.uint64)

def shingles(text: str, k: int = 5) -> set[int]:
    toks = match_key(text).split()             # Vietnamese: space-separated syllables
    grams = (" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1)))
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") % int(_P)
            for g in grams}

def minhash(sh: set[int]) -> np.ndarray:
    x = np.fromiter(sh, dtype=np.uint64)
    return ((_A[:, None] * x[None, :] + _B[:, None]) % _P).min(axis=1)

def candidate_pairs(signatures: dict[str, np.ndarray]) -> set[tuple[str, str]]:
    pairs = set()
    for b in range(BANDS):
        buckets = defaultdict(list)
        for doc_id, sig in signatures.items():
            buckets[sig[b * ROWS:(b + 1) * ROWS].tobytes()].append(doc_id)
        for ids in buckets.values():
            pairs.update((a, c) for i, a in enumerate(ids) for c in ids[i + 1:])
    return pairs
```

**Choosing b and r.** A pair with Jaccard similarity s becomes a candidate with probability `1 − (1 − s^r)^b`. I computed three settings:

| b × r (n = b·r) | Threshold ≈ (1/b)^(1/r) | P at s = 0.5 | s = 0.6 | s = 0.7 | s = 0.8 | s = 0.9 |
|---|---|---|---|---|---|---|
| 20 × 5 (100) | 0.55 | 0.47 | 0.80 | 0.975 | 1.00 | 1.00 |
| **16 × 8 (128)** | **0.71** | 0.06 | 0.24 | 0.61 | 0.95 | 1.00 |
| 14 × 9 (126) | 0.75 | 0.03 | 0.13 | 0.44 | 0.87 | 1.00 |

I recommend 16 × 8. It catches 95% of pairs at s ≥ 0.8 (syndicated news with different headers) and sends few s ≈ 0.5 pairs to verification. Verify each candidate with the signature agreement (an estimate of Jaccard) ≥ 0.7, then keep one document per connected component (union-find), preferring the longest or the earliest crawl. In my test, an NFD-encoded copy with "hợp lý → hợp lí" was flagged with estimated Jaccard 0.76, and an unrelated sentence scored 0.0. For tens of millions of documents, use a compiled implementation (e.g. `datasketch` ≥ 1.6, or a Rust/Spark dedup tool) with the same shingling and parameters, and keep this module as the reference implementation and test oracle.

### 4.5 Contamination (`src/vifm/evals/contamination.py`)

```python
from vifm.data.normalize import match_key

def ngrams(text: str, n: int = 13) -> set[str]:
    t = match_key(text).split()
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}

def build_eval_index(eval_texts: dict[str, str], n: int = 13) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for item_id, text in eval_texts.items():
        for g in ngrams(text, n):
            index.setdefault(g, set()).add(item_id)
    return index

def scan_shard(lines, index, n: int = 13) -> set[str]:
    hit: set[str] = set()
    for line in lines:
        for g in ngrams(line, n):
            hit |= index.get(g, set())
    return hit
```

Run it over every training shard (Track A) and over the CPT/SFT data (Track B), against every eval set. For short items (fewer than 13 syllables, e.g. generated arithmetic prompts), check the exact normalised string instead. Report hits per eval set. Then **drop contaminated items from the eval set**, not from training (it is cheaper and keeps the training run fixed), and report scores on the clean subset.

### 4.6 Scaling fit (`src/vifm/scaling/fit.py`)

```python
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

def _huber(r, delta=1e-3):
    a = np.abs(r)
    return np.where(a < delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))

def fit(N, D, L, inits=None):
    """L(N, D) = E + A/N^alpha + B/D^beta, fitted in log space with a Huber loss."""
    N, D, L = map(np.asarray, (N, D, L))
    def obj(th):
        a, b, e, alpha, beta = th
        pred = logsumexp([a - alpha * np.log(N), b - beta * np.log(D), np.full_like(L, e)], axis=0)
        return _huber(pred - np.log(L)).sum()
    grid = inits or [(a, b, e, 0.3, 0.3) for a in (0, 5, 10) for b in (0, 5, 10) for e in (-1, 0.5)]
    return min((minimize(obj, g, method="L-BFGS-B") for g in grid), key=lambda r: r.fun).x

def predict(th, N, D):
    a, b, e, alpha, beta = th
    return np.exp(a) / N ** alpha + np.exp(b) / D ** beta + np.exp(e)

def bootstrap_interval(N, D, L, N_t, D_t, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    N, D, L = map(np.asarray, (N, D, L))
    th0 = fit(N, D, L)
    preds = [predict(fit(N[i], D[i], L[i], inits=[tuple(th0)]), N_t, D_t)
             for i in (rng.integers(0, len(L), len(L)) for _ in range(n_boot))
             if len(set(N[i])) >= 3]
    return predict(th0, N_t, D_t), np.percentile(preds, [10, 90])
```

Fit on **held-out** loss, Vietnamese and English separately, measured at the end of each WSD decay branch, not on the noisy training loss. Write `predictions/S5.json` with `{fit params, point prediction, 80% interval, naive prediction, data commit, config hash}`, then `git tag s5-prediction` and push **before** the S5 job starts. The tag's timestamp is the proof of pre-registration.

### 4.7 Grader fix (`factor_eval.py`, replace `_BOXED`, `_FINAL`, `_normalise`)

```python
from collections import Counter

_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")         # one nesting level: 2^{3}
_FINAL = re.compile(r"(?:final answer|đáp án cuối cùng|đáp án)\s*[:=]?\s*([^\n]+)", re.IGNORECASE)
_YES, _NO = {"yes", "có", "đúng", "phải"}, {"no", "không", "sai"}

def _normalise(s: str) -> str:
    s = s.strip().lower().replace(" ", "").replace("×", "*").replace("·", "*").replace("\\times", "*")
    s = s.replace("{", "").replace("}", "").rstrip(".")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", s):                       # 5.003 (vi) / 5,003 (en)
        s = re.sub(r"[.,]", "", s)
    if s in _YES:
        return "yes"
    if s in _NO:
        return "no"
    if "*" in s or "^" in s:                                            # order-insensitive factorisation
        c = Counter()
        for part in s.split("*"):
            p, _, e = part.partition("^")
            if not p.isdigit() or (e and not e.isdigit()):
                return s
            c[int(p)] += int(e or 1)
        return "*".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sorted(c.items()))
    return s
```

Tests to add: the five rows of the F6 table, each expecting 1, plus `\boxed{1627} hoặc \boxed{5003}`, which must stay 0.

---

## 5. Vietnamese data pipeline (Track A and Track B CPT)

### 5.1 Stages and thresholds (starting values **[A]**, tune on a 1,000-document audit)

| Stage | Rule | Why | Check |
|---|---|---|---|
| 1. Normalise | NFC on all text; strip control characters; repair mojibake (e.g. with `ftfy`, version to verify) | NFC/NFD mixing silently splits the vocabulary | % of docs changed by NFC |
| 2. Language ID | fastText-style LID (verify model and licence), keep `vi` with p ≥ 0.65 (and `en` for the English share) | Code-switched pages are common; too strict a cut removes tech text | Read 200 docs near the cut |
| 3. Heuristic quality | 50 ≤ syllables ≤ 100k; ratio of syllables with Vietnamese diacritics 0.25–0.75 for `vi` (≈0 means no diacritics, i.e. telex or ASCII-stripped text; very high means lists or keywords); duplicate-line fraction ≤ 0.3; symbol-to-word ratio ≤ 0.1; drop pages that are mostly navigation or lists | Diacritic-free Vietnamese teaches the model to strip tones; SEO pages are repetitive | Per-rule removal %, audit 100 removed docs per rule |
| 4. Exact dedup | Hash of `match_key(doc)`; also drop lines repeated > N times across a domain (boilerplate) | Cheap, removes mirrors | Count |
| 5. Near-dup | MinHash-LSH 16 × 8 on syllable 5-grams, verify ≥ 0.7, one survivor per cluster (§4.4) | Syndicated news; duplicates waste compute and inflate memorisation | Cluster-size histogram; read 20 clusters |
| 6. PII | Regex for phone numbers (+84 / 0 followed by 9–10 digits), emails, ID numbers (CCCD: 12 digits) → mask | Legal and ethical exposure | Precision on 200 hits |
| 7. Decontaminate | §4.5 against all eval sets and the repo's own docs | G7 | `reports/contamination.json` |
| 8. Tokenize and shard | uint16 memmap per mix, with a manifest of source, doc count, token count and hash | Reproducibility | Manifest committed |

Keep a **held-out set per domain** (news, Wikipedia, forum, legal/administrative, ≥ 5 MB each), split off **before** dedup, plus a cross-split near-dup check so held-out documents have no near-twins in training. These are the BPB sets for G3, G10 and the scaling fit.

**Possible quality-classifier ablation (later, not required for phase 1):** a small classifier trained on Vietnamese Wikipedia / reputable news (positive) vs random web (negative), keeping the top X%. Test it as a 2-arm ablation at S2, because a classifier can over-select one register (news) and hurt the conversational Vietnamese the demo needs.

### 5.2 Volume arithmetic **[A]**

Track A needs 3.3B tokens at S5. With 50% Vietnamese, that is 1.65B Vietnamese tokens. If the Track A tokenizer gives ~1.4 tokens per Vietnamese syllable **[A, measure in E1]**, that is ~1.2B syllables, roughly 4–6 GB of UTF-8 text, before filtering. Expect pipeline losses of 40–70% **[A]**, so plan for 10–15 GB of raw Vietnamese text. Start from corpora that are already deduplicated within themselves and still run cross-source dedup. Because the run is a single epoch, no data repeats. Record the per-source token counts in the data card.

### 5.3 Data card (`docs/data/vi-data-card.md`)

List for each source: name, version or date, URL, licence, token count after each stage, language share, domain share, known issues, and removal rationale. Add the CPT and SFT sources for Track B. Funders and any future public-data partner will ask for this first, and the policy note's "Make in Vietnam / national data" angle depends on it.

### 5.4 Tokenizer for Track A

- Train byte-level BPE (Hugging Face `tokenizers` ≥ 0.19, verify) on an NFC sample of the final mix, with the same vi/en ratio as training.
- Pre-tokenizer: split digits individually. This directly serves the arithmetic story in plan §1.3, and the existing `number_splits` check will show it.
- Vocabulary: compare 32k / 48k / 64k. At S1, a 64k vocabulary would put 25M parameters in embeddings against 10.6M in the blocks, which distorts the ladder. Pick the smallest vocabulary within 3% of the best Vietnamese bytes per token.
- Report **bytes per token** and tokens per 1,000 syllables against two existing multilingual tokenizers. Remember that Vietnamese letters with diacritics take 2–3 bytes in UTF-8, so **BPB is comparable across tokenizers within a language, not across languages**. Never compare vi BPB with en BPB in the pitch.

---

## 6. Training-stability runbook (Track A; also applies to Track B CPT)

The plan's §7 alert thresholds are good. Add a diagnosis order, so a spike costs an hour instead of a day:

| Symptom | Ranked hypotheses | Check | Action |
|---|---|---|---|
| Loss > 1.5× its 200-step median, then recovers | 1. Bad batch (garbage or binary text, a very long repeated string); 2. LR slightly too high | Replay the logged batch indices on the last checkpoint; decode and read the batch | Exclude those windows from the order (keep the list in git); continue |
| Spike that does not recover, gnorm rising for 100+ steps | 1. LR too high for this width; 2. attention-logit growth; 3. output-logit drift | Plot max attention logit per layer, logsumexp of the output logits, per-layer gnorm | Roll back 1–2 checkpoints, cut LR 0.7×, confirm QK-norm and z-loss are on; if it recurs, add 20% more warmup |
| NaN or inf | 1. fp32 path missing (loss computed in bf16); 2. division in a custom norm; 3. corrupt checkpoint | Run the same step in fp32; `torch.autograd.detect_anomaly` on one step | Fix the dtype path; restore the previous checkpoint; checkpoints are atomic, so the previous one is intact |
| Loss plateaus well above the fit's line | 1. Data order not shuffled (one domain at a time); 2. warmup too long or LR too low; 3. tokenizer mismatch between the data and the model config | Check per-domain loss; compare against the E2 sweep | Fix and rerun; never "fix" by changing the fit |
| Throughput drops > 30% | 1. Colab gave a different GPU; 2. Drive I/O; 3. recompiles | `nvidia-smi`; data time per step; `TORCH_LOGS=recompiles` | Copy shards to local disk; fix dynamic shapes |

Write a short blameless postmortem for every incident that cost > ½ day, as the plan already says. Also record in the run log which hypothesis was right; after phase 1, this table becomes your own data.

---

## 7. Changes to the documents (copy-ready)

1. **README:**
   - Status table: add rows "Track A training code: ⏳ (src/vifm/pretrain)", "Vietnamese data pipeline: ⏳", "Contamination check: ⏳", and turn them to ✅ as they land.
   - Under "Two tracks", replace "Predict the loss of the largest model before training" with "Pre-register the S5 loss prediction as a git tag before training (docs/pretrain/scaling-prediction.md)".
   - Replace the 8139881 demo line with "a number chosen by the audience".
2. **Plan (en and vi):**
   - Add a "Superseded decisions" box (F10).
   - Replace G3's threshold with the four-part rule in §3.1.
   - G5: measure on generated numbers; 8139881 is illustrative only.
   - G7: link `contamination.py`.
   - §5.1: BPB "per language, never across languages".
   - §3 Track A: replace 20M/60M/150M with S1–S5 and the experiment table.
3. **Budget (en and vi):**
   - §1 A10: replace with the attention-inclusive formula and the N definition.
   - §3.1: replace the three Track A rows with §3.4's table and update totals (base 101.0 useful h).
   - §3.2: recompute with `python -m vifm.budget.cost_model` after updating `JOBS`.
   - §0: explain US$145–165 vs US$185–195.
   - Add a "data processing" line (CPU, storage for 10–15 GB raw and the shards, ~US$0 compute on Colab CPU, but 1–2 engineer-days).
4. **New docs:** `docs/pretrain/track-a-recipe.md` (architecture, hyperparameters, configs), `docs/pretrain/scaling-prediction.md` (protocol plus a pre-registration template), `docs/pretrain/stability-runbook.md` (§6), `docs/pretrain/track-b-cpt.md` (F11), `docs/data/vi-data-card.md` (§5.3).
5. **ERRATA:** add a row for the `6·N·D` underestimate (F4) once the budget is updated.

## 8. Entry for `docs/reviews/README.md`

| # | Role | Status | Changes applied |
|---|---|---|---|
| 1 | Research engineer, pretraining | Open | F1–F12; see `docs/reviews/pretraining-research-engineer.md` |

Track each F-number as a GitHub issue with the label `review:pretraining`, and close it with the commit that fixes it, so the table can link evidence.

---

## 9. Revised month-1 sequence (fits Colab Pro, US$9.99)

| Week | Work | Output committed to git |
|---|---|---|
| 1 | Grader fix (F6), doc reconciliation (F10), FLOP fix (F4), pretraining smoke test on CPU (F1) | Green CI with new tests |
| 1–2 | Data pipeline on a 1 GB slice; tokenizer study E1 (CPU only) | Data card v0, tokenizer report |
| 2 | E0 throughput calibration at S2 (≈0.5 A100-h); first S1 run on T4/L4 | Measured MFU and goodput replacing A2, A7, A8 |
| 3–4 | E2 LR sweep S1–S2 (≈2.2 A100-h, within the 8.3 h of one Pro month); contamination report v0 | Loss curves, LR-vs-width plot |

Month 2 (Pro+) then runs S3, S4, the backtest, the pre-registration and S5, as in the existing plan of record. **What the funder sees at the end of month 1 is a working Vietnamese pretraining stack with real curves, not a plan.**

## 10. Uncertainty and what to check

- Every hour and dollar figure above inherits the repo's assumptions (312 TFLOP/s, 40% MFU, Colab CU rates). Replace them with E0 measurements. Small-model MFU on one A100 may well be 25–35%, which would raise the S5 hours from 8.3 to ~9.5–13.
- The seed-noise level (A4) and the data-volume yield (§5.2) are assumptions. E7 and the pipeline counts will replace them.
- Areas that move quickly and are only sketched here: compute-optimal token ratios for small multilingual models (ratios far above 20 tokens/param are now common in practice for inference-oriented models), WSD and other schedules, and data-quality classifiers for low-resource languages. Before finalising the recipe, read the current OLMo-2 technical report and configs, the Chinchilla paper and its later replication work on fitting `L(N, D)`, the MiniCPM/WSD reports, and the FineWeb-2 documentation on multilingual filtering.
- Licence terms of every dataset and base model must be checked by the team. This review does not give legal advice.
