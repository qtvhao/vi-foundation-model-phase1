# Phase 1 Proof-of-Capability: What the Mac Mini M2 Model Must Achieve

> **Superseded decisions (updated after review 01, see [README → Decisions fixed](../../README.md#quyết-định-đã-chốt)).**
> - A1 confirmed: 8 GB Mac Mini M2. A5 overridden: **Vietnamese is required** in phase 1.
> - §2.4 overridden: **Omni stays in phase 1 as adapters** on the ~1B model (≤ ~20% of compute, first cut if gates slip).
> - §4 lists gates G1–G8; **G9–G11** are in the budget doc §5.4. G3 is replaced by the pre-registered protocol in [`docs/pretrain/scaling-prediction.md`](../pretrain/scaling-prediction.md).
> - Track A ladder 20M/60M/150M is replaced by S1–S5 ([`docs/pretrain/track-a-recipe.md`](../pretrain/track-a-recipe.md)). 8139881 is illustrative only; G5 is measured on freshly generated numbers.

**Audience:** founding team and the people who will approve hardware for the next phase.
**Question asked:** in this phase we must show the model has potential and that the team has mastered the technology, so that we can raise hardware for later phases. What must the model running on a Mac Mini M2 achieve?
**Short answer:** the Mac Mini model is not supposed to be impressive in absolute terms. It is supposed to be *convincing evidence* of four things: (1) the team can train a language model from scratch and predict how it will scale; (2) the team can post-train it so that it measurably improves on verifiable tasks; (3) the measurement behind every claim is trustworthy (confidence intervals, seeds, contamination checks, a frozen harness); and (4) the full loop of train → quantise → run locally → evaluate already works end to end, so more hardware converts directly into a bigger model rather than into infrastructure work. Section 4 turns this into eight pass/fail gates.

---

## 0. Assumptions (stated because the request leaves them open)

| # | Assumption | Why it matters | How to confirm |
|---|---|---|---|
| A1 | Mac Mini M2 base configuration: 8 GB unified memory, ~100 GB/s memory bandwidth. 16/24 GB variants exist. | Sets the model-size ceiling for local inference. | `system_profiler SPHardwareDataType` on the demo machine. |
| A2 | Training compute for phase 1 is Colab Pro (or Pro+) plus possibly short rented GPU time; no dedicated cluster. | Sets the size of model that can honestly be called "from scratch". | Check the current Colab compute-unit price and A100/L4 burn rate on the billing page; these change often. |
| A3 | A100-class GPU at ~40% model FLOPs utilisation (MFU) when available. **Assumed**, not measured. | Drives all training-time estimates below. | Measure tokens/s on the first 500 steps of a real run and recompute. |
| A4 | The audience is technical enough to read a loss curve and a confidence interval, but will decide on a one-page summary. | Shapes the evidence pack (section 9). | — |
| A5 | Vietnamese capability is desirable but not required in phase 1. | Affects data mix and one optional eval. | Decide with the team; if required, add a Vietnamese held-out perplexity set and a Vietnamese QA set. |

All thresholds in this report are **proposals**. Where a threshold depends on a baseline you have not yet measured, the rule is "set it relative to the measured baseline", and I say so.

---

## 1. Why the from-scratch model cannot answer "largest prime divisor of 8139881"

The expected answer is correct: 8,139,881 = 1,627 × 5,003, and both factors are prime. The failure is expected, and explaining it well is itself evidence of mastery.

**1.1 The question is computation, not recall.** No web text contains this number's factorisation, so a model that only learned next-token prediction from web text has nothing to retrieve. It has to *execute an algorithm*.

**1.2 How long is the algorithm?** √8,139,881 ≈ 2,853. Trial division finds the smaller factor 1,627 first, which requires testing every prime up to 1,627: 258 primes (π(1627) = 258). It then must confirm that 5,003 is prime by testing primes up to √5003 ≈ 70.7: 19 more primes. That is about 277 multi-digit division checks, all of which must be correct.

If each step is independently right with probability p, end-to-end success ≈ p^277:

| per-step accuracy p | p^277 |
|---|---|
| 0.99 | 0.062 |
| 0.995 | 0.25 |
| 0.999 | 0.76 |

Even a model that is 99% reliable per arithmetic step succeeds about 6% of the time. (Independence is a simplifying assumption; real errors are correlated, which usually makes it worse.)

**1.3 Tokenisation fights arithmetic.** Depending on the tokenizer, "8139881" is split into chunks such as `813|988|1` or into single digits. Chunked number tokens hide place value from the model, which is one well-known reason small models fail at multi-digit arithmetic. Check with `tokenizer.tokenize("8139881")`.

**1.4 A base model is not trained to work step by step or stop.** Without instruction tuning and reasoning post-training it will continue the text in whatever style the pretraining data suggests, often producing a confident number.

**1.5 There is no verifier in the loop.** Reasoning models acquire long arithmetic chains largely through reinforcement learning with verifiable rewards (RLVR): the model is rewarded only when an automatic checker confirms the final answer. A from-scratch base model has had none of this.

**1.6 The right product behaviour is tool use.** Even large frontier models are expected to call a calculator or code interpreter for this. For a ≤1B model on a Mac, `sympy.factorint(8139881)` through a sandboxed Python tool is the correct design, and "the model knows when to call the tool and reads its result correctly" is a measurable, valuable skill.

**1.7 One question is not an evaluation.** The single failure tells us almost nothing about the model. Replace it with a generated set (section 5.2): 1,000 semiprimes and composite numbers stratified by digit length, scored by an exact verifier, with and without tools. That turns an anecdote into a capability curve ("accuracy vs number of digits"), which is far more persuasive to funders.

**Diagnostic ladder to run on the current model (1–2 days):**
1. Tokenizer check on 50 numbers of 3–10 digits.
2. Single-step arithmetic probe: 500 random 4-digit ÷ 2-digit divisibility questions, exact-match. This estimates p.
3. Same question with an explicit step-by-step prompt (chain of thought).
4. Same with a Python tool available.
5. Plot accuracy vs digit length for each condition. If (2) is low, the fix is data/tokenisation/SFT; if (2) is high but (3) fails on long numbers, the fix is RLVR and tools; if (4) fails, the fix is tool-call formatting in SFT.

---

## 2. Answers to the side questions

### 2.1 Is Colab Pro enough?
Enough for the **from-scratch track at small scale** and for **post-training a ~1B open base model**; not enough to pretrain a competitive 1B model from scratch.

Training compute ≈ 6 × N (parameters) × D (tokens). At an assumed 312 TFLOP/s peak (A100 bf16) × 40% MFU ≈ 1.25 × 10^14 FLOP/s:

| Model | Tokens (≈20 tokens/param, compute-optimal rule of thumb) | FLOPs | A100-hours (assumed MFU 40%) |
|---|---|---|---|
| 150M | 3B | 2.7 × 10^18 | ~6 |
| 400M | 8B | 1.9 × 10^19 | ~43 |
| 1B | 20B | 1.2 × 10^20 | ~267 |

Colab Pro's monthly allowance has historically bought on the order of single-digit to low-double-digit A100-hours; Pro+ several times more. **Verify current pricing and availability**; A100s are not guaranteed and sessions can be pre-empted. Practical rules: checkpoint every 15–30 minutes to Google Drive or a bucket, make the data loader resumable by global step, log the exact git commit and config with each checkpoint, and keep the training code identical to what you would run on a cluster (this is part of the "mastery" story).

### 2.2 Can we use the OLMo codebase and datasets?
Yes, and it is the strongest option for this phase. OLMo releases training code (OLMo-core), data (Dolma and the later OLMo mixes) and intermediate checkpoints openly. Confirm the current licences before you start (historically Apache-2.0 for code and ODC-BY for data) and record them in the model card.

The real value is the **reference curves**: you can train a small OLMo-style model with your own pipeline and compare your loss and eval curves against public checkpoints at matched tokens. Public suites of small models with checkpoints also exist (for example the Pythia suite, and AI2's small-model data-recipe suites; check what is currently released). Matching a published curve with your own run is far more convincing than any single benchmark score.

Be precise in the claim: "trained from scratch using the OLMo recipe and open data" is honest and respectable. Do not describe a fine-tuned OLMo checkpoint as from-scratch; keep the two tracks (section 3) labelled separately.

### 2.3 Can it run inference on a Mac Mini M2?
Yes, for models up to about 1–3B on 8 GB, and up to about 7–8B on 16–24 GB at 4-bit. Decode speed is mostly limited by memory bandwidth: every token reads all weights once.

Upper bound on decode speed ≈ bandwidth ÷ weight bytes (estimate; measure):

| Model | 4-bit weights | Theoretical ceiling at 100 GB/s | Expect in practice (~50–60% of ceiling, assumed) |
|---|---|---|---|
| 400M | ~0.25 GB | ~400 tok/s | ~150–250 tok/s |
| 1B | ~0.6 GB | ~170 tok/s | ~80–100 tok/s |
| 3B | ~1.8 GB | ~55 tok/s | ~25–35 tok/s |

Tooling: Apple MLX (`mlx-lm`) or `llama.cpp` with GGUF; both support 4-bit quantisation. Verify the versions you pin.

### 2.4 Should it be an omni / multimodal model?
**Not in phase 1.** Every modality multiplies data, compute and evaluation work, and dilutes the text-model evidence that funders will scrutinise. Recommended path:
- Phase 1: text-only, with tool calling.
- Phase 1.5 stretch (only if phase 1 gates pass early): a vision adapter in the standard "frozen image encoder + small projector + language model" pattern, trained on chart and screenshot QA. This is the cheapest bridge to the chart-reading and computer-use benchmarks on your list.
- Phase 2+: native multimodal pretraining or audio, with real hardware.

### 2.5 Is it a basis for the listed benchmarks later?
Yes as **infrastructure**, no as **scores**. I cannot verify every version number on the list (Terminal-Bench 4.0, FrontierCode v1.1, CursorBench 4.0, GDPVal-AA v2.1, AutomationBench, HLE, Terminal-Bench-Science 0.1, OSWorld 2.1, Chartography Benchmark); check each one's current release, licence, harness and contamination policy before committing. What I can say with confidence:

- These are agentic, frontier-level benchmarks (terminal tasks, software engineering, professional work products, very hard expert questions, GUI computer use, chart understanding). A ≤1B model will score at or near zero on all of them.
- A score at the floor carries no signal: you cannot distinguish a better model from a worse one, and a "0% → 0%" chart hurts a fundraising pitch.
- What phase 1 should deliver is **harness readiness**: the model speaks a tool-call format that an agent loop can drive, it can run in a sandboxed terminal, and you have run a 10–20 task smoke subset of one terminal-style benchmark to prove the pipeline works end to end. Report this as "pipeline verified", never as a capability score.

Mapping for later phases:

| Benchmark family | Needs | Earliest phase with a non-floor signal (estimate) |
|---|---|---|
| Terminal / terminal-science tasks | tool use, long horizons, shell sandbox | Phase 2 (7B+ with RL on terminal environments) |
| Coding benchmarks (FrontierCode, CursorBench style) | code RL, repo-level context | Phase 2–3 |
| Professional-work benchmarks (GDPVal style, AutomationBench) | long documents, tools, judged outputs | Phase 3 |
| HLE | expert knowledge + reasoning; partly multimodal | Phase 3 |
| OSWorld / charts | vision + GUI actions | Phase 2 only if the vision track starts |

### 2.6 How the listed roles map to phase-1 evidence

| Role | Phase-1 evidence the demo should contain |
|---|---|
| Research Engineer / Scientist – Pre-training | From-scratch runs, scaling-law fit with a held-out prediction, data-mix ablation, matched-token comparison to public curves |
| Research Engineer – RL Velocity | RLVR loop (GRPO-style) with a deterministic verifier; reward and accuracy curves across 3 seeds; time per RL iteration |
| Staff Software Engineer – Code RL | Sandboxed code/tool executor, verifier for code outputs, tool-call validity rate |
| Research Scientist / Engineer – Interpretability | Probing or sparse-autoencoder study on the small model (e.g., where digit position or divisibility is represented), plus one causal intervention |

---

## 3. Two tracks, kept separate

**Track A — "We can build it" (from scratch).**
- Scaling ladder: 3–4 sizes, e.g. 20M, 60M, 150M parameters (plus 400M if compute allows), each trained compute-optimally on the same OLMo-style data and code.
- Fit loss vs compute on the smaller sizes, **predict the next size's final loss before training it**, then train it and report prediction error. This single chart is the best argument for hardware: "our predictions hold; with X GPU-hours we expect loss Y and these capabilities."
- One data ablation at 60M (e.g., +math/code share, or +Vietnamese share) with 2 seeds.
- Short SFT so the 150M/400M model can follow a chat template.

**Track B — "We can make it useful" (post-training on an open ~1B base).**
- SFT on instruction + tool-call data (calculator/Python), then RLVR with exact verifiers on arithmetic, number theory and small math word problems.
- This is the model that answers the 8139881 question on the Mac, by calling a tool.
- Optional: distillation of reasoning traces from a larger open model into the 1B model, if licences allow.

The Mac Mini demo runs **both** models side by side: Track A shows ownership of the stack; Track B shows the team can produce something useful with the same methods.

---

## 4. What the Mac Mini M2 model must achieve: eight gates

Each gate is pass/fail, measured by a frozen, versioned harness, and reported with uncertainty. Thresholds marked † should be re-set after measuring the baseline in week 1.

| Gate | What must be true | Proposed threshold | How measured |
|---|---|---|---|
| **G1 Runs locally** | Both models run on the 8 GB Mac Mini M2 with 4-bit weights, no swap, stable over a 500-prompt soak test | Weights ≤ 2 GB; decode ≥ 30 tok/s (Track B 1B) and ≥ 100 tok/s (Track A ≤400M); time to first token ≤ 1.5 s at 1k-token prompt; 0 crashes in 500 prompts | Benchmark script logs tok/s, TTFT, peak memory; report median and p95 |
| **G2 Quantisation does not break quality** | 4-bit model ≈ bf16 model on the core suite | Paired accuracy drop ≤ 2 pp with 95% CI upper bound ≤ 3 pp; held-out bits-per-byte increase ≤ 3% | Same items scored on GPU (bf16) and Mac (4-bit); paired bootstrap |
| **G3 Scratch-training mastery** | Track A loss curves are healthy and predictable | Scaling-law prediction of the largest model's final loss within ±3%†; no unexplained loss spikes; benchmark scores within the 95% CI of a public reference model of similar size and tokens† | Loss logs, fit on smaller sizes, matched-token comparison |
| **G4 Verifiable reasoning gain from post-training** | RLVR measurably improves Track B on held-out verifiable tasks | Accuracy gain over SFT-only with 95% CI excluding 0 in each of 3 seeds; no drop > 2 pp on guardrail evals (general QA, instruction following) | Generated arithmetic/number-theory set (section 5.2), paired comparison |
| **G5 Tool use works** | Model calls the tool when needed and uses the result | ≥ 98% syntactically valid tool calls; ≥ 95% correct on factorisation of numbers ≤ 10^8 with tool†; the 8139881 question answered correctly in ≥ 19/20 sampled runs at temperature 0.7 | Tool-call parser + exact verifier |
| **G6 Honest when unable** | Without a tool, the model does not confidently state wrong answers on long computations | "Confident wrong" rate (wrong final answer with no hedge or tool request) on 8+-digit numbers lower than SFT baseline, and ≤ 20%† | Rule-based detector of hedges/tool requests, validated on 100 hand-labelled outputs |
| **G7 Measurement hygiene** | Every number in the pitch is reproducible and uncontaminated | Harness version, prompt template, decoding params and seed recorded per result; n-gram overlap check between training data and every eval set; frozen golden set of 200 items rerun on each checkpoint | Eval manifest + contamination report |
| **G8 Interpretability starter result** | The team can look inside its own model | One probing or SAE result with a causal check (e.g., ablating a found direction changes arithmetic accuracy beyond seed noise) | Notebook + one-page write-up |

**Minimum to ask for hardware:** G1, G2, G3, G4, G7 must pass. G5 and G6 make the demo memorable. G8 supports the interpretability hires but is not blocking.

---

## 5. Evaluation suite for phase 1

### 5.1 Choose evals that have signal at this scale
A benchmark is useful only if the model's score is well above chance and below ceiling, and differences between checkpoints exceed noise. For ≤1B models:

| Eval | Role | Type of check | Notes |
|---|---|---|---|
| Held-out bits-per-byte (BPB) on 3 domains (web, code, math; + Vietnamese if A5) | Track A primary | Deterministic | Comparable across tokenizers, unlike per-token perplexity |
| HellaSwag, ARC-Easy, PIQA (log-likelihood scoring) | Track A secondary, comparison with public models | Deterministic multiple choice | Use the same scoring variant as the reference you compare with |
| MMLU | Guardrail only | Multiple choice | Near 25% (chance) for small models; do not headline it |
| Generated arithmetic & number theory (5.2) | Track B primary | Exact verifier | Infinite fresh items; no contamination risk if generated after training |
| GSM8K-style word problems | Track B secondary | Exact-match after answer extraction | Check contamination; consider a freshly written 200-item variant |
| Instruction-following / chat sanity (100 prompts) | Guardrail | LLM judge validated against human labels (5.4) | Catches post-training regressions |
| Tool-call validity | G5 | Parser | Code-based check, no judge needed |
| Agent harness smoke test (10–20 tasks) | Readiness only | Benchmark's own checker | Report pass/fail of the pipeline, not a score |

### 5.2 The generated verifiable set (replaces the single prime question)
- 1,000 items, stratified: 4, 6, 8, 10, 12-digit numbers (200 each); half semiprimes, half random composites; plus 200 single-step divisibility items to estimate per-step accuracy p.
- Questions: largest prime factor, full factorisation, "is N prime".
- Grader: exact integer comparison after extracting the last boxed or final integer; reject outputs with multiple conflicting final answers.
- Seeded generator committed to git; regenerate a fresh set for the final report so no item could have been seen in training.
- Report accuracy by digit length, with and without tool, for SFT-only vs SFT+RLVR.

### 5.3 Error analysis before metrics
Before trusting any automated metric, read 100 failure outputs per model and write a free-form note for each, then group the notes into failure categories (e.g., "wrong tool argument", "ignores tool result", "arithmetic slip at step k", "never stops", "format not extractable"). Keep reading until new categories stop appearing. Each recurring category becomes either a code check or a judged criterion. This is cheap (a day) and prevents measuring the wrong thing, especially answer-extraction failures that masquerade as reasoning failures.

### 5.4 If an LLM judge is used (chat sanity only)
- Two people label 150 outputs pass/fail with a written rubric; measure agreement (Cohen's κ) and resolve disagreements to refine the rubric.
- Split labels: ~20 as judge prompt examples, ~65 dev, ~65 test. Never put dev/test items in the prompt.
- Report judge true-positive and true-negative rates on test. Correct the observed pass rate for judge error: θ̂ = (p_obs + TNR − 1) / (TPR + TNR − 1), and bootstrap over the test labels for a CI.
- Prefer code checks everywhere else; this suite is mostly verifiable by construction.

---

## 6. Statistical analysis plan

**6.1 Confidence intervals.** For accuracy p on n independent items, SE = √(p(1−p)/n); use the Wilson interval for small n or extreme p. Half-widths of the 95% CI:

| p | n = 200 | n = 500 | n = 1,000 |
|---|---|---|---|
| 0.1 | ±4.2 pp | ±2.6 pp | ±1.9 pp |
| 0.3 | ±6.4 pp | ±4.0 pp | ±2.8 pp |
| 0.5 | ±6.9 pp | ±4.4 pp | ±3.1 pp |

Implication: on a 200-item benchmark, differences under ~7 pp are not evidence of anything. Do not put such a comparison in the pitch.

**6.2 Paired comparisons.** Two models scored on the same items should be compared item by item (paired bootstrap, or McNemar's test on discordant pairs). Pairing removes item difficulty from the variance. For an unpaired design, the rough sample size per arm for 80% power at α = 0.05 is n ≈ 16σ²/δ²; with σ² = 0.21 (p ≈ 0.3) and δ = 5 pp, n ≈ 16 × 0.21 / 0.0025 ≈ 1,344 per arm. Pairing typically cuts this substantially, which is why 1,000 generated items are enough for G4.

**6.3 Seed variance.** Run 3 seeds for every claim about a training method (G4 and the data ablation). Report mean, between-seed SD, and each seed. A gain smaller than the between-seed spread is not a result. For decoding noise, sample k = 4 completions per item at temperature > 0 and average per item before bootstrapping.

**6.4 Checkpoint noise.** Evaluate at fixed token intervals; plot the curve, not a single point. Smooth eval curves with a running mean over 3 checkpoints only for display; make decisions on raw values with CIs.

**6.5 Multiple comparisons.** The suite has ~10 metrics × several models. Pre-register the primary metric per gate (section 4). For secondary metrics, apply Holm correction or treat them as exploratory and say so.

**6.6 Small slices.** When reporting by digit length or domain, small slices are noisy. A simple hierarchical model (per-slice accuracy partially pooled toward the overall mean) gives more stable per-slice estimates than raw proportions; use it for the slice plot and show raw counts alongside.

**6.7 Too-good-to-be-true rule.** Any surprising jump (e.g., +15 pp after one change) triggers checks before celebration: contamination overlap, answer-extraction bug, prompt template mismatch, item duplication, wrong checkpoint loaded, scoring on the training split. Most surprising results are pipeline errors.

**6.8 Analysis code (Python).** Verify versions: Python ≥ 3.10, numpy ≥ 1.26, sympy ≥ 1.12. Uses only these.

```python
"""Phase-1 verifiable eval: generate items, grade, and compare two models with CIs."""
import random
import re
import numpy as np
from sympy import factorint, isprime, randprime

def make_items(n_per_bucket=200, digits=(4, 6, 8, 10, 12), seed=2026):
    """Half semiprimes, half random composites, per digit length."""
    rng = random.Random(seed)
    items = []
    for d in digits:
        lo, hi = 10 ** (d - 1), 10 ** d - 1
        for i in range(n_per_bucket):
            if i % 2 == 0:  # semiprime with factors of similar size
                half = d // 2
                p = randprime(10 ** (half - 1), 10 ** half)
                q = randprime(max(2, lo // p), max(3, hi // p))
                n = p * q
                if not (lo <= n <= hi):
                    continue
            else:
                n = rng.randrange(lo, hi)
                while isprime(n):
                    n = rng.randrange(lo, hi)  # skip primes
            items.append({"n": n, "digits": d,
                          "answer": max(factorint(n))})
    return items

FINAL_INT = re.compile(r"(?:\\boxed\{|final answer[^0-9]*)(\d+)", re.IGNORECASE)

def grade(output: str, answer: int) -> int:
    """1 if exactly one distinct final integer is extracted and it is correct."""
    found = {int(x) for x in FINAL_INT.findall(output)}
    return int(len(found) == 1 and answer in found)

def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half

def paired_bootstrap(a, b, n_boot=10_000, seed=0):
    """a, b: per-item scores (same items, same order; may be k-sample means)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    return b.mean() - a.mean(), np.percentile(diffs, [2.5, 97.5])

def judge_corrected_rate(p_obs, tpr, tnr):
    """Correct an LLM-judge pass rate for its measured error rates."""
    return float(np.clip((p_obs + tnr - 1) / (tpr + tnr - 1), 0, 1))

if __name__ == "__main__":
    assert max(factorint(8139881)) == 5003
    items = make_items()
    print(len(items), "items; example:", items[0])
    # scores_sft, scores_rlvr = [...], [...]  # fill from model runs
    # delta, ci = paired_bootstrap(scores_sft, scores_rlvr)
```

For the seed analysis, run `paired_bootstrap` per seed and also on the seed-averaged per-item scores; G4 requires the CI to exclude zero in each seed.

---

## 7. Live training-run monitoring (Track A and Track B)

Even at small scale, run it as you would a large run; this is part of what you are demonstrating.

**Dashboard panels:** training loss and held-out BPB vs tokens; gradient norm; learning rate; tokens/s and MFU; for RL: mean reward, reward SD within groups, fraction of groups with all-equal rewards (no learning signal), response length, KL to the reference model, verifier error rate; eval curves per gate with CI bands; "time since last eval" per eval.

**Alerts (proposed thresholds, tune after the first run):**
- Loss spike: loss > 1.5× its 200-step moving median → pause and inspect the batch.
- NaN/inf in loss or gradients → stop, roll back to last checkpoint.
- Throughput drop > 30% for 10 minutes → infrastructure check (often a Colab GPU downgrade or data-loader stall).
- RL: response length doubles within 100 steps while reward is flat → likely reward hacking or a verifier/extraction bug; read 20 samples.
- RL: KL above a set budget → reduce learning rate or increase KL weight.
- Eval staleness: no eval result for the latest checkpoint within 2 checkpoint intervals → the eval pipeline is down, so "no regression" claims are invalid.

**Eval-pipeline service objective:** ≥ 95% of checkpoints have the core suite scored within 2 hours of being saved. Track misses as a budget; if it is exhausted, stop adding new evals and fix the pipeline.

**Regression playbook (ranked hypotheses when a score drops):**
1. Pipeline: wrong checkpoint, changed prompt template, extraction regex, tokenizer/chat-template mismatch after quantisation.
2. Noise: is the drop inside the CI or the seed spread?
3. Data: a shard change, duplicate or corrupt data, contamination removal changing difficulty.
4. Training dynamics: LR schedule, loss spike, RL reward hacking, KL blow-up.
5. Genuine trade-off: post-training gained on the target and lost on a guardrail; report it honestly.

Write a short blameless postmortem for every incident that cost more than half a day: timeline, impact on which claims, root cause, detection gap, fix, and the alert or check that would have caught it sooner.

---

## 8. Plan and compute budget (assumed, 8–10 weeks)

| Week | Track A | Track B | Evaluation |
|---|---|---|---|
| 1 | Data pipeline (OLMo-style), tokenizer check, 20M smoke run | Choose open 1B base, licence check | Harness, generated set, baselines, diagnostic ladder (section 1) |
| 2–3 | 20M and 60M runs, scaling fit | SFT with tool-call data | Error analysis on 100 failures; judge labels |
| 4–5 | Predict then train 150M (and 400M if compute) | RLVR, 3 seeds | Contamination report; seed variance |
| 6 | Data ablation at 60M (2 seeds) | Quantise to 4-bit, MLX/llama.cpp | G1/G2 on the Mac |
| 7 | SFT for chat template | Optional distillation | G3–G6 final run on a freshly generated set |
| 8 | Interpretability study | Agent-harness smoke test | Evidence pack; dry-run the demo |
| 9–10 | Buffer for pre-emptions and reruns | | |

Estimated GPU time (assumption A3): Track A ~6 h (150M) + ~2 h (smaller sizes) + ~4 h (ablations) + ~43 h if 400M; Track B SFT ~5–10 h and RLVR 3 seeds ~20–40 h on a 1B model (RL rollouts dominate; measure on the first 50 steps and rescale). Total roughly 40–100 A100-hours: more than one month of base Colab Pro. Budget for Pro+ or short rented GPU time, or drop the 400M size.

---

## 9. Evidence pack for the hardware request

One page, plus appendices:
1. **Scaling chart:** loss vs compute for 3–4 sizes, with the held-out prediction marked and its error; extrapolated loss at the requested compute budget (with uncertainty band).
2. **Matched comparison:** our model vs a public reference of similar size and tokens, with CIs.
3. **Post-training effect:** accuracy by digit length for base / SFT / SFT+RLVR / with tool, 3 seeds, CIs.
4. **Live demo on the Mac Mini:** the 8139881 question solved by tool call, a no-tool long computation where the model hedges, measured tok/s.
5. **Trust appendix:** eval manifest, contamination report, seed variance, known limitations (including that frontier agent benchmarks are at floor at this scale).
6. **The ask:** the compute required for the next model size, derived from the same 6ND formula and measured MFU, and the capability milestones (with which benchmarks are expected to leave the floor) that the next phase will be measured against.

Avoid in the pitch: benchmark scores without CIs; MMLU or frontier-benchmark numbers near chance; a single cherry-picked prompt; calling a fine-tuned open model "from scratch".

---

## 10. Limitations of this advice

- Hardware throughput, Colab pricing and model-library versions change quickly; all are marked for verification.
- I did not verify the specific benchmark versions named in the request; check their current releases.
- Thresholds are proposals for a small team's first phase, to be recalibrated after week-1 baselines.
- Methods for evaluating long-horizon agents and RL environments at scale are still moving; consult the current documentation of each benchmark harness and recent technical reports from open-model projects (e.g. OLMo, Tülu) before phase 2.
