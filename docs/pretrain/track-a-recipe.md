# Track A recipe (from scratch)

Source: review 01 §4. Code: [`src/vifm/pretrain/`](../../src/vifm/pretrain/).

| Component | Choice | Why |
|---|---|---|
| Architecture | Pre-norm decoder, RMSNorm, RoPE, SwiGLU (8/3·d), **QK-norm**, tied embeddings, depth-scaled residual init, z-loss 1e-4 | Standard, stable at small scale; QK-norm and z-loss guard against late loss spikes; tied embeddings matter when the embedding is a large share of parameters (S1–S3) |
| Schedule | WSD (warmup 2%, constant, linear decay over last 20%) | One run branches into 25/50/100% decays → 3 (N, D) points per size for ~15% extra compute |
| Optimiser | AdamW β=(0.9, 0.95), wd 0.1 on matrices only, clip 1.0; peak LR from the E2 sweep (start 1e-3–6e-3 at S1) | Verify against published OLMo-2 small-model configs |
| Data | Bilingual vi/en (50/50 main ladder; 30/70 ablation), flat uint16 memmap, batch depends only on (seed, step) | Exact resume after Colab disconnects ([`data.py`](../../src/vifm/pretrain/data.py)) |
| Checkpoints | Atomic (`.tmp` + `os.replace`), every ≤ 20 min, include RNG states and git commit | Never a half-written checkpoint; reproducible resume |
| Tokenizer | Byte-level BPE trained on the NFC mix, **digits split individually**, vocab picked by E1 | Serves the arithmetic story; vocab size distorts small rungs |
| Precision | bf16 autocast, logits and loss in fp32 | NaN path check in the runbook |

Smoke test on CPU: `pytest tests/test_pretrain_smoke.py` (trains, stops at step 60, resumes to 80, loss falls).

Profile once at S4 (`torch.profiler`, Chrome trace): data loading and `optimizer.step` < 5% of step time, no graph breaks (`TORCH_LOGS=graph_breaks`). On Colab the usual MFU killers are the Drive mount, too-small micro-batches and missing autocast.
