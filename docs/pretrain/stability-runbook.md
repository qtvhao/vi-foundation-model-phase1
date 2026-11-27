# Training-stability runbook (Track A and Track B CPT)

Source: review 01 §6. Diagnosis order so a spike costs an hour, not a day.

| Symptom | Ranked hypotheses | Check | Action |
|---|---|---|---|
| Loss > 1.5× its 200-step median, then recovers | 1. Bad batch (garbage/binary text, long repeated string) 2. LR slightly high | Replay the logged window ids (`TokenStream.window_ids(step)`) on the last checkpoint; decode and read | Exclude those windows (list kept in git); continue |
| Spike that does not recover, gnorm rising 100+ steps | 1. LR too high for this width 2. attention-logit growth 3. output-logit drift | Max attention logit per layer, logsumexp of output logits, per-layer gnorm | Roll back 1–2 checkpoints, LR × 0.7, confirm QK-norm and z-loss on; recurs → +20% warmup |
| NaN / inf | 1. fp32 path missing 2. division in a custom norm 3. corrupt checkpoint | Same step in fp32; `torch.autograd.detect_anomaly` on one step | Fix dtype path; previous checkpoint is intact (atomic saves) |
| Loss plateaus above the fit line | 1. Data not shuffled 2. warmup too long / LR too low 3. tokenizer–config mismatch | Per-domain loss; compare with E2 | Fix and rerun; **never "fix" by changing the fit** |
| Throughput drops > 30% | 1. Different Colab GPU 2. Drive I/O 3. recompiles | `nvidia-smi`; data time per step; `TORCH_LOGS=recompiles` | Copy shards to local disk; fix dynamic shapes |

Blameless postmortem for every incident > ½ day; record which hypothesis was right.
