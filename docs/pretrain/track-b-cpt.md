# Track B: Vietnamese continued pretraining (CPT) of an open ~1B base

Source: review 01 (F11).

1. **Choose the base by measured Vietnamese BPB** on our held-out sets, not by reputation. Candidates in the ~0.5–1.7B range exist in several open families; **verify each licence** (some carry use restrictions or attribution clauses).
2. **Replay:** mix 20–30% of the base model's original-language data (English/code) to protect the G10 English guardrail. Ablate 10% vs 30% on a 0.2B-token pilot.
3. **Learning rate:** re-warm to 10–30% of the base model's peak LR, then decay. A full re-warm on a small CPT budget usually causes forgetting.
4. **Tokenizer:** if the base tokenizer's Vietnamese fertility is > 1.3× the best candidate (`scripts/tokenizer_fertility.py`), pick another base or extend the vocabulary: new embeddings initialised as the mean of their old sub-token embeddings, embeddings + LM head trained first for ~5% of tokens.
5. **Budget:** 0.5–2B tokens (lean/base/stretch in `vifm.budget.cost_model`). Run decontamination (`vifm.evals.contamination`) on CPT and SFT data against every eval set.
