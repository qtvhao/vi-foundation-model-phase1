# Vietnamese data card (v0, template)

Source: review 01 §5. Status: **template, no data processed yet.** Fill one row per source after the pipeline runs.

## Pipeline (starting thresholds, tune on a 1,000-document audit)

| Stage | Rule | Code |
|---|---|---|
| 1. Normalise | NFC on all text; strip control chars; repair mojibake | `vifm.data.normalize.nfc` |
| 2. Language ID | keep `vi` with p ≥ 0.65 (and `en` for the English share); read 200 docs near the cut | to add |
| 3. Heuristics | 50 ≤ syllables ≤ 100k; diacritic-syllable ratio 0.25–0.75; duplicate-line fraction ≤ 0.3; symbol/word ≤ 0.1 | to add |
| 4. Exact dedup | hash of `match_key(doc)`; drop lines repeated > N times per domain | `vifm.data.normalize.match_key` |
| 5. Near-dup | MinHash-LSH 16×8 on syllable 5-grams, verify ≥ 0.7, keep one per cluster | `vifm.data.dedup` |
| 6. PII | mask phone numbers (+84 / 0 + 9–10 digits), emails, 12-digit ID numbers | to add |
| 7. Decontaminate | 13-gram overlap vs every eval set and this repo's own docs | `vifm.evals.contamination` |
| 8. Tokenize + shard | uint16 memmap per mix, manifest with source, docs, tokens, hash | `vifm.pretrain.data.write_tokens` |

Held-out set per domain (news, Wikipedia, forum, legal/administrative; ≥ 5 MB each), split off **before** dedup, with a cross-split near-dup check.

## Volume (assumption, measure)

S5 needs 3.28B tokens; at 50% Vietnamese that is ~1.65B Vietnamese tokens ≈ 4–6 GB of UTF-8 text after filtering. Expect 40–70% pipeline losses → plan for **10–15 GB raw Vietnamese text**. Candidate public multilingual corpora with Vietnamese subsets exist; **check each dataset card and licence** before use.

## Sources

| Source | Version / date | URL | Licence | Tokens raw → after each stage | Domain share | Known issues |
|---|---|---|---|---|---|---|
| _(to fill)_ | | | | | | |
