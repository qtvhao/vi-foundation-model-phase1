# Errata

| Tài liệu | Mục | Ghi | Đúng | Phát hiện bởi |
|---|---|---|---|---|
| compute-budget (en, vi) | 9.2 | Capital charge US$7,901/month | US$7,900.15/month (300,000 × 0.01 ÷ (1 − 1.01⁻⁴⁸)); kết luận ~71% không đổi | `tests/test_cost_model.py` |
| compute-budget (en, vi), cost_model v1 | 1 (A10), 3.1 | Training FLOPs = 6·N·D, N undefined | 6·N_total + 6·L·T·d (causal attention); +13–20% at Track A sizes. N = total parameters with tied embeddings, non-embedding reported alongside | Review 01 (F4) |
| plan (en, vi) | 3, G3 | 2-point fit (20M, 60M) predicting 150M within ±3% | 4 fitted sizes + pre-registered S5 with a calibrated 80% interval that must beat a naive predictor | Review 01 (F2) |
