# vi-foundation-model-phase1

Phase 1 của dự án tự xây **foundation model tiếng Việt + Omni (ảnh, giọng nói tiếng Việt)** từ đầu, chạy offline trên **Mac Mini M2 8GB**.

Mục tiêu của phase 1 không phải điểm benchmark cao. Mục tiêu là **bằng chứng định lượng** rằng đội làm chủ được toàn bộ quy trình (pre-training → post-training có kiểm chứng → đánh giá → chạy local) và **dự đoán được** kết quả khi tăng compute. Đó là cơ sở để xin hardware cho các giai đoạn sau theo từng đợt.

> English summary: phase-1 proof-of-capability for a from-scratch Vietnamese + multimodal foundation model. This repo holds the plan, the pass/fail gates, a verifiable eval set, an allow-listed tool-use loop for the Mac Mini demo, and a driver-based compute budget (Colab → staged GPU tranches).

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| Kế hoạch, 11 tiêu chí đạt/không đạt, ngân sách | ✅ có trong `docs/` |
| Bộ eval kiểm chứng tự động (số học, lý thuyết số) | ✅ `src/vifm/evals/factor_eval.py`, có test |
| Vòng lặp gọi tool an toàn cho demo trên Mac | ✅ `src/vifm/agent/`, có test, backend MLX và transformers |
| Mô hình chi phí compute | ✅ `src/vifm/budget/cost_model.py`, test khớp số trong tài liệu |
| Đo tokenizer tiếng Việt (âm tiết, bytes/token) | ✅ `scripts/tokenizer_fertility.py` |
| Code pre-training Track A (model, data stream, train loop, checkpoint nguyên tử, resume chính xác) | ✅ `src/vifm/pretrain/`, smoke test trên CPU |
| Fit scaling + quy tắc G3 đăng ký trước | ✅ `src/vifm/scaling/fit.py`, [`docs/pretrain/scaling-prediction.md`](docs/pretrain/scaling-prediction.md) |
| Chuẩn hóa tiếng Việt, dedup MinHash-LSH, kiểm tra nhiễm dữ liệu | ✅ `src/vifm/data/`, `src/vifm/evals/contamination.py` |
| Pipeline dữ liệu tiếng Việt đầy đủ (lọc ngôn ngữ, heuristic, PII) | ⏳ [`docs/data/vi-data-card.md`](docs/data/vi-data-card.md) |
| Chạy S1–S5 trên GPU, Track B | ⏳ cần compute (xem bên dưới) |

Mọi con số về giá, MFU, tốc độ trong tài liệu là **giả định** cho đến khi được đo trong tháng 1.

## Quyết định đã chốt

- Máy demo: **Mac Mini M2, 8GB RAM**.
- **Tiếng Việt là bắt buộc** ở phase 1 (thay giả định A5 trong tài liệu kế hoạch).
- **Giữ Omni**, dưới dạng adapter trên model ~1B: bộ mã hóa ảnh và giọng nói cố định + projector, đầu ra văn bản, giới hạn ~20% compute, cắt đầu tiên nếu trễ (xem tài liệu ngân sách mục 5).

## Hai hướng làm song song

- **Track A, "tự xây được":** train từ đầu, song ngữ Việt–Anh, thang S1–S5 (23M → 164M tham số, thêm S6 356M nếu đủ compute), có quét LR và đo nhiễu seed. **Đăng ký trước dự đoán loss của S5 bằng git tag trước khi train** ([`docs/pretrain/scaling-prediction.md`](docs/pretrain/scaling-prediction.md)).
- **Track B, "làm ra thứ hữu ích":** post-train một model mở ~1B: tiếp tục pre-train tiếng Việt, SFT gọi tool, RLVR 3 seed, adapter Omni. Đây là model trả lời các câu kiểu "ước nguyên tố lớn nhất của 8139881" (= 5003) trên Mac bằng cách gọi tool. Số 8139881 đã công khai nên chỉ dùng để minh họa; G5 đo trên các số sinh mới, và khi demo, khán giả tự chọn số.

## Tiêu chí đạt/không đạt (tóm tắt)

| Cổng | Yêu cầu |
|---|---|
| G1 | Chạy local trên Mac 8GB, 4-bit, ≥30 tok/s (1B), không crash qua 500 prompt |
| G2 | Lượng tử hóa 4-bit giảm ≤ 2 điểm % so với bf16 |
| G3 | Dự đoán S5 đăng ký trước: nằm trong khoảng 80% đã đăng ký, sai lệch ≤ max(1,5%, 3× nhiễu seed), tốt hơn dự đoán ngây thơ; > 3% là trượt |
| G4 | RLVR cải thiện so với SFT, khoảng tin cậy 95% không chứa 0, ở cả 3 seed |
| G5 | Gọi tool hợp lệ ≥ 98%; đúng ≥ 95% trên số sinh mới; 19/20 lần lấy mẫu ở temperature 0.7 |
| G6 | Không tự tin đưa đáp án sai khi không có tool |
| G7 | Mọi con số tái lập được, đã kiểm tra nhiễm dữ liệu |
| G8 | Một kết quả interpretability có kiểm chứng nhân quả |
| G9 | Omni chạy trên Mac: bộ nhớ đỉnh ≤ 6GB, nhận dạng giọng nói tiếng Việt tốt hơn baseline |
| G10 | Tiếng Việt cải thiện, tiếng Anh giảm ≤ 2 điểm % |
| G11 | Kỷ luật chi phí: báo cáo chi phí mỗi giờ GPU thực dùng hằng tháng, trong trần 250 USD |

Tối thiểu để xin hardware: **G1, G2, G3, G4, G7**. Chi tiết: [`docs/plan/phase1-proof-of-capability.en.md`](docs/plan/phase1-proof-of-capability.en.md) và mục 5.4 của [`docs/budget/compute-budget.en.md`](docs/budget/compute-budget.en.md).

## Ngân sách và lộ trình compute

- **Phase 1:** khoảng **101 giờ A100 thực dùng** (sau review 01: Track A thiết kế lại), **186 USD với Colab Pro / 164 USD với Pro+**, cộng thuê VM cho job dài, **trần 250 USD**. Lộ trình: Colab Pro 9,99 USD trong tháng hiệu chỉnh, sau đó Colab Pro+ khoảng 3 tháng, và thuê VM theo giờ cho job dài hơn 20 giờ.
- **Sau phase 1, mỗi đợt chỉ mở khi đợt trước đạt:**

| Đợt | Điều kiện mở | Mục tiêu | Compute ước tính |
|---|---|---|---|
| T1 | G1–G4, G7 đạt; sai lệch scaling ≤ 3% | Model 1B từ đầu | ~1–2 nghìn USD |
| T2 | Model 1B nằm trong vùng loss đã dự đoán | Model 3B | ~7–11 nghìn USD |
| T3 | Model 3B có điểm thật trên benchmark agent | 7B, đa phương thức | ~35–60 nghìn USD+ |

Model 1B chỉ tốn khoảng 240 USD mỗi lần train, nhưng **không chạy được trên Colab** vì cần khoảng 267 giờ GPU liên tục. Rào cản là năng lực tính toán, không phải tiền.

## Bắt đầu nhanh

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest -q                                              # 42 test (cần torch cho smoke test pre-training)
python -m vifm.budget.cost_model                       # in bảng ngân sách
python -m vifm.evals.factor_eval --lang vi --out eval.jsonl   # 1.000 câu hỏi có đáp án
```

Chạy demo gọi tool trên Mac (cần model đã SFT gọi tool):

```python
from vifm.agent.tool_loop import mlx_backend, run
gen, render = mlx_backend("<đường-dẫn-model-mlx>", temperature=0.7, seed=0)
trace = run(gen, "Ước nguyên tố lớn nhất của <số do khán giả chọn> là gì?", render=render)
print(trace.final, trace.tool_calls)
```

## Cấu trúc

```
docs/plan/      kế hoạch phase 1 và 8 cổng đánh giá (en, vi)
docs/budget/    mô hình chi phí compute, Colab, thuê hay mua, các đợt T1–T3 (en, vi), ERRATA
docs/pretrain/  công thức Track A, quy trình dự đoán scaling G3, runbook ổn định, CPT Track B
docs/data/      data card tiếng Việt
docs/policy/    liên hệ với Quyết định 1308/QĐ-TTg (Chiến lược dữ liệu quốc gia)
docs/outreach/  bài kêu gọi hợp tác
docs/reviews/   kết quả review độc lập của repo
src/vifm/       code: pretrain, scaling, data, evals, agent (tool loop), budget
scripts/        công cụ đo (tokenizer tiếng Việt)
tests/          pytest
```

## Liên hệ chính sách

Dự án hướng tới mục tiêu làm chủ mô hình AI và dữ liệu tiếng Việt, **phù hợp với định hướng** của Chiến lược dữ liệu quốc gia (Quyết định 1308/QĐ-TTg ngày 18/7/2026). Dự án không phải chương trình của Nhà nước và không được Nhà nước bảo trợ. Xem [`docs/policy/qd-1308-alignment.md`](docs/policy/qd-1308-alignment.md).

## Đóng góp và hỗ trợ

Cần: compute (credit cloud, giờ GPU), một đơn vị có pháp nhân đồng hành, cố vấn theo mảng (pre-training, RL, đánh giá, interpretability, dữ liệu tiếng Việt). Mở issue hoặc xem [`docs/outreach/`](docs/outreach/).

## Ghi công

Tài liệu kế hoạch và ngân sách được soạn với sự hỗ trợ của các chuyên gia tư vấn **HHLab** (Model Evaluations; Compute Finance and Strategy). Các review độc lập trong `docs/reviews/` cũng do HHLab thực hiện.

## Giấy phép

Code: Apache-2.0. Tài liệu trong `docs/`: CC BY 4.0.
