# Review pre-training cho repo `qtvhao/vi-foundation-model-phase1`

**Vai trò người review:** research engineer về pre-training mô hình ngôn ngữ (kiến trúc mô hình, optimizer, xử lý dữ liệu, hệ thống huấn luyện).
**Đối tượng review:** `https://github.com/qtvhao/vi-foundation-model-phase1`, commit `8b996aa` ("Link repo in outreach post"). Repo có hai commit.
**Mục đích:** danh sách thay đổi mà người duy trì repo có thể đưa thẳng vào tài liệu và code trên GitHub.
**Mục tiêu phase 1 (theo tin nhắn gốc):** *"Trong phase này cần chứng minh model có tiềm năng, làm chủ công nghệ, để có thể kêu gọi hardware cho các giai đoạn sau."*

---

## 0. Kết luận trong một trang

**Những gì đã tốt.** Kế hoạch này tốt hơn phần lớn các bản đề xuất phase 1 tôi từng đọc. Các cổng đánh giá là đạt/không đạt, có khoảng tin cậy và nhiều seed. Bộ eval được sinh tự động và chấm chính xác, thay cho một câu hỏi đơn lẻ. Ngân sách compute được dựng từ các yếu tố đầu vào (driver), có goodput và bảng phân tích chênh lệch. Compute được xin theo từng đợt (T1–T3). Các tuyên bố trung thực: "train từ đầu theo công thức OLMo" được tách khỏi "fine-tune model mở", và các benchmark frontier được ghi rõ là "ở mức sàn". Code gọn và sạch. Tôi đã cài và chạy thử: **22/22 test đạt** (Python 3, sympy 1.14, numpy 2.5). Mô hình chi phí tái tạo đúng các bảng ngân sách.

**Vấn đề cốt lõi.** Lý lẽ xin hardware dựa trên **G3, "chúng tôi train được từ đầu và dự đoán được scaling"**. Thế nhưng repo **không có code pre-training nào**: không train tokenizer, không có pipeline dữ liệu tiếng Việt, không khử trùng lặp, không có model, không có vòng lặp huấn luyện, không có code fit scaling law, không có kiểm tra nhiễm dữ liệu. Hiện tại repo chứng minh được năng lực *đánh giá và lập ngân sách*. Nó chưa chứng minh được năng lực *pre-training*, mà đó lại là nửa đầu tiên người cấp hardware sẽ soi vào. Giao thức của G3 cũng yếu hơn hẳn phần còn lại của kế hoạch về mặt thống kê. Theo cách viết hiện tại, phép "fit" chỉ dùng hai điểm (20M, 60M) để dự đoán một model có compute lớn gấp 6 lần. Ngưỡng ±3% không gắn với mức nhiễu nào và không có predictor ngây thơ để so. Không có tinh chỉnh learning rate theo từng nấc. Và dự đoán không được đăng ký trước.

**10 hành động ưu tiên** (chi tiết ở §2–§8):

| # | Hành động | Ở đâu | Công sức | Mở khóa |
|---|---|---|---|---|
| 1 | Thêm code pre-training cho Track A: model GPT, data loader memmap có thể resume, vòng lặp huấn luyện với lịch WSD và checkpoint nguyên tử | `src/vifm/pretrain/` (§4.1–4.3) | 3–4 ngày | G3, tuyên bố "làm chủ" |
| 2 | Viết lại G3 thành giao thức dự đoán scaling có đăng ký trước: 4 kích thước để fit + 1 kích thước để dự đoán, quét LR, 2 seed, backtest, dự đoán được commit lên git trước khi chạy | `docs/pretrain/scaling-prediction.md`, `src/vifm/scaling/fit.py` (§3, §4.6) | 1 ngày + compute | G3, đợt T1 |
| 3 | Xây pipeline dữ liệu tiếng Việt: chuẩn hóa NFC, nhận dạng ngôn ngữ, lọc chất lượng, khử trùng lặp MinHash-LSH, data card kèm giấy phép | `src/vifm/data/`, `docs/data/vi-data-card.md` (§5) | 3–5 ngày | G7, G10, Track A |
| 4 | Thêm kiểm tra nhiễm dữ liệu mà G7 đã hứa (trùng 13-gram trên văn bản đã chuẩn hóa) | `src/vifm/evals/contamination.py` (§4.5) | 0,5 ngày | G7 |
| 5 | Sửa lỗi bộ chấm khiến đáp án tiếng Việt đúng bị chấm sai (`5.003`, `không`, thứ tự thừa số, `2^{3}`) | `src/vifm/evals/factor_eval.py` (§2, F6) | 2 giờ | G4–G6 |
| 6 | Thay `6·N·D` bằng công thức FLOP có tính attention, định nghĩa rõ N; tính lại MFU và sổ Track A | `cost_model.py`, ngân sách §3.1 (§3.2) | 2 giờ | G11, đề xuất T1 |
| 7 | Tự train tokenizer Việt+Anh cho Track A, tách từng chữ số; báo cáo fertility và số byte mỗi token | `scripts/`, `docs/data/` (§5.4) | 1 ngày | Track A, G3 |
| 8 | Sửa vòng lặp tool: dựng prompt qua chat template, thêm sampler để G5 chạy được ở temperature 0,7 | `src/vifm/agent/tool_loop.py` (F7) | 0,5 ngày | G5 |
| 9 | Ngừng dùng 8139881 làm bằng chứng: con số đã công khai nên mặc nhiên bị nhiễm; để khán giả tự chọn số mới khi demo | G5 trong kế hoạch, README (F8) | 1 giờ | G5, độ tin cậy |
| 10 | Đồng bộ tài liệu: kế hoạch vẫn ghi "tiếng Việt không bắt buộc" (A5), "Omni không thuộc phase 1" và "tám cổng" | kế hoạch en/vi (F10) | 1 giờ | Niềm tin của người đọc |

**Ảnh hưởng ngân sách.** Giao thức Track A tôi đề xuất tốn **khoảng 24,6 giờ A100 hữu ích thay vì 12,9**. Áp dụng đúng goodput và hệ số dự phòng của repo, chi phí tăng thêm **khoảng 19–22 USD**. Kịch bản cơ sở thành khoảng 164 USD (Pro+) đến 186 USD (Pro) tiền compute, vẫn dưới trần 250 USD khá xa (§3.4).

---

## 1. Phạm vi, phương pháp và giả định

**Tôi đã làm:** clone repo, đọc toàn bộ file (README, kế hoạch bản en, ngân sách bản en, errata, ghi chú chính sách, bản nháp bài đăng, toàn bộ code và test), và chạy `pytest -q`. Tôi đo trường hợp xấu nhất của sandbox tool: `factorint` trên các semiprime ngẫu nhiên 30 chữ số, gồm hai số nguyên tố 15 chữ số, mất 0,3–1,7 giây, nên `MAX_DIGITS = 30` an toàn cho demo trực tiếp. Mọi đoạn code trong bản review này tôi đều đã viết và chạy: smoke test model và vòng lặp huấn luyện trên CPU, kể cả dừng giữa chừng rồi resume; kiểm tra đơn vị cho bản sửa bộ chấm, code khử trùng lặp và code kiểm tra nhiễm; và thử phép fit scaling trên dữ liệu tổng hợp.

**Tôi chưa làm:** chưa đọc từng dòng bản tiếng Việt của kế hoạch và ngân sách (giả định nội dung giống bản tiếng Anh). Chưa train trên dữ liệu thật, và chưa kiểm chứng các thông tin bên ngoài trong ghi chú chính sách.

**Giả định** (nhãn **[GĐ]** = giả định, cần thay bằng số đo):

| ID | Giả định | Dùng cho | Cách xác nhận |
|---|---|---|---|
| A1 | Từ vựng tokenizer Track A 32.768, ngữ cảnh 2.048 token | Tính toán thang ở §3 | Nghiên cứu tokenizer (§5.4) |
| A2 | A100 bf16 đỉnh dense 312 TFLOP/s, MFU 40% (giả định của chính repo) | Số giờ mỗi nấc | 500 bước đầu của S2 |
| A3 | Số token mỗi tham số = 20, tính trên *tổng* tham số, embedding dùng chung (tied) | Ngân sách token của thang | Cố định bằng giao thức; ghi rõ trong tài liệu |
| A4 | Độ lệch chuẩn giữa các seed của loss held-out cuối cùng ở cỡ 25–50M tham số khoảng 0,5% | Chọn ngưỡng G3 | Đo bằng các run 2 seed trong E7 |
| A5 | Các kho dữ liệu đa ngôn ngữ công khai có đủ văn bản web tiếng Việt có giấy phép (ví dụ FineWeb-2 `vie_Latn`, CulturaX, HPLT, MADLAD-400) để có ≥ 2 tỷ token tiếng Việt sau khử trùng lặp | Kế hoạch dữ liệu | Kiểm tra dataset card và giấy phép từng bộ; đếm token sau pipeline |
| A6 | PyTorch ≥ 2.4 (cho `nn.RMSNorm`, AdamW fused, kernel flash của SDPA, `torch.compile`). Tôi thử trên bản mới hơn | Code ở §4 | Chạy `python -c "import torch; print(torch.__version__)"` trên Colab; ghim phiên bản trong `pyproject.toml` |

---

## 2. Các phát hiện, theo mức độ

Mức độ: **Nghiêm trọng** = chặn tuyên bố xin hardware; **Cao** = sẽ tạo ra số sai trong bộ bằng chứng; **Trung bình** = làm yếu độ tin cậy hoặc lãng phí compute; **Thấp** = vệ sinh.

### F1 (Nghiêm trọng): repo không có code pre-training, nên "làm chủ công nghệ" chưa có căn cứ

- **Bằng chứng:** `src/vifm/` chỉ có `evals/`, `agent/` và `budget/`. README đánh dấu "Huấn luyện Track A / Track B" là "chưa bắt đầu: cần compute". Trong repo không có gì tokenize, lọc, khử trùng lặp, train hay fit.
- **Vì sao quan trọng:** ở quy mô nhỏ, compute không phải thứ chặn Track A. Các nấc 20M–60M tốn dưới 1 giờ A100 mỗi nấc, và các nấc nhỏ nhất có thể debug trên T4 miễn phí. Người cấp vốn mở repo sẽ thấy một dự án về đánh giá và ngân sách. Bằng chứng làm chủ rẻ nhất và mạnh nhất là một stack huấn luyện chạy được, đã chạy xong các nấc nhỏ.
- **Cách sửa:** thêm `src/vifm/pretrain/{model,data,train}.py` (§4.1–4.3), mỗi kích thước một file `configs/ladder/*.yaml`, và `tests/test_pretrain_smoke.py`: train model 2 lớp 60 bước trên CPU, dừng, resume, kiểm tra bộ đếm bước và loss. Tôi đã chạy đúng bài này: loss giảm từ khoảng 6,2 xuống 0,011 trên một chuỗi tuần hoàn đơn giản, và resume tiếp tục từ bước 60. Sau đó chạy S1 và S2 trên Colab Pro trong tháng 1 và commit log. **Việc này biến dấu "⏳" trong README thành bằng chứng.**

### F2 (Nghiêm trọng): giao thức dự đoán scaling của G3 không đỡ nổi tuyên bố mà nó phải đỡ

- **Bằng chứng:** kế hoạch §3 và G3 ghi "fit loss theo compute trên các kích thước nhỏ, dự đoán loss cuối của kích thước tiếp theo". Với thang 20M → 60M → 150M, phép fit có **hai điểm** cho một luật có ít nhất ba tham số tự do (`L(C) = E + A·C^(−α)`). Bước nhảy từ nấc 60M (6·60M·1,2B = 4,3×10¹⁷ FLOP) lên nấc 150M (2,7×10¹⁸) là **6,25 lần** về compute. "±3%" không gắn với mức nhiễu nào. Không có tinh chỉnh LR theo kích thước. Không có hiện vật nào chứng minh dự đoán có trước khi chạy.
- **Vì sao quan trọng:** với hai điểm, đường cong nào cũng fit được, và trúng trong 3% có thể chỉ là may. Cửa sổ 3% tương đương ±0,1 nat ở mức loss khoảng 3,3 nat, một đích khá rộng. Người review hoài nghi sẽ hỏi: "Một phép ngoại suy ngây thơ sẽ dự đoán ra bao nhiêu? Khoảng dự đoán có được hiệu chỉnh không? Các model nhỏ có được tinh chỉnh không?" Model nhỏ không được tinh chỉnh sẽ làm cong đường cong, vì LR tối ưu thay đổi theo độ rộng.
- **Cách sửa:** xem giao thức đầy đủ ở §3. Tóm tắt: 4 kích thước để fit (S1–S4) với các nhánh hạ LR của WSD, nên mỗi kích thước cho 3 mức token (12 điểm cho một luật `L(N, D)` 5 tham số). Thêm quét LR ở S1–S3, 2 seed ở S2–S3 để đo mức nhiễu, một bước **backtest** (fit S1–S3, dự đoán S4) để hiệu chỉnh khoảng, và một **dự đoán đăng ký trước** cho S5, commit và gắn tag trên git trước khi chạy S5. Khi đó G3 đạt nếu loss held-out của S5 nằm trong khoảng 80% đã đăng ký trước **và** tốt hơn predictor ngây thơ "luật lũy thừa qua hai điểm lớn nhất".

### F3 (Nghiêm trọng): tiếng Việt giờ là bắt buộc, nhưng chưa có pipeline dữ liệu tiếng Việt và công thức vẫn trỏ tới dữ liệu thiên về tiếng Anh

- **Bằng chứng:** README "Quyết định đã chốt: tiếng Việt là bắt buộc". Kế hoạch §2.2/§3 vẫn ghi "dữ liệu kiểu OLMo" (Dolma và các bộ trộn OLMo gần như toàn tiếng Anh). `data/vi_sample.txt` chỉ có 7 câu (977 byte).
- **Vì sao quan trọng:** chất lượng văn bản web tiếng Việt bị quyết định bởi những thứ kế hoạch chưa nhắc tới:
  1. **Dạng Unicode.** Cùng một từ có thể ở dạng dựng sẵn (NFC) hoặc dạng dấu tổ hợp (NFD). Hai dạng cho ra token khác nhau và hash khác nhau, làm hỏng tokenizer, khử trùng lặp và kiểm tra nhiễm.
  2. **Vị trí dấu thanh.** "hoà" và "hòa", "thuỷ" và "thủy" đều là chuỗi NFC hợp lệ nhưng khác code point.
  3. **Nội dung lặp.** Báo điện tử Việt Nam đăng lại tin của nhau rất nhiều, nên tỷ lệ gần trùng lặp cao.
  4. **Trang dịch máy và trang spam SEO** khá phổ biến.
- **Cách sửa:** §5 đưa ra pipeline với ngưỡng cụ thể, cùng code chuẩn hóa, khử trùng lặp MinHash-LSH và data card. Track A nên là **song ngữ** (ví dụ 50% Việt / 50% Anh cho thang chính). Thí nghiệm tỷ lệ tiếng Việt (E5) khi đó so sánh 30% với 70%.

### F4 (Cao): `6·N·D` đánh giá thấp compute 13–20% ở các kích thước này, làm lệch MFU và số giờ

- **Bằng chứng:** `cost_model.py:21` `train_flops = 6·N·D`; `measure_mfu` cũng dùng công thức này. N không được định nghĩa (tổng hay không tính embedding).
- **Tính toán:** FLOP mỗi token huấn luyện ≈ `6·N_total` (khi embedding dùng chung, phần này bao gồm phép nhân ra logit) **+ `6·L·T·d`** cho điểm attention và tổng có trọng số, với kernel causal bỏ qua nửa bị che. Quy ước tính đủ ma trận là `12·L·T·d`. Với T = 2.048, phần attention cộng thêm **+20% ở S1–S2, +16% ở S5, +13% ở 356M** (bảng ở §3.2). Với nấc "20M", ma trận embedding (V·d = 12,6M khi V = 32k, d = 384) lớn hơn toàn bộ các block transformer cộng lại (10,6M). "20M" là tổng hay không tính embedding sẽ thay đổi ngân sách token và phép fit.
- **Cách sửa:** thêm `train_flops_per_token(cfg)` (§4.1) và dùng nó trong `a100_hours` và `measure_mfu`. Mọi bảng ghi N theo cả hai cách: tổng và không tính embedding. Fit scaling law theo một định nghĩa đã ghi rõ (tôi đề xuất tổng tham số với embedding dùng chung, và hiển thị cả hai). Đưa số giờ đã sửa vào ngân sách §3.1 (§3.4).

### F5 (Cao): G7 hứa có báo cáo nhiễm dữ liệu, nhưng chưa có code kiểm tra nhiễm

- **Bằng chứng:** G7 yêu cầu "kiểm tra trùng n-gram giữa dữ liệu huấn luyện và mọi bộ eval". Chưa có gì thực hiện việc này.
- **Cách sửa:** `src/vifm/evals/contamination.py` (§4.5) dựng chỉ mục 13-gram cho mọi câu eval trên văn bản đã chuẩn hóa, đọc mỗi shard huấn luyện đúng một lần, và ghi `reports/contamination.json` với số câu trúng và ID câu theo từng bộ eval. Phải dùng cùng khóa chuẩn hóa như khi khử trùng lặp (NFC, chữ thường, một quy ước đặt dấu thanh). Nếu không, một câu eval viết "hoà" sẽ không khớp với văn bản huấn luyện viết "hòa".

### F6 (Cao): bộ chấm sẽ chấm sai các đáp án tiếng Việt đúng

Tôi tái hiện từng trường hợp với `factor_eval.grade` ở commit `8b996aa`:

| Đầu ra của model | Đáp án | Điểm hiện tại | Nguyên nhân (`factor_eval.py`) |
|---|---|---|---|
| `\boxed{5003*1627}` | `1627*5003` | 0 | So sánh phân tích thừa số như chuỗi, nên thứ tự có ảnh hưởng |
| `\boxed{2^{3}*3}` | `2^3*3` | 0 | `_BOXED = \\boxed\{([^{}]*)\}` (dòng 130) không nhận ngoặc lồng |
| `\boxed{5.003}` | `5003` | 0 | Tiếng Việt viết hàng nghìn bằng dấu `.`; `_normalise` (dòng 134) chỉ bỏ dấu chấm cuối |
| `\boxed{không}` | `no` | 0 | Prompt tiếng Việt (dòng 35) yêu cầu "Trả lời yes hoặc no", nhưng câu trả lời tiếng Việt không được ánh xạ |
| `Đáp án: 5003` | `5003` | 0 | `_FINAL` chỉ khớp cụm tiếng Anh "final answer" |

Những lỗi này sẽ hiện ra như "lỗi suy luận" trong G4–G6, và Track tiếng Việt bị nặng nhất. Chính quy tắc §6.7 của kế hoạch ("phần lớn kết quả bất ngờ là lỗi pipeline") áp dụng ở đây. **Cách sửa:** thay `_BOXED`, `_FINAL` và `_normalise` bằng phiên bản ở §4.7 (đã thử với cả năm trường hợp, và vẫn từ chối các đáp án mâu thuẫn). Thêm năm trường hợp vào `tests/test_factor_eval.py`. Đồng thời đổi prompt `is_prime` tiếng Việt thành "Trả lời có hoặc không" và chấp nhận cả hai ngôn ngữ.

### F7 (Cao): vòng lặp tool không đo được G5 theo đúng định nghĩa của G5

- **Bằng chứng:** G5 yêu cầu "câu 8139881 đúng ở ≥ 19/20 lần lấy mẫu với temperature 0,7". `hf_backend` dùng `do_sample=False` (dòng 88), còn `mlx_backend` không truyền sampler (dòng 73), nên cả hai giải mã tham lam (greedy) và 20 lần chạy cho 20 đáp án giống hệt. `run()` dựng transcript thô dạng `User: … Assistant:` (dòng 43) và không bao giờ áp chat template của model. Một model chat đã SFT sẽ gặp định dạng prompt mà nó không được train, và tỷ lệ gọi tool hợp lệ sẽ giảm vì lý do không liên quan tới năng lực.
- **Cách sửa:**
  1. Thêm hook `render(messages) -> str`, mặc định là `tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)`. Sinh dữ liệu SFT gọi tool bằng **chính renderer đó**, để định dạng chỉ có một nguồn duy nhất.
  2. Thêm tham số `temperature` và `seed` cho cả hai backend. Với MLX, các bản `mlx-lm` gần đây nhận `sampler=` tạo từ `mlx_lm.sample_utils.make_sampler(temp=...)`; kiểm tra lại với phiên bản bạn ghim, vì API này đã thay đổi giữa các bản phát hành.
  3. Dừng sinh ở `</tool_call>` bằng stop sequence thay vì cắt chuỗi sau khi sinh xong, để model không tự viết ra `<tool_result>` giả.
  4. Ghi seed của từng lần chạy vào `Trace`.

### F8 (Trung bình): câu hỏi mỏ neo giờ đã bị nhiễm vì được công bố

`8139881 = 1627 × 5003` xuất hiện trong README, kế hoạch, `data/vi_sample.txt`, test và bài đăng kêu gọi. Bất kỳ base model mở nào train trên bản crawl sau này, hay bất kỳ kho dữ liệu nào có GitHub, đều có thể đã thấy nó. **Cách sửa:** giữ nó làm ví dụ "kể chuyện", nhưng đo G5 trên các số mới sinh, và khi demo trực tiếp thì để khán giả tự gõ số. Thêm `data/vi_sample.txt` và tài liệu của chính repo vào danh sách chặn khi kiểm tra nhiễm (§4.5).

### F9 (Trung bình): nghiên cứu tokenizer đo sai đơn vị và dùng quá ít văn bản

`tokenizer_fertility.py:20` đếm các đơn vị `text.split()`. Với tiếng Việt, đó là **âm tiết**, không phải từ ("mô hình" là một từ viết thành hai âm tiết), nên nhãn "token trên 1.000 từ" gây hiểu lầm. Mẫu 977 byte cho ước lượng nhiễu. **Cách sửa:** báo cáo token trên 1.000 âm tiết **và** số byte UTF-8 mỗi token, trên ≥ 5 MB văn bản held-out cho mỗi miền (tin tức, Wikipedia, diễn đàn, văn bản pháp lý). Thêm kiểm tra cách tách số theo định dạng Việt Nam (`8.139.881`, `3,14`). Tokenizer cho Track A xem §5.4.

### F10 (Trung bình): các tài liệu mâu thuẫn nhau

- Kế hoạch §0 A5: "tiếng Việt … không bắt buộc"; kế hoạch §2.4: Omni "không thuộc phase 1"; tiêu đề kế hoạch §4 "tám cổng". README đã thay thế cả ba (tiếng Việt bắt buộc, giữ Omni dạng adapter, 11 cổng).
- Ngân sách §0 ghi compute "145–165 USD", README ghi "~185–195". Cả hai đều đúng (compute trên Pro+ so với compute + VM thuê), nhưng người đọc không biết điều đó.
- **Cách sửa:** đặt khung "Quyết định đã được thay thế" ở đầu cả hai file kế hoạch, trỏ tới mục "Quyết định đã chốt" trong README. Đổi tên §4 thành "Cổng G1–G8 (G9–G11 ở tài liệu ngân sách §5.4)". Thêm một câu trong phần tóm tắt ngân sách giải thích hai con số.

### F11 (Trung bình): tiếp tục pre-train (CPT) ở Track B thiếu ba thiết lập quyết định nó có hiệu quả hay không

Ngân sách có 0,5–2 tỷ token CPT tiếng Việt trên một base mở ~1B, nhưng chưa có công thức. **Cách sửa:** ghi vào `docs/pretrain/track-b-cpt.md`:

1. **Replay:** trộn 20–30% dữ liệu theo ngôn ngữ gốc của base model (tiếng Anh/code) để giữ ngưỡng bảo vệ tiếng Anh của G10; ablation 10% với 30% trên một thử nghiệm 0,2 tỷ token.
2. **LR:** warm lại lên 10–30% LR đỉnh của base model rồi giảm dần. Warm lại hết cỡ lên mức đỉnh với ngân sách CPT nhỏ thường gây quên kiến thức.
3. **Tokenizer:** nếu fertility tiếng Việt của tokenizer base lớn hơn 1,3 lần so với ứng viên tốt nhất, hãy chọn base có tokenizer đa ngôn ngữ tốt hơn hoặc mở rộng từ vựng. Embedding mới khởi tạo bằng trung bình embedding của các sub-token cũ, và train embedding + LM head trước trong khoảng 5% số token đầu.

Chọn base theo BPB tiếng Việt đo được trên tập held-out của bạn, không theo danh tiếng. Có các ứng viên cỡ ~0,5–1,7B thuộc các dòng OLMo, Qwen, Llama và Gemma, nhưng **phải kiểm tra từng giấy phép** (một số có giới hạn sử dụng hoặc điều khoản ghi công).

### F12 (Thấp): các mục vệ sinh nhỏ

- `pyproject.toml`: ghim cận trên hoặc dùng lock file cho `torch`, `transformers`, `mlx-lm`. Thêm `scipy>=1.11` khi có code fit scaling.
- CI nên chạy thêm `python -m vifm.evals.factor_eval --lang vi --n-per-bucket 4` để kiểm tra nhánh tiếng Việt, cùng smoke test pre-training mới trên CPU.
- `pytest-asyncio` báo cảnh báo deprecation ở một số môi trường; đặt `asyncio_default_fixture_loop_scope` hoặc bỏ plugin.
- `docs/reviews/README.md` có bảng trống. Thêm bản review này làm một dòng (§8).

---

## 3. Thiết kế lại Track A để G3 có sức thuyết phục

### 3.1 Bộ thí nghiệm

| ID | Câu hỏi | Các nhánh | Seed | Chỉ số chính | Quy tắc quyết định |
|---|---|---|---|---|---|
| E0 | MFU và goodput thực tế là bao nhiêu? | S2, 500 bước, mỗi loại GPU | 1 | token/s, MFU (FLOP đã sửa), bộ nhớ đỉnh | Thay A2 trong ngân sách §1 |
| E1 | Tokenizer nào? | 3 cỡ từ vựng ứng viên (32k/48k/64k) + 2 tokenizer có sẵn | không áp dụng (không cần GPU) | byte mỗi token trên văn bản held-out tiếng Việt và tiếng Anh; tỷ trọng embedding trong tham số ở S1 | Chọn từ vựng nhỏ nhất mà byte/token tiếng Việt cách tốt nhất không quá 3% |
| E2 | LR nào cho mỗi kích thước? | S1 ×3 LR, S2 ×3, S3 ×2 (quanh LR tối ưu của S2) | 1 | loss held-out ở cuối pha hạ LR của WSD | Fit `log LR*` theo `log độ rộng`; dùng cho S4–S5 |
| E3 | Thang | S1–S4 ở LR tốt nhất, mỗi kích thước có các nhánh hạ LR của WSD tại 25%, 50% và 100% ngân sách token | 1 | BPB held-out (tiếng Việt, tiếng Anh tách riêng) | Cho 12 điểm `(N, D, L)` |
| E7 | Mức nhiễu | Seed thứ hai cho S2 và S3 | 2 | độ lệch chuẩn của loss cuối | Đặt mức sai số dự đoán nhỏ nhất có ý nghĩa |
| Backtest | Phép fit có được hiệu chỉnh không? | Fit S1–S3 → dự đoán S4 | – | sai số và độ phủ của khoảng | Nếu S4 nằm ngoài dải 80%, nới dải (hoặc sửa phép fit) trước khi dự đoán S5 |
| E4 | **Dự đoán đăng ký trước** | Fit S1–S4 → dự đoán S5; commit `predictions/S5.json` và gắn tag trước khi chạy | 1 | `|L_đo − L_dự đoán| / L_dự đoán`; độ phủ | Quy tắc đạt G3 bên dưới |
| E5 | Tỷ lệ tiếng Việt có quan trọng không? | Tỷ lệ tiếng Việt 30% với 70% ở S2 | 2 | BPB tiếng Việt, BPB tiếng Anh | Báo cáo đánh đổi; chọn tỷ lệ trộn cho T1 |

**Quy tắc G3 mới (thay "±3%"):** đạt nếu thỏa cả bốn điều:

1. Loss held-out của S5 nằm trong khoảng 80% đã đăng ký trước.
2. Sai số tuyệt đối ≤ 1,5%, hoặc ≤ 3 lần độ lệch chuẩn giữa các seed đã đo, lấy giá trị lớn hơn.
3. Phép fit tốt hơn predictor ngây thơ (luật lũy thừa theo compute chỉ qua S3 và S4).
4. Không có đột biến loss nào không giải thích được (runbook §6).

Giữ "> 3% = không đạt" làm ranh giới cứng. Tôi đã thử phép fit trên dữ liệu tổng hợp sinh từ một luật đã biết với nhiễu 0,3%. Nó dự đoán điểm 164M lệch −0,8%, nhưng dải bootstrap 80% thông thường **không chứa giá trị thật**. Dải bootstrap ngây thơ quá hẹp, nên bước backtest là bắt buộc.

### 3.2 Tính toán cho thang **[GĐ A1–A3]**

Kích thước model dùng `N_nonemb = 12·L·d²` (attention 4d² + SwiGLU ≈ 8d²) và `N_total = N_nonemb + V·d` (embedding dùng chung). FLOP mỗi token = `6·N_total + 6·L·T·d` (attention causal). Số giờ tính ở 312 TFLOP/s × 40% MFU = 1,25×10¹⁴ FLOP/s.

| Kích thước | Số lớp | d_model | Số head | N không tính emb | N tổng | Token (20×N_tổng) | 6·N·D | FLOP đã sửa | Attention cộng thêm | Giờ A100 | token/s cần ở MFU 40% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | 6 | 384 | 6 | 10,6M | 23,2M | 0,46B | 6,5×10¹⁶ | 7,8×10¹⁶ | +20% | 0,17 | 745k |
| S2 | 8 | 512 | 8 | 25,2M | 41,9M | 0,84B | 2,1×10¹⁷ | 2,5×10¹⁷ | +20% | 0,56 | 413k |
| S3 | 10 | 640 | 10 | 49,2M | 70,1M | 1,40B | 5,9×10¹⁷ | 7,0×10¹⁷ | +19% | 1,56 | 250k |
| S4 | 12 | 768 | 12 | 84,9M | 110,1M | 2,20B | 1,5×10¹⁸ | 1,7×10¹⁸ | +17% | 3,79 | 161k |
| **S5 (dự đoán)** | 14 | 896 | 14 | 134,9M | 164,2M | 3,28B | 3,2×10¹⁸ | 3,7×10¹⁸ | +16% | **8,33** | 110k |
| S6 (mở rộng) | 20 | 1152 | 18 | 318,5M | 356,3M | 7,13B | 1,5×10¹⁹ | 1,7×10¹⁹ | +13% | 38,4 | 52k |

Cách đọc bảng:

- **S5 có compute gấp 5,3 lần S3 và 2,2 lần S4.** Backtest (S3 → S4) là phép ngoại suy 2,4 lần, và dự đoán cuối cùng (từ S4) thêm 2,2 lần. Nếu lấy 400M (S6) làm mục tiêu mở rộng, phép ngoại suy từ S4 thành khoảng 10 lần. Biểu đồ khi đó ấn tượng hơn, nhưng cần VM thuê (38 giờ liên tục, vượt quy tắc 20 giờ của repo).
- **Các nấc nhỏ không thể đạt MFU 40% trên một A100.** 745k token/s cho model 23M là không thực tế, vì chi phí khởi chạy kernel và optimizer chiếm phần lớn. Điều này vô hại vì chúng chỉ tốn vài phút, nhưng **chỉ đo MFU ở S4–S5**, đừng để MFU của nấc nhỏ quyết định ngân sách.
- **Batch size:** giữ cố định 256k token mỗi bước (128 × 2.048) cho mọi nấc, để batch size không gây nhiễu phép fit. Như vậy S1 có 1,8 nghìn bước và S5 có 12,5 nghìn bước. Trên A100 40 GB, S5 chạy được với micro-batch 16 × 2.048 và 8 bước tích lũy, ở bf16 với SDPA. Xác nhận bộ nhớ đỉnh trong E0.

### 3.3 Vì sao dùng WSD (warmup–stable–decay) thay vì cosine

Với cosine, mỗi mức token cần một run riêng. Với WSD, một run ở LR không đổi có thể rẽ nhánh thành các đoạn hạ LR tuyến tính ngắn (20% số token của nhánh) tại 25%, 50% và 100% ngân sách. Mỗi kích thước khi đó cho ba điểm `(N, D)` với khoảng 15% compute thêm thay vì 75%. 4 kích thước thành 12 điểm, đủ để fit `L(N, D) = E + A/N^α + B/D^β` thay vì vẽ đường cong qua 2–3 điểm. Đọc tài liệu về WSD (ví dụ báo cáo MiniCPM và các bài "scaling law với WSD" sau đó) để biết độ dài pha hạ LR ảnh hưởng thế nào tới loss cuối. Trước khi dựa vào WSD, xác nhận trên S2 rằng nhánh WSD-100% khớp với một run cosine trong phạm vi nhiễu giữa các seed.

### 3.4 Compute và ngân sách Track A sau điều chỉnh

| Công việc | Giờ A100 hữu ích |
|---|---|
| Smoke test và debug | 2,0 |
| E2 quét LR (S1×3 = 0,51, S2×3 = 1,68, S3×2 = 3,12); các run có LR tốt nhất được dùng luôn làm điểm của thang | 5,3 |
| E3 run S4 3,79 + nhánh WSD trên S1–S4 (+15% = 0,91) | 4,7 |
| E7 seed thứ hai cho S2 + S3 | 2,1 |
| E4 nấc dự đoán S5 | 8,3 |
| E5 ablation tỷ lệ tiếng Việt ở S2 (2 nhánh × 2 seed) | 2,2 |
| **Tổng Track A** | **24,6** (kịch bản cơ sở của repo là 3,1 + 6,0 + 3,8 = 12,9) |

Tổng kịch bản cơ sở mới là 89,3 + 11,7 = **101,0 giờ A100 hữu ích**. Theo công thức của repo (hữu ích ÷ goodput × 1,15 × 12 CU/giờ × 0,0999 USD):

- Pro+ (goodput 0,85): 136,6 giờ trả tiền, 1.640 CU, **164 USD** (hiện tại 145 USD).
- Pro (goodput 0,75): 154,9 giờ trả tiền, 1.859 CU, **186 USD** (hiện tại 164 USD).

Tức là tăng 19–22 USD. Kế hoạch chính thức (1.600 CU) cần mua thêm một hoặc hai gói 9,99 USD. Tổng vẫn dưới trần 250 USD. Nếu eo hẹp, giảm E5 xuống một seed (−1,1 giờ) trước khi động vào E2 hay E7: mức nhiễu và phép quét LR là thứ làm G3 đáng tin.

---

## 4. Code cần bổ sung (bản phác đã chạy thử)

Mọi đoạn code dưới đây đã chạy trong môi trường của tôi. Cần ghim và kiểm tra: **PyTorch ≥ 2.4** (`nn.RMSNorm`, AdamW `fused=True`, SDPA), **numpy ≥ 1.26**, **scipy ≥ 1.11** (fit scaling). Cấu trúc đề xuất:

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

Đây là decoder pre-norm với RMSNorm, vị trí xoay (RoPE), SwiGLU, QK-norm (chặn độ lớn logit attention, một lớp bảo vệ rẻ chống hiện tượng logit tăng dần gây đột biến ở cuối run), embedding dùng chung (rất cần ở S1–S3, nơi ma trận embedding chiếm phần lớn tham số), khởi tạo thu nhỏ theo độ sâu cho các phép chiếu đầu ra của nhánh residual, và z-loss.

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

`train_flops_per_token(GPTConfig())` trả về 1,14×10⁹ cho S5, khớp với bảng §3.2. Trong `cost_model.py`, đổi `measure_mfu(params, tok_s, gpu)` thành `measure_mfu(flops_per_token, tok_s, gpu)` và giữ một hàm bọc (đánh dấu deprecated) để các test hiện có vẫn đạt.

### 4.2 Luồng dữ liệu có thể resume (`src/vifm/pretrain/data.py`)

Token được lưu một lần dưới dạng memmap `uint16` phẳng (từ vựng ≤ 65.535), các tài liệu nối với nhau bằng token kết thúc văn bản. Batch của một bước toàn cục chỉ phụ thuộc vào `(seed, step)`, nên resume sau khi Colab ngắt kết nối là chính xác và không cần lưu trạng thái loader.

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

Khi bắt đầu phiên, chép shard vào ổ đĩa cục bộ của VM Colab thay vì đọc qua ổ Drive gắn bằng FUSE. Một shard 3,3 tỷ token nặng 6,6 GB ở mức 2 byte mỗi token. Ghi lại chỉ số batch của mọi bước có loss đột biến, để phát lại được batch đó (§6).

### 4.3 Lõi vòng lặp huấn luyện (`src/vifm/pretrain/train.py`)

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

Ghi chú:

- `ce.item()` buộc đồng bộ GPU ở mọi micro-step. Khi chạy thật, cộng dồn trên thiết bị và đồng bộ mỗi 50 bước.
- Siêu tham số khởi đầu (đối chiếu với các config OLMo-2 đã công bố cho model nhỏ): AdamW β = (0,9; 0,95), weight decay 0,1 chỉ trên ma trận, clip 1,0, warmup khoảng 2% số bước, z-loss 1e-4, LR đỉnh lấy từ E2. Ở S1, quét E2 quanh 1e-3–6e-3, vì model nhỏ chịu được LR cao.
- Profile một lần ở S4 bằng `torch.profiler` (hoạt động CUDA, 5 bước đo sau 10 bước làm nóng). Xuất trace dạng Chrome và kiểm tra rằng nạp dữ liệu và `optimizer.step` chiếm < 5% thời gian mỗi bước, và `torch.compile` không báo graph break (`TORCH_LOGS=graph_breaks`). Trên Colab, những thứ hay làm sụt MFU nhất là ổ Drive gắn ngoài, micro-batch quá nhỏ, và chạy fp32 do quên bật autocast.

### 4.4 Chuẩn hóa và khử trùng lặp (`src/vifm/data/normalize.py`, `dedup.py`)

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

**Chọn b và r.** Một cặp có độ tương đồng Jaccard s trở thành ứng viên với xác suất `1 − (1 − s^r)^b`. Tôi đã tính ba cấu hình:

| b × r (n = b·r) | Ngưỡng ≈ (1/b)^(1/r) | P tại s = 0,5 | s = 0,6 | s = 0,7 | s = 0,8 | s = 0,9 |
|---|---|---|---|---|---|---|
| 20 × 5 (100) | 0,55 | 0,47 | 0,80 | 0,975 | 1,00 | 1,00 |
| **16 × 8 (128)** | **0,71** | 0,06 | 0,24 | 0,61 | 0,95 | 1,00 |
| 14 × 9 (126) | 0,75 | 0,03 | 0,13 | 0,44 | 0,87 | 1,00 |

Tôi đề xuất 16 × 8. Cấu hình này bắt 95% các cặp có s ≥ 0,8 (tin đăng lại với phần đầu trang khác nhau) và chỉ gửi ít cặp s ≈ 0,5 sang bước xác minh. Xác minh mỗi ứng viên bằng tỷ lệ trùng chữ ký (ước lượng Jaccard) ≥ 0,7, rồi giữ một tài liệu cho mỗi thành phần liên thông (union-find), ưu tiên tài liệu dài nhất hoặc được crawl sớm nhất. Trong bài thử của tôi, một bản sao mã hóa NFD có sửa "hợp lý → hợp lí" bị gắn cờ với Jaccard ước lượng 0,76, còn một câu không liên quan có điểm 0,0. Với hàng chục triệu tài liệu, dùng một bản cài đặt đã biên dịch (ví dụ `datasketch` ≥ 1.6, hoặc công cụ khử trùng lặp viết bằng Rust/Spark) với cùng cách tạo shingle và tham số, và giữ module này làm bản cài đặt tham chiếu và test oracle.

### 4.5 Kiểm tra nhiễm dữ liệu (`src/vifm/evals/contamination.py`)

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

Chạy trên mọi shard huấn luyện (Track A) và trên dữ liệu CPT/SFT (Track B), đối chiếu với mọi bộ eval. Với câu ngắn (dưới 13 âm tiết, ví dụ prompt số học được sinh tự động), kiểm tra trùng khớp chuỗi đã chuẩn hóa. Báo cáo số câu trúng theo từng bộ eval. Sau đó **loại câu bị nhiễm khỏi bộ eval**, không loại khỏi dữ liệu huấn luyện (rẻ hơn và giữ nguyên run huấn luyện), và báo cáo điểm trên phần sạch.

### 4.6 Fit scaling (`src/vifm/scaling/fit.py`)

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

Fit trên loss **held-out**, tiếng Việt và tiếng Anh tách riêng, đo ở cuối mỗi nhánh hạ LR của WSD, không fit trên loss huấn luyện vốn nhiễu. Ghi `predictions/S5.json` gồm `{tham số fit, dự đoán điểm, khoảng 80%, dự đoán ngây thơ, commit dữ liệu, hash config}`, rồi chạy `git tag s5-prediction` và push **trước khi** job S5 bắt đầu. Dấu thời gian của tag là bằng chứng đăng ký trước.

### 4.7 Sửa bộ chấm (`factor_eval.py`, thay `_BOXED`, `_FINAL`, `_normalise`)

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

Test cần thêm: năm dòng của bảng F6, mỗi dòng mong đợi 1, cộng với `\boxed{1627} hoặc \boxed{5003}`, vẫn phải bằng 0.

---

## 5. Pipeline dữ liệu tiếng Việt (Track A và CPT của Track B)

### 5.1 Các bước và ngưỡng (giá trị khởi đầu **[GĐ]**, tinh chỉnh bằng một đợt rà soát 1.000 tài liệu)

| Bước | Quy tắc | Lý do | Kiểm tra |
|---|---|---|---|
| 1. Chuẩn hóa | NFC cho mọi văn bản; bỏ ký tự điều khiển; sửa lỗi mã hóa (ví dụ bằng `ftfy`, kiểm tra phiên bản) | Trộn NFC/NFD âm thầm chia đôi từ vựng | % tài liệu bị NFC thay đổi |
| 2. Nhận dạng ngôn ngữ | LID kiểu fastText (kiểm tra model và giấy phép), giữ `vi` với p ≥ 0,65 (và `en` cho phần tiếng Anh) | Trang trộn ngôn ngữ phổ biến; cắt quá chặt sẽ mất văn bản kỹ thuật | Đọc 200 tài liệu gần ngưỡng |
| 3. Lọc chất lượng theo luật | 50 ≤ số âm tiết ≤ 100k; tỷ lệ âm tiết có dấu tiếng Việt 0,25–0,75 với `vi` (≈0 nghĩa là không dấu, tức văn bản telex hoặc đã bỏ dấu; quá cao nghĩa là danh sách hoặc từ khóa); tỷ lệ dòng lặp ≤ 0,3; tỷ lệ ký hiệu trên từ ≤ 0,1; bỏ trang chủ yếu là menu hoặc danh sách | Tiếng Việt không dấu dạy model bỏ dấu; trang SEO lặp lại nhiều | % bị loại theo từng luật, rà 100 tài liệu bị loại mỗi luật |
| 4. Khử trùng lặp chính xác | Hash của `match_key(doc)`; đồng thời bỏ các dòng lặp > N lần trong cùng một tên miền (nội dung lặp chung) | Rẻ, loại được các bản mirror | Đếm |
| 5. Khử gần trùng lặp | MinHash-LSH 16 × 8 trên 5-gram âm tiết, xác minh ≥ 0,7, giữ một tài liệu mỗi cụm (§4.4) | Tin đăng lại; trùng lặp lãng phí compute và làm tăng học thuộc | Histogram kích thước cụm; đọc 20 cụm |
| 6. Thông tin cá nhân | Regex cho số điện thoại (+84 / 0 theo sau là 9–10 chữ số), email, số định danh (CCCD: 12 chữ số) → che | Rủi ro pháp lý và đạo đức | Độ chính xác trên 200 trường hợp trúng |
| 7. Khử nhiễm | §4.5 đối chiếu mọi bộ eval và tài liệu của chính repo | G7 | `reports/contamination.json` |
| 8. Tokenize và chia shard | memmap uint16 cho mỗi tỷ lệ trộn, kèm manifest gồm nguồn, số tài liệu, số token và hash | Tái lập | Commit manifest |

Giữ một **tập held-out cho mỗi miền** (tin tức, Wikipedia, diễn đàn, văn bản pháp lý/hành chính, mỗi miền ≥ 5 MB), tách ra **trước khi** khử trùng lặp, kèm kiểm tra gần trùng lặp chéo để tài liệu held-out không có "bản sinh đôi" trong tập huấn luyện. Đây là các tập BPB cho G3, G10 và phép fit scaling.

**Ablation bộ phân loại chất lượng (để sau, không bắt buộc ở phase 1):** một bộ phân loại nhỏ train trên Wikipedia tiếng Việt / báo chí uy tín (lớp dương) so với web ngẫu nhiên (lớp âm), giữ X% điểm cao nhất. Thử nó dưới dạng ablation 2 nhánh ở S2, vì bộ phân loại có thể chọn lệch về một văn phong (báo chí) và làm hại tiếng Việt hội thoại mà demo cần.

### 5.2 Tính toán khối lượng **[GĐ]**

Track A cần 3,3 tỷ token ở S5. Với 50% tiếng Việt, đó là 1,65 tỷ token tiếng Việt. Nếu tokenizer Track A cho khoảng 1,4 token mỗi âm tiết tiếng Việt **[GĐ, đo trong E1]**, tức là khoảng 1,2 tỷ âm tiết, cỡ 4–6 GB văn bản UTF-8, trước khi lọc. Pipeline dự kiến loại 40–70% **[GĐ]**, nên cần chuẩn bị 10–15 GB văn bản tiếng Việt thô. Bắt đầu từ các kho đã được khử trùng lặp bên trong từng kho, nhưng vẫn khử trùng lặp chéo giữa các nguồn. Vì chỉ chạy một epoch, không có dữ liệu nào lặp lại. Ghi số token theo từng nguồn vào data card.

### 5.3 Data card (`docs/data/vi-data-card.md`)

Liệt kê cho từng nguồn: tên, phiên bản hoặc ngày, URL, giấy phép, số token sau mỗi bước, tỷ lệ ngôn ngữ, tỷ lệ miền, vấn đề đã biết, và lý do loại bỏ. Thêm nguồn CPT và SFT của Track B. Người cấp vốn và bất kỳ đối tác dữ liệu công nào sau này sẽ hỏi tài liệu này đầu tiên, và góc nhìn "Make in Vietnam / dữ liệu quốc gia" trong ghi chú chính sách phụ thuộc vào nó.

### 5.4 Tokenizer cho Track A

- Train BPE mức byte (Hugging Face `tokenizers` ≥ 0.19, cần kiểm tra) trên một mẫu NFC của tỷ lệ trộn cuối cùng, cùng tỷ lệ Việt/Anh như khi huấn luyện.
- Pre-tokenizer: tách từng chữ số riêng. Điều này phục vụ trực tiếp câu chuyện số học ở kế hoạch §1.3, và kiểm tra `number_splits` sẵn có sẽ cho thấy điều đó.
- Từ vựng: so sánh 32k / 48k / 64k. Ở S1, từ vựng 64k sẽ đặt 25M tham số vào embedding so với 10,6M ở các block, làm méo thang. Chọn từ vựng nhỏ nhất mà byte/token tiếng Việt cách mức tốt nhất không quá 3%.
- Báo cáo **byte mỗi token** và token trên 1.000 âm tiết, so với hai tokenizer đa ngôn ngữ có sẵn. Lưu ý chữ cái tiếng Việt có dấu chiếm 2–3 byte trong UTF-8, nên **BPB so sánh được giữa các tokenizer trong cùng một ngôn ngữ, không so sánh được giữa các ngôn ngữ**. Đừng bao giờ so BPB tiếng Việt với BPB tiếng Anh trong bài trình bày.

---

## 6. Runbook ổn định huấn luyện (Track A; áp dụng cả cho CPT Track B)

Ngưỡng cảnh báo ở §7 của kế hoạch đã tốt. Hãy thêm thứ tự chẩn đoán, để một lần đột biến chỉ tốn một giờ thay vì một ngày:

| Triệu chứng | Giả thuyết theo thứ tự | Kiểm tra | Hành động |
|---|---|---|---|
| Loss > 1,5 lần trung vị 200 bước, rồi hồi lại | 1. Batch xấu (văn bản rác hoặc nhị phân, chuỗi lặp rất dài); 2. LR hơi cao | Phát lại các chỉ số batch đã ghi trên checkpoint gần nhất; giải mã và đọc batch | Loại các cửa sổ đó khỏi thứ tự (lưu danh sách trên git); chạy tiếp |
| Đột biến không hồi, gnorm tăng liên tục hơn 100 bước | 1. LR quá cao với độ rộng này; 2. logit attention tăng dần; 3. logit đầu ra trôi | Vẽ logit attention lớn nhất theo lớp, logsumexp của logit đầu ra, gnorm theo lớp | Quay lại 1–2 checkpoint, giảm LR còn 0,7 lần, xác nhận QK-norm và z-loss đang bật; nếu tái diễn, tăng warmup thêm 20% |
| NaN hoặc inf | 1. Thiếu đường fp32 (loss tính bằng bf16); 2. phép chia trong một hàm norm tự viết; 3. checkpoint hỏng | Chạy lại đúng bước đó ở fp32; `torch.autograd.detect_anomaly` trên một bước | Sửa đường dtype; khôi phục checkpoint trước; checkpoint ghi nguyên tử nên bản trước còn nguyên |
| Loss đi ngang cao hơn hẳn đường fit | 1. Thứ tự dữ liệu không xáo trộn (từng miền một); 2. warmup quá dài hoặc LR quá thấp; 3. tokenizer của dữ liệu khác với config model | Xem loss theo miền; so với kết quả quét E2 | Sửa rồi chạy lại; tuyệt đối không "sửa" bằng cách thay đổi phép fit |
| Thông lượng giảm > 30% | 1. Colab cấp GPU khác; 2. I/O của Drive; 3. biên dịch lại | `nvidia-smi`; thời gian nạp dữ liệu mỗi bước; `TORCH_LOGS=recompiles` | Chép shard vào đĩa cục bộ; sửa các shape động |

Viết một postmortem ngắn, không đổ lỗi, cho mọi sự cố tốn hơn nửa ngày, như kế hoạch đã nêu. Ghi thêm vào log run giả thuyết nào là đúng; sau phase 1, bảng này sẽ thành dữ liệu của chính đội.

---

## 7. Thay đổi cho tài liệu (sẵn để chép)

1. **README:**
   - Bảng trạng thái: thêm các dòng "Code huấn luyện Track A: ⏳ (src/vifm/pretrain)", "Pipeline dữ liệu tiếng Việt: ⏳", "Kiểm tra nhiễm dữ liệu: ⏳", và chuyển sang ✅ khi hoàn thành.
   - Ở mục "Hai hướng làm song song", thay "Dự đoán loss của model lớn nhất trước khi train" bằng "Đăng ký trước dự đoán loss của S5 bằng git tag trước khi train (docs/pretrain/scaling-prediction.md)".
   - Thay dòng demo 8139881 bằng "một số do khán giả chọn".
2. **Kế hoạch (en và vi):**
   - Thêm khung "Quyết định đã được thay thế" (F10).
   - Thay ngưỡng của G3 bằng quy tắc bốn phần ở §3.1.
   - G5: đo trên các số được sinh tự động; 8139881 chỉ để minh họa.
   - G7: liên kết tới `contamination.py`.
   - §5.1: BPB "theo từng ngôn ngữ, không so giữa các ngôn ngữ".
   - §3 Track A: thay 20M/60M/150M bằng S1–S5 và bảng thí nghiệm.
3. **Ngân sách (en và vi):**
   - §1 A10: thay bằng công thức có tính attention và định nghĩa N.
   - §3.1: thay ba dòng Track A bằng bảng ở §3.4 và cập nhật tổng (kịch bản cơ sở 101,0 giờ hữu ích).
   - §3.2: tính lại bằng `python -m vifm.budget.cost_model` sau khi cập nhật `JOBS`.
   - §0: giải thích 145–165 USD so với 185–195 USD.
   - Thêm dòng "xử lý dữ liệu" (CPU, lưu trữ 10–15 GB dữ liệu thô và các shard, compute gần như 0 USD trên CPU của Colab, nhưng tốn 1–2 ngày công kỹ sư).
4. **Tài liệu mới:** `docs/pretrain/track-a-recipe.md` (kiến trúc, siêu tham số, config), `docs/pretrain/scaling-prediction.md` (giao thức kèm mẫu đăng ký trước), `docs/pretrain/stability-runbook.md` (§6), `docs/pretrain/track-b-cpt.md` (F11), `docs/data/vi-data-card.md` (§5.3).
5. **ERRATA:** thêm một dòng cho việc `6·N·D` đánh giá thấp compute (F4) khi ngân sách đã được cập nhật.

## 8. Dòng cho `docs/reviews/README.md`

| # | Vai trò | Trạng thái | Thay đổi đã áp dụng |
|---|---|---|---|
| 1 | Research engineer, pre-training | Đang mở | F1–F12; xem `docs/reviews/pretraining-research-engineer.md` |

Theo dõi mỗi mã F bằng một GitHub issue có nhãn `review:pretraining`, và đóng issue bằng commit sửa lỗi, để bảng có thể liên kết tới bằng chứng.

---

## 9. Trình tự tháng 1 sau điều chỉnh (vừa với Colab Pro, 9,99 USD)

| Tuần | Công việc | Kết quả commit lên git |
|---|---|---|
| 1 | Sửa bộ chấm (F6), đồng bộ tài liệu (F10), sửa công thức FLOP (F4), smoke test pre-training trên CPU (F1) | CI xanh với các test mới |
| 1–2 | Pipeline dữ liệu trên một lát 1 GB; nghiên cứu tokenizer E1 (chỉ cần CPU) | Data card v0, báo cáo tokenizer |
| 2 | Hiệu chỉnh thông lượng E0 ở S2 (khoảng 0,5 giờ A100); run S1 đầu tiên trên T4/L4 | MFU và goodput đo được thay cho A2, A7, A8 |
| 3–4 | E2 quét LR S1–S2 (khoảng 2,2 giờ A100, nằm trong 8,3 giờ của một tháng Pro); báo cáo nhiễm dữ liệu v0 | Đường loss, biểu đồ LR theo độ rộng |

Tháng 2 (Pro+) sau đó chạy S3, S4, backtest, đăng ký trước và S5, như trong kế hoạch chính thức hiện có. **Cuối tháng 1, người cấp vốn thấy một stack pre-training tiếng Việt chạy được với đường loss thật, chứ không phải một bản kế hoạch.**

## 10. Độ bất định và những gì cần kiểm tra

- Mọi con số giờ và tiền ở trên kế thừa giả định của repo (312 TFLOP/s, MFU 40%, đơn giá CU của Colab). Hãy thay bằng số đo từ E0. MFU của model nhỏ trên một A100 rất có thể chỉ 25–35%, khi đó số giờ của S5 tăng từ 8,3 lên khoảng 9,5–13.
- Mức nhiễu giữa các seed (A4) và hiệu suất thu dữ liệu (§5.2) là giả định. E7 và số đếm của pipeline sẽ thay thế chúng.
- Những mảng thay đổi nhanh và chỉ được phác ở đây: tỷ lệ token tối ưu về compute cho model đa ngôn ngữ nhỏ (thực tế hiện nay, các model hướng tới suy luận thường dùng tỷ lệ cao hơn nhiều so với 20 token/tham số), WSD và các lịch LR khác, và bộ phân loại chất lượng dữ liệu cho ngôn ngữ ít tài nguyên. Trước khi chốt công thức, hãy đọc báo cáo kỹ thuật và config OLMo-2 hiện hành, bài Chinchilla và các công trình tái lập sau đó về cách fit `L(N, D)`, các báo cáo MiniCPM/WSD, và tài liệu FineWeb-2 về lọc dữ liệu đa ngôn ngữ.
- Điều khoản giấy phép của mọi bộ dữ liệu và base model phải do đội tự kiểm tra. Bản review này không phải tư vấn pháp lý.
