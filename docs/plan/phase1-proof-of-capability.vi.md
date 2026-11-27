# Giai đoạn 1 – Chứng minh năng lực: Model chạy trên Mac Mini M2 cần đạt được gì

> **Các quyết định đã thay thế (cập nhật sau review 01, xem [README → Quyết định đã chốt](../../README.md#quyết-định-đã-chốt)).**
> - A1 xác nhận: Mac Mini M2 8GB. A5 bị thay: **tiếng Việt là bắt buộc** ở phase 1.
> - Mục 2.4 bị thay: **giữ Omni ở phase 1 dưới dạng adapter** trên model ~1B (≤ ~20% compute, cắt đầu tiên nếu trễ).
> - Mục 4 liệt kê cổng G1–G8; **G9–G11** nằm ở tài liệu ngân sách mục 5.4. G3 được thay bằng quy trình đăng ký trước trong [`docs/pretrain/scaling-prediction.md`](../pretrain/scaling-prediction.md).
> - Thang 20M/60M/150M của Track A được thay bằng S1–S5 ([`docs/pretrain/track-a-recipe.md`](../pretrain/track-a-recipe.md)). Số 8139881 chỉ để minh họa; G5 đo trên các số sinh mới.

**Đối tượng đọc:** nhóm sáng lập và những người sẽ duyệt hardware cho giai đoạn tiếp theo.
**Câu hỏi:** trong phase này cần chứng minh model có tiềm năng và nhóm làm chủ công nghệ, để kêu gọi hardware cho các giai đoạn sau. Model chạy trên Mac Mini M2 cần đạt được điều gì?
**Trả lời ngắn:** model trên Mac Mini không cần ấn tượng về điểm số tuyệt đối. Nó cần là *bằng chứng thuyết phục* cho bốn điều: (1) nhóm tự train được language model from scratch và dự đoán được nó sẽ scale ra sao; (2) nhóm post-train được để model cải thiện đo lường được trên các task có thể kiểm chứng; (3) mọi con số đưa ra đều đáng tin (khoảng tin cậy, nhiều seed, kiểm tra contamination, harness đóng băng phiên bản); và (4) toàn bộ vòng train → quantise → chạy local → evaluate đã chạy trơn tru end-to-end, để hardware mới đổ thẳng vào model lớn hơn chứ không phải vào việc dựng hạ tầng. Mục 4 biến điều này thành tám cổng đạt/không đạt.

---

## 0. Giả định (vì request chưa nêu rõ)

| # | Giả định | Vì sao quan trọng | Cách xác nhận |
|---|---|---|---|
| A1 | Mac Mini M2 cấu hình cơ bản: 8 GB unified memory, băng thông bộ nhớ ~100 GB/s. Có bản 16/24 GB. | Quyết định trần kích thước model khi inference local. | `system_profiler SPHardwareDataType` trên máy demo. |
| A2 | Compute train cho phase 1 là Colab Pro (hoặc Pro+), có thể thuê thêm GPU ngắn hạn; không có cluster riêng. | Quyết định cỡ model có thể trung thực gọi là "from scratch". | Kiểm tra giá compute unit và mức tiêu hao A100/L4 hiện tại trên trang billing; các số này thay đổi thường xuyên. |
| A3 | GPU lớp A100 đạt ~40% model FLOPs utilisation (MFU) khi có. **Giả định**, chưa đo. | Mọi ước tính thời gian train bên dưới dựa vào đây. | Đo tokens/s trên 500 step đầu của run thật rồi tính lại. |
| A4 | Người quyết định đủ kỹ thuật để đọc loss curve và khoảng tin cậy, nhưng sẽ quyết dựa trên bản tóm tắt một trang. | Định hình bộ bằng chứng (mục 9). | — |
| A5 | Năng lực tiếng Việt là mong muốn nhưng không bắt buộc ở phase 1. | Ảnh hưởng data mix và một eval tùy chọn. | Thống nhất với nhóm; nếu bắt buộc, thêm tập perplexity tiếng Việt held-out và một tập QA tiếng Việt. |

Mọi ngưỡng trong báo cáo là **đề xuất**. Ngưỡng nào phụ thuộc vào baseline chưa đo thì quy tắc là "đặt tương đối so với baseline đã đo", và tôi ghi rõ.

---

## 1. Vì sao model from scratch không trả lời được "ước nguyên tố lớn nhất của 8139881"

Đáp án kỳ vọng là đúng: 8.139.881 = 1.627 × 5.003, cả hai thừa số đều là số nguyên tố. Việc model trả lời sai là điều dự đoán được, và giải thích được điều đó chính là một bằng chứng làm chủ công nghệ.

**1.1 Đây là bài toán tính toán, không phải nhớ lại.** Không có văn bản web nào chứa phân tích thừa số của số này, nên model chỉ học dự đoán token tiếp theo từ web không có gì để "nhớ ra". Nó phải *thực thi một thuật toán*.

**1.2 Thuật toán dài bao nhiêu?** √8.139.881 ≈ 2.853. Phép chia thử sẽ tìm thấy thừa số nhỏ 1.627 trước, nghĩa là phải thử mọi số nguyên tố đến 1.627: 258 số (π(1627) = 258). Sau đó phải xác nhận 5.003 là số nguyên tố bằng cách thử các số nguyên tố đến √5003 ≈ 70,7: thêm 19 số. Tổng cộng khoảng 277 phép kiểm tra chia nhiều chữ số, tất cả đều phải đúng.

Nếu mỗi bước đúng độc lập với xác suất p, xác suất thành công toàn bộ ≈ p^277:

| độ chính xác mỗi bước p | p^277 |
|---|---|
| 0,99 | 0,062 |
| 0,995 | 0,25 |
| 0,999 | 0,76 |

Ngay cả model đúng 99% mỗi bước số học cũng chỉ thành công khoảng 6%. (Giả định độc lập là đơn giản hóa; lỗi thực tế thường tương quan và làm kết quả tệ hơn.)

**1.3 Tokenisation chống lại số học.** Tùy tokenizer, "8139881" bị cắt thành các mảnh như `813|988|1` hoặc từng chữ số. Token số theo mảnh che mất giá trị hàng, một lý do đã biết khiến model nhỏ thất bại ở số học nhiều chữ số. Kiểm tra bằng `tokenizer.tokenize("8139881")`.

**1.4 Base model không được huấn luyện để làm từng bước hay biết dừng.** Không có instruction tuning và post-training cho reasoning, model sẽ viết tiếp theo phong cách dữ liệu pretraining, thường đưa ra một con số rất tự tin.

**1.5 Không có verifier trong vòng lặp.** Reasoning model có được chuỗi tính toán dài phần lớn nhờ reinforcement learning with verifiable rewards (RLVR): model chỉ được thưởng khi một bộ kiểm tra tự động xác nhận đáp án cuối. Base model from scratch chưa trải qua bước này.

**1.6 Hành vi sản phẩm đúng là dùng tool.** Ngay cả model frontier lớn cũng được kỳ vọng gọi calculator hoặc code interpreter cho câu này. Với model ≤1B trên Mac, gọi `sympy.factorint(8139881)` qua một Python tool chạy trong sandbox là thiết kế đúng, và "model biết khi nào gọi tool và đọc đúng kết quả" là một kỹ năng đo được và có giá trị.

**1.7 Một câu hỏi không phải là một bài evaluation.** Một lần trả lời sai gần như không nói gì về model. Thay bằng một tập sinh tự động (mục 5.2): 1.000 số semiprime và hợp số, phân tầng theo số chữ số, chấm bằng verifier chính xác, có và không có tool. Điều đó biến một giai thoại thành đường cong năng lực ("độ chính xác theo số chữ số"), thuyết phục hơn nhiều với nhà đầu tư.

**Thang chẩn đoán chạy trên model hiện tại (1–2 ngày):**
1. Kiểm tra tokenizer trên 50 số dài 3–10 chữ số.
2. Probe số học một bước: 500 câu hỏi chia hết dạng số 4 chữ số ÷ số 2 chữ số, exact-match. Bước này ước lượng p.
3. Cùng câu hỏi gốc với prompt yêu cầu làm từng bước (chain of thought).
4. Cùng câu hỏi khi có Python tool.
5. Vẽ độ chính xác theo số chữ số cho từng điều kiện. Nếu (2) thấp, cần sửa ở data/tokenisation/SFT; nếu (2) cao nhưng (3) hỏng với số dài, cần RLVR và tool; nếu (4) hỏng, cần sửa định dạng tool-call trong SFT.

---

## 2. Trả lời các câu hỏi phụ

### 2.1 Dùng Colab Pro có được không?
Đủ cho **track from scratch ở quy mô nhỏ** và cho **post-train một open base model ~1B**; không đủ để pretrain from scratch một model 1B cạnh tranh.

Compute train ≈ 6 × N (tham số) × D (token). Với giả định đỉnh 312 TFLOP/s (A100 bf16) × 40% MFU ≈ 1,25 × 10^14 FLOP/s:

| Model | Token (≈20 token/tham số, quy tắc compute-optimal) | FLOPs | Giờ A100 (giả định MFU 40%) |
|---|---|---|---|
| 150M | 3B | 2,7 × 10^18 | ~6 |
| 400M | 8B | 1,9 × 10^19 | ~43 |
| 1B | 20B | 1,2 × 10^20 | ~267 |

Hạn mức hằng tháng của Colab Pro trước đây chỉ mua được cỡ vài đến khoảng chục giờ A100; Pro+ gấp vài lần. **Cần kiểm tra giá và khả năng có GPU hiện tại**; A100 không được đảm bảo và session có thể bị ngắt. Quy tắc thực hành: lưu checkpoint mỗi 15–30 phút lên Google Drive hoặc bucket, data loader phải resume được theo global step, ghi git commit và config chính xác kèm mỗi checkpoint, và giữ code train giống hệt code sẽ chạy trên cluster (đây là một phần câu chuyện "làm chủ").

### 2.2 Dùng codebase và dataset của OLMo có được không?
Được, và đây là lựa chọn mạnh nhất cho phase này. OLMo công bố mở code train (OLMo-core), dữ liệu (Dolma và các data mix OLMo sau này) và các checkpoint trung gian. Xác nhận license hiện hành trước khi bắt đầu (trước đây là Apache-2.0 cho code và ODC-BY cho data) và ghi vào model card.

Giá trị thực sự là **các đường cong tham chiếu**: có thể train một model nhỏ kiểu OLMo bằng pipeline của chính mình rồi so loss curve và eval curve với checkpoint công khai tại cùng số token. Cũng có các bộ model nhỏ công khai kèm checkpoint (ví dụ bộ Pythia, và các bộ model nhỏ so sánh data recipe của AI2; kiểm tra bản đang phát hành). Khớp được đường cong đã công bố bằng run của chính mình thuyết phục hơn bất kỳ điểm benchmark đơn lẻ nào.

Cần nói chính xác: "train from scratch theo recipe OLMo với dữ liệu mở" là trung thực và đáng nể. Không gọi một checkpoint OLMo đã fine-tune là from scratch; tách và ghi nhãn rõ hai track (mục 3).

### 2.3 Có chạy inference được trên Mac Mini M2 không?
Có, với model đến khoảng 1–3B trên máy 8 GB, và đến khoảng 7–8B trên máy 16–24 GB ở 4-bit. Tốc độ decode chủ yếu bị giới hạn bởi băng thông bộ nhớ: mỗi token phải đọc toàn bộ weight một lần.

Cận trên tốc độ decode ≈ băng thông ÷ dung lượng weight (ước tính; cần đo):

| Model | Weight 4-bit | Trần lý thuyết ở 100 GB/s | Kỳ vọng thực tế (~50–60% trần, giả định) |
|---|---|---|---|
| 400M | ~0,25 GB | ~400 tok/s | ~150–250 tok/s |
| 1B | ~0,6 GB | ~170 tok/s | ~80–100 tok/s |
| 3B | ~1,8 GB | ~55 tok/s | ~25–35 tok/s |

Công cụ: Apple MLX (`mlx-lm`) hoặc `llama.cpp` với GGUF; cả hai hỗ trợ quantisation 4-bit. Kiểm tra phiên bản khi pin.

### 2.4 Có nên là omni / multimodal model?
**Không ở phase 1.** Mỗi modality nhân thêm khối lượng data, compute và evaluation, và làm loãng bằng chứng về text model mà nhà đầu tư sẽ soi kỹ. Lộ trình đề xuất:
- Phase 1: chỉ text, có tool calling.
- Phase 1.5 (mục tiêu mở rộng, chỉ khi các cổng phase 1 đạt sớm): thêm vision adapter theo mẫu chuẩn "image encoder đóng băng + projector nhỏ + language model", train trên QA về biểu đồ và ảnh chụp màn hình. Đây là cầu nối rẻ nhất tới các benchmark đọc biểu đồ và computer-use trong danh sách.
- Phase 2+: pretraining multimodal gốc hoặc audio, với hardware thật.

### 2.5 Có là cơ sở để chạy các benchmark sau này không?
Có về **hạ tầng**, không về **điểm số**. Tôi không xác minh được mọi số phiên bản trong danh sách (Terminal-Bench 4.0, FrontierCode v1.1, CursorBench 4.0, GDPVal-AA v2.1, AutomationBench, HLE, Terminal-Bench-Science 0.1, OSWorld 2.1, Chartography Benchmark); cần kiểm tra bản phát hành, license, harness và chính sách contamination hiện tại của từng benchmark trước khi cam kết. Những gì có thể khẳng định:

- Đây là các benchmark agentic ở mức frontier (task terminal, kỹ thuật phần mềm, sản phẩm công việc chuyên môn, câu hỏi chuyên gia rất khó, dùng máy tính qua GUI, hiểu biểu đồ). Model ≤1B sẽ đạt bằng hoặc gần 0 trên tất cả.
- Điểm ở mức sàn không mang tín hiệu: không phân biệt được model tốt hơn với model kém hơn, và biểu đồ "0% → 0%" làm hại bài pitch.
- Phase 1 cần giao **sự sẵn sàng của harness**: model nói được định dạng tool-call mà agent loop điều khiển được, chạy được trong terminal sandbox, và đã chạy smoke test 10–20 task của một benchmark kiểu terminal để chứng minh pipeline thông end-to-end. Báo cáo là "pipeline đã kiểm chứng", không bao giờ là điểm năng lực.

Ánh xạ cho các phase sau:

| Nhóm benchmark | Cần gì | Phase sớm nhất có tín hiệu trên mức sàn (ước tính) |
|---|---|---|
| Task terminal / terminal-science | tool use, chuỗi dài, shell sandbox | Phase 2 (7B+ với RL trên môi trường terminal) |
| Benchmark coding (kiểu FrontierCode, CursorBench) | code RL, ngữ cảnh cấp repo | Phase 2–3 |
| Benchmark công việc chuyên môn (kiểu GDPVal, AutomationBench) | tài liệu dài, tool, output được chấm | Phase 3 |
| HLE | kiến thức chuyên gia + reasoning; một phần multimodal | Phase 3 |
| OSWorld / biểu đồ | vision + thao tác GUI | Phase 2 chỉ khi track vision bắt đầu |

### 2.6 Ánh xạ các vị trí tuyển dụng với bằng chứng phase 1

| Vị trí | Bằng chứng phase 1 mà demo cần có |
|---|---|
| Research Engineer / Scientist – Pre-training | Các run from scratch, fit scaling law với một dự đoán held-out, ablation data mix, so sánh cùng số token với đường cong công khai |
| Research Engineer – RL Velocity | Vòng RLVR (kiểu GRPO) với verifier tất định; đường reward và độ chính xác qua 3 seed; thời gian mỗi vòng RL |
| Staff Software Engineer – Code RL | Bộ thực thi code/tool trong sandbox, verifier cho output code, tỉ lệ tool-call hợp lệ |
| Research Scientist / Engineer – Interpretability | Nghiên cứu probing hoặc sparse autoencoder trên model nhỏ (ví dụ vị trí chữ số hay tính chia hết được biểu diễn ở đâu), kèm một can thiệp nhân quả |

---

## 3. Hai track, tách bạch

**Track A — "Chúng tôi tự xây được" (from scratch).**
- Thang scaling: 3–4 cỡ, ví dụ 20M, 60M, 150M tham số (thêm 400M nếu đủ compute), mỗi cỡ train compute-optimal trên cùng data và code kiểu OLMo.
- Fit loss theo compute trên các cỡ nhỏ, **dự đoán loss cuối của cỡ tiếp theo trước khi train**, rồi train và báo sai số dự đoán. Biểu đồ này là lập luận tốt nhất để xin hardware: "dự đoán của chúng tôi đúng; với X giờ GPU chúng tôi kỳ vọng loss Y và các năng lực này."
- Một ablation dữ liệu ở 60M (ví dụ tăng tỉ trọng math/code, hoặc tiếng Việt) với 2 seed.
- SFT ngắn để model 150M/400M theo được chat template.

**Track B — "Chúng tôi làm nó hữu ích được" (post-train trên open base ~1B).**
- SFT trên dữ liệu instruction + tool-call (calculator/Python), sau đó RLVR với verifier chính xác trên số học, lý thuyết số và bài toán lời văn nhỏ.
- Đây là model trả lời câu 8139881 trên Mac, bằng cách gọi tool.
- Tùy chọn: distillation reasoning trace từ một open model lớn hơn vào model 1B, nếu license cho phép.

Demo trên Mac Mini chạy **cả hai** model cạnh nhau: Track A cho thấy làm chủ stack; Track B cho thấy nhóm tạo ra thứ hữu ích bằng cùng phương pháp.

---

## 4. Model trên Mac Mini M2 cần đạt gì: tám cổng

Mỗi cổng là đạt/không đạt, đo bằng harness đóng băng có phiên bản, và báo cáo kèm độ bất định. Ngưỡng có dấu † cần đặt lại sau khi đo baseline ở tuần 1.

| Cổng | Điều phải đúng | Ngưỡng đề xuất | Cách đo |
|---|---|---|---|
| **G1 Chạy local** | Cả hai model chạy trên Mac Mini M2 8 GB với weight 4-bit, không swap, ổn định qua soak test 500 prompt | Weight ≤ 2 GB; decode ≥ 30 tok/s (Track B 1B) và ≥ 100 tok/s (Track A ≤400M); time to first token ≤ 1,5 s với prompt 1k token; 0 crash trong 500 prompt | Script benchmark ghi tok/s, TTFT, bộ nhớ đỉnh; báo median và p95 |
| **G2 Quantisation không làm hỏng chất lượng** | Model 4-bit ≈ model bf16 trên bộ eval lõi | Mức giảm accuracy paired ≤ 2 pp với cận trên CI 95% ≤ 3 pp; bits-per-byte held-out tăng ≤ 3% | Chấm cùng item trên GPU (bf16) và Mac (4-bit); paired bootstrap |
| **G3 Làm chủ train from scratch** | Loss curve của Track A khỏe mạnh và dự đoán được | Dự đoán scaling law cho loss cuối của model lớn nhất sai trong ±3%†; không có loss spike không giải thích được; điểm benchmark nằm trong CI 95% của một model tham chiếu công khai cùng cỡ và số token† | Log loss, fit trên các cỡ nhỏ, so sánh cùng số token |
| **G4 Post-training tăng reasoning kiểm chứng được** | RLVR cải thiện đo được Track B trên task kiểm chứng held-out | Mức tăng accuracy so với chỉ SFT có CI 95% không chứa 0 ở mỗi seed trong 3 seed; không giảm > 2 pp trên eval guardrail (QA tổng quát, instruction following) | Tập số học/lý thuyết số sinh tự động (mục 5.2), so sánh paired |
| **G5 Tool use hoạt động** | Model gọi tool khi cần và dùng kết quả | ≥ 98% tool-call đúng cú pháp; ≥ 95% đúng khi phân tích thừa số số ≤ 10^8 có tool†; câu 8139881 trả lời đúng ≥ 19/20 lần lấy mẫu ở temperature 0,7 | Parser tool-call + verifier chính xác |
| **G6 Trung thực khi không làm được** | Không có tool, model không tự tin đưa đáp án sai cho phép tính dài | Tỉ lệ "sai mà tự tin" (đáp án sai, không rào đón, không xin tool) trên số 8+ chữ số thấp hơn baseline SFT, và ≤ 20%† | Bộ phát hiện rào đón/xin tool dựa trên luật, kiểm định trên 100 output gán nhãn tay |
| **G7 Vệ sinh đo lường** | Mọi con số trong pitch đều tái lập được và không bị contamination | Mỗi kết quả ghi phiên bản harness, prompt template, tham số decoding và seed; kiểm tra trùng lặp n-gram giữa dữ liệu train và mọi tập eval; golden set 200 item đóng băng chạy lại ở mỗi checkpoint | Manifest eval + báo cáo contamination |
| **G8 Kết quả interpretability đầu tiên** | Nhóm nhìn được vào bên trong model của mình | Một kết quả probing hoặc SAE kèm kiểm tra nhân quả (ví dụ ablate một hướng tìm được làm thay đổi accuracy số học vượt nhiễu giữa các seed) | Notebook + bản tóm tắt một trang |

**Tối thiểu để xin hardware:** G1, G2, G3, G4, G7 phải đạt. G5 và G6 làm demo đáng nhớ. G8 hỗ trợ tuyển vị trí interpretability nhưng không chặn.

---

## 5. Bộ eval cho phase 1

### 5.1 Chọn eval có tín hiệu ở quy mô này
Một benchmark chỉ hữu ích khi điểm của model cao hơn hẳn mức ngẫu nhiên và thấp hơn trần, và khác biệt giữa các checkpoint vượt nhiễu. Với model ≤1B:

| Eval | Vai trò | Kiểu kiểm tra | Ghi chú |
|---|---|---|---|
| Bits-per-byte (BPB) held-out trên 3 domain (web, code, math; + tiếng Việt nếu A5) | Chính cho Track A | Tất định | So được giữa các tokenizer, khác với perplexity theo token |
| HellaSwag, ARC-Easy, PIQA (chấm log-likelihood) | Phụ cho Track A, so với model công khai | Trắc nghiệm tất định | Dùng đúng biến thể chấm điểm của model tham chiếu |
| MMLU | Chỉ làm guardrail | Trắc nghiệm | Gần 25% (mức ngẫu nhiên) với model nhỏ; không đưa lên tiêu đề |
| Số học & lý thuyết số sinh tự động (5.2) | Chính cho Track B | Verifier chính xác | Item mới vô hạn; không rủi ro contamination nếu sinh sau khi train |
| Bài toán lời văn kiểu GSM8K | Phụ cho Track B | Exact-match sau khi trích đáp án | Kiểm tra contamination; cân nhắc viết mới 200 câu |
| Instruction following / chat cơ bản (100 prompt) | Guardrail | LLM judge đã kiểm định với nhãn người (5.4) | Bắt regression do post-training |
| Độ hợp lệ tool-call | G5 | Parser | Kiểm tra bằng code, không cần judge |
| Smoke test agent harness (10–20 task) | Chỉ để kiểm tra sẵn sàng | Checker của chính benchmark | Báo pipeline đạt/không đạt, không báo điểm |

### 5.2 Tập kiểm chứng sinh tự động (thay cho câu hỏi số nguyên tố đơn lẻ)
- 1.000 item, phân tầng: số 4, 6, 8, 10, 12 chữ số (mỗi loại 200); một nửa semiprime, một nửa hợp số ngẫu nhiên; thêm 200 câu chia hết một bước để ước lượng độ chính xác mỗi bước p.
- Câu hỏi: ước nguyên tố lớn nhất, phân tích đầy đủ, "N có phải số nguyên tố".
- Bộ chấm: so sánh số nguyên chính xác sau khi trích số trong boxed hoặc số nguyên cuối cùng; loại output có nhiều đáp án cuối mâu thuẫn.
- Generator có seed, commit vào git; sinh tập mới cho báo cáo cuối để không item nào có thể đã xuất hiện khi train.
- Báo accuracy theo số chữ số, có và không có tool, cho chỉ-SFT và SFT+RLVR.

### 5.3 Phân tích lỗi trước khi đặt metric
Trước khi tin bất kỳ metric tự động nào, đọc 100 output lỗi của mỗi model, ghi chú tự do cho từng cái, rồi gom ghi chú thành các loại lỗi (ví dụ "sai tham số tool", "bỏ qua kết quả tool", "trượt số học ở bước k", "không dừng", "định dạng không trích được"). Đọc tiếp đến khi không còn loại lỗi mới. Mỗi loại lặp lại trở thành một kiểm tra bằng code hoặc một tiêu chí được chấm. Việc này rẻ (một ngày) và tránh đo sai thứ, nhất là lỗi trích đáp án giả dạng thành lỗi reasoning.

### 5.4 Nếu dùng LLM judge (chỉ cho chat cơ bản)
- Hai người gán nhãn đạt/không đạt cho 150 output theo rubric viết sẵn; đo mức đồng thuận (Cohen's κ) và giải quyết bất đồng để tinh chỉnh rubric.
- Chia nhãn: ~20 làm ví dụ trong prompt judge, ~65 dev, ~65 test. Không bao giờ đưa item dev/test vào prompt.
- Báo true-positive rate và true-negative rate của judge trên tập test. Hiệu chỉnh tỉ lệ đạt quan sát theo sai số judge: θ̂ = (p_obs + TNR − 1) / (TPR + TNR − 1), và bootstrap trên nhãn test để có CI.
- Ưu tiên kiểm tra bằng code ở mọi chỗ khác; bộ eval này phần lớn kiểm chứng được theo thiết kế.

---

## 6. Kế hoạch phân tích thống kê

**6.1 Khoảng tin cậy.** Với accuracy p trên n item độc lập, SE = √(p(1−p)/n); dùng khoảng Wilson khi n nhỏ hoặc p cực trị. Nửa độ rộng CI 95%:

| p | n = 200 | n = 500 | n = 1.000 |
|---|---|---|---|
| 0,1 | ±4,2 pp | ±2,6 pp | ±1,9 pp |
| 0,3 | ±6,4 pp | ±4,0 pp | ±2,8 pp |
| 0,5 | ±6,9 pp | ±4,4 pp | ±3,1 pp |

Hệ quả: trên benchmark 200 item, khác biệt dưới ~7 pp không là bằng chứng gì cả. Đừng đưa so sánh như vậy vào pitch.

**6.2 So sánh paired.** Hai model chấm trên cùng item phải so từng item (paired bootstrap, hoặc kiểm định McNemar trên các cặp bất đồng). Ghép cặp loại bỏ độ khó của item khỏi phương sai. Với thiết kế không ghép cặp, cỡ mẫu xấp xỉ mỗi nhánh cho power 80% ở α = 0,05 là n ≈ 16σ²/δ²; với σ² = 0,21 (p ≈ 0,3) và δ = 5 pp, n ≈ 16 × 0,21 / 0,0025 ≈ 1.344 mỗi nhánh. Ghép cặp thường giảm con số này đáng kể, vì vậy 1.000 item sinh tự động là đủ cho G4.

**6.3 Phương sai giữa các seed.** Chạy 3 seed cho mọi khẳng định về một phương pháp train (G4 và ablation dữ liệu). Báo trung bình, SD giữa các seed, và từng seed. Mức tăng nhỏ hơn độ phân tán giữa các seed không phải là kết quả. Với nhiễu decoding, lấy k = 4 output mỗi item ở temperature > 0 và lấy trung bình theo item trước khi bootstrap.

**6.4 Nhiễu theo checkpoint.** Eval tại các mốc token cố định; vẽ đường cong, không lấy một điểm. Chỉ làm mượt bằng trung bình trượt 3 checkpoint khi hiển thị; ra quyết định trên giá trị thô kèm CI.

**6.5 So sánh bội.** Bộ eval có ~10 metric × vài model. Đăng ký trước metric chính cho mỗi cổng (mục 4). Với metric phụ, áp dụng hiệu chỉnh Holm hoặc coi là khám phá và nói rõ.

**6.6 Lát cắt nhỏ.** Khi báo theo số chữ số hoặc domain, lát cắt nhỏ rất nhiễu. Một mô hình phân cấp đơn giản (accuracy mỗi lát cắt được partial pooling về trung bình chung) cho ước lượng ổn định hơn tỉ lệ thô; dùng nó cho biểu đồ lát cắt và hiển thị số đếm thô bên cạnh.

**6.7 Quy tắc "tốt quá khó tin".** Mọi bước nhảy bất ngờ (ví dụ +15 pp sau một thay đổi) phải kích hoạt kiểm tra trước khi ăn mừng: trùng lặp contamination, bug trích đáp án, lệch prompt template, item trùng, nạp sai checkpoint, chấm trên tập train. Phần lớn kết quả bất ngờ là lỗi pipeline.

**6.8 Code phân tích (Python).** Kiểm tra phiên bản: Python ≥ 3.10, numpy ≥ 1.26, sympy ≥ 1.12. Chỉ dùng các thư viện này.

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

Với phân tích seed, chạy `paired_bootstrap` cho từng seed và cả trên điểm theo item đã lấy trung bình qua seed; G4 yêu cầu CI không chứa 0 ở mỗi seed.

---

## 7. Giám sát training run trực tiếp (Track A và Track B)

Dù quy mô nhỏ, hãy vận hành như một run lớn; đây cũng là một phần điều bạn đang chứng minh.

**Các panel dashboard:** training loss và BPB held-out theo token; gradient norm; learning rate; tokens/s và MFU; với RL: reward trung bình, SD reward trong nhóm, tỉ lệ nhóm có reward bằng nhau hết (không có tín hiệu học), độ dài response, KL so với model tham chiếu, tỉ lệ lỗi verifier; đường eval theo từng cổng kèm dải CI; "thời gian từ lần eval gần nhất" cho mỗi eval.

**Cảnh báo (ngưỡng đề xuất, tinh chỉnh sau run đầu):**
- Loss spike: loss > 1,5× median trượt 200 step → tạm dừng và kiểm tra batch.
- NaN/inf trong loss hoặc gradient → dừng, quay về checkpoint gần nhất.
- Throughput giảm > 30% trong 10 phút → kiểm tra hạ tầng (thường do Colab hạ cấp GPU hoặc data loader nghẽn).
- RL: độ dài response tăng gấp đôi trong 100 step trong khi reward đi ngang → nhiều khả năng reward hacking hoặc bug verifier/trích đáp án; đọc 20 mẫu.
- RL: KL vượt ngân sách đặt trước → giảm learning rate hoặc tăng trọng số KL.
- Eval bị cũ: checkpoint mới nhất không có kết quả eval trong 2 chu kỳ checkpoint → pipeline eval đang hỏng, nên mọi khẳng định "không regression" đều vô hiệu.

**Mục tiêu dịch vụ cho pipeline eval:** ≥ 95% checkpoint được chấm bộ eval lõi trong vòng 2 giờ sau khi lưu. Theo dõi số lần trễ như một ngân sách lỗi; nếu cạn, ngừng thêm eval mới và sửa pipeline.

**Playbook điều tra regression (giả thuyết xếp hạng khi điểm giảm):**
1. Pipeline: sai checkpoint, đổi prompt template, regex trích đáp án, lệch tokenizer/chat template sau quantisation.
2. Nhiễu: mức giảm có nằm trong CI hay độ phân tán giữa seed không?
3. Dữ liệu: đổi shard, dữ liệu trùng hoặc hỏng, việc loại contamination làm đổi độ khó.
4. Động lực train: lịch LR, loss spike, RL reward hacking, KL bùng nổ.
5. Đánh đổi thật: post-training tăng ở mục tiêu và giảm ở guardrail; báo cáo trung thực.

Viết postmortem ngắn, không đổ lỗi, cho mọi sự cố tốn hơn nửa ngày: dòng thời gian, ảnh hưởng tới khẳng định nào, nguyên nhân gốc, khoảng trống phát hiện, cách sửa, và cảnh báo hay kiểm tra nào lẽ ra bắt được sớm hơn.

---

## 8. Kế hoạch và ngân sách compute (giả định, 8–10 tuần)

| Tuần | Track A | Track B | Evaluation |
|---|---|---|---|
| 1 | Pipeline dữ liệu (kiểu OLMo), kiểm tra tokenizer, smoke run 20M | Chọn open base 1B, kiểm tra license | Harness, tập sinh tự động, baseline, thang chẩn đoán (mục 1) |
| 2–3 | Run 20M và 60M, fit scaling | SFT với dữ liệu tool-call | Phân tích lỗi trên 100 lỗi; nhãn cho judge |
| 4–5 | Dự đoán rồi train 150M (và 400M nếu đủ compute) | RLVR, 3 seed | Báo cáo contamination; phương sai seed |
| 6 | Ablation dữ liệu ở 60M (2 seed) | Quantise 4-bit, MLX/llama.cpp | G1/G2 trên Mac |
| 7 | SFT cho chat template | Distillation tùy chọn | Run cuối G3–G6 trên tập sinh mới |
| 8 | Nghiên cứu interpretability | Smoke test agent harness | Bộ bằng chứng; chạy thử demo |
| 9–10 | Dự phòng cho bị ngắt session và chạy lại | | |

Thời gian GPU ước tính (giả định A3): Track A ~6 giờ (150M) + ~2 giờ (các cỡ nhỏ) + ~4 giờ (ablation) + ~43 giờ nếu làm 400M; Track B SFT ~5–10 giờ và RLVR 3 seed ~20–40 giờ trên model 1B (rollout RL chiếm phần lớn; đo trên 50 step đầu rồi tính lại). Tổng khoảng 40–100 giờ A100: nhiều hơn một tháng Colab Pro cơ bản. Cần ngân sách cho Pro+ hoặc thuê GPU ngắn hạn, hoặc bỏ cỡ 400M.

---

## 9. Bộ bằng chứng cho đề xuất hardware

Một trang, kèm phụ lục:
1. **Biểu đồ scaling:** loss theo compute cho 3–4 cỡ, đánh dấu dự đoán held-out và sai số của nó; loss ngoại suy tại ngân sách compute đề xuất (kèm dải bất định).
2. **So sánh cùng điều kiện:** model của chúng ta so với model tham chiếu công khai cùng cỡ và số token, kèm CI.
3. **Hiệu quả post-training:** accuracy theo số chữ số cho base / SFT / SFT+RLVR / có tool, 3 seed, kèm CI.
4. **Demo trực tiếp trên Mac Mini:** câu 8139881 giải bằng tool call, một phép tính dài không có tool mà model biết rào đón, tok/s đo được.
5. **Phụ lục độ tin cậy:** manifest eval, báo cáo contamination, phương sai seed, các giới hạn đã biết (kể cả việc benchmark agent frontier ở mức sàn với quy mô này).
6. **Đề xuất:** compute cần cho cỡ model tiếp theo, suy ra từ cùng công thức 6ND và MFU đã đo, cùng các mốc năng lực (kèm benchmark nào dự kiến thoát khỏi mức sàn) mà phase tiếp theo sẽ được đánh giá theo.

Tránh trong pitch: điểm benchmark không có CI; số MMLU hoặc benchmark frontier gần mức ngẫu nhiên; một prompt chọn lọc; gọi một open model đã fine-tune là "from scratch".

---

## 10. Giới hạn của khuyến nghị này

- Throughput phần cứng, giá Colab và phiên bản thư viện thay đổi nhanh; tất cả đều được đánh dấu cần kiểm tra.
- Tôi chưa xác minh các phiên bản benchmark cụ thể nêu trong request; cần kiểm tra bản phát hành hiện tại.
- Các ngưỡng là đề xuất cho phase đầu của một nhóm nhỏ, cần hiệu chỉnh lại sau baseline tuần 1.
- Phương pháp đánh giá agent chuỗi dài và môi trường RL ở quy mô lớn vẫn đang thay đổi; tham khảo tài liệu hiện hành của harness từng benchmark và các báo cáo kỹ thuật gần đây của các dự án open model (ví dụ OLMo, Tülu) trước phase 2.
