# Google Colab giá 9,99 USD cho Phase 1: Mua được gì, không làm được gì, và ngân sách compute nên chạy

> **Cập nhật sau review 01.** Track A được thiết kế lại (S1–S5, quét LR, đo nhiễu seed, đăng ký trước S5): kịch bản cơ sở **101,0 giờ A100 thực dùng**, **186 USD với Pro / 164 USD với Pro+**, vẫn dưới trần 250 USD. FLOPs giờ tính cả attention (`vifm.budget.cost_model.flops_per_token`). Hai con số tiêu đề đều đúng: "145–165 USD" = chỉ compute trên Pro+/Pro (bản 1); "~185–195 USD" = kế hoạch chính thức gồm cả thuê VM. Xem [`ERRATA.md`](ERRATA.md).

**Đối tượng đọc:** đội sáng lập, và người phê duyệt hardware cho giai đoạn sau.
**Câu hỏi:** "Nếu dùng Google Colab? 9,99 USD?" Câu hỏi này nối tiếp kế hoạch phase 1 trước đó (chứng minh đội có thể xây và scale model, demo trên Mac Mini M2), với ba điều đội đã chốt: **Mac Mini M2 RAM 8 GB, có tiếng Việt, giữ Omni (đa phương thức).**

**Trả lời ngắn.**
1. **9,99 USD (một tháng Colab Pro, 100 compute unit) tương đương khoảng 8 giờ A100.** Với hiệu suất giả định, đủ để train **một** model 150M tham số tối ưu compute đúng một lần, hoặc để hiệu chỉnh chi phí và chạy các nấc nhỏ của thang scaling. Con số này chỉ bằng khoảng **6% khối lượng phase 1 kịch bản base** bên dưới.
2. **Tiền không phải ràng buộc chính; hạn mức hằng tháng và độ ổn định của session mới là ràng buộc.** Toàn bộ kế hoạch base (tiếng Việt + Omni + RLVR) tốn khoảng **145–165 USD compute** theo giá Colab. Nếu chỉ dùng một gói 9,99 USD mỗi tháng thì mất **khoảng 16 tháng**; kế hoạch chỉ có 10 tuần.
3. **Khuyến nghị:** bắt đầu bằng **Colab Pro 9,99 USD cho một tháng hiệu chỉnh**, sau đó chuyển sang **Colab Pro+ (trước đây 49,99 USD cho 500 unit, có background execution)** khoảng ba tháng, và chỉ thuê GPU theo giờ cho những job cần hơn ~20 giờ liên tục. Đặt **trần cứng compute phase 1 là 250 USD** (kế hoạch base cộng dự phòng). Tiền compute dự kiến: khoảng **185–195 USD** (160 USD gói thuê bao cộng 25–35 USD thuê VM), cộng khoảng 10 USD/tháng lưu trữ. Con số này rất nhỏ so với một tuần thời gian của đội bị mất vì tiến độ chậm.
4. **Đừng để Colab định hình yêu cầu hardware.** Colab có giá tốt cho thí nghiệm một GPU nhưng là một "hợp đồng công suất" kém: không đảm bảo GPU, không multi-GPU, session bị ngắt. Yêu cầu cho phase 2 nên viết bằng FLOP, GPU-giờ và USD, tính từ số liệu đo được ở phase 1 (Mục 9).

Mọi giá, tốc độ tiêu hao compute unit, giới hạn session và thông số phần cứng dưới đây là **giả định từ thông tin công khai trong quá khứ, không phải báo giá hiện tại**. Mục 1 liệt kê chính xác cần kiểm tra gì và ở đâu.

---

## 1. Giả định và việc cần xác minh

| # | Giả định (dùng trong mọi con số) | Giá trị dùng | Cách xác minh |
|---|---|---|---|
| A1 | Giá và hạn mức Colab Pro | 9,99 USD/tháng cho 100 compute unit (CU) → 0,0999 USD/CU | Trang "Choose a plan" của Colab, từ tài khoản Việt Nam: giá địa phương, VAT và tỷ giá thẻ có thể khác giá Mỹ |
| A2 | Colab Pro+ | 49,99 USD/tháng cho 500 CU, thêm background execution | Cùng trang; kiểm tra Pro+ có bán ở Việt Nam không |
| A3 | Gói pay-as-you-go | 9,99 USD/100 CU, 49,99 USD/500 CU | Cùng trang |
| A4 | Hạn dùng CU | Unit hết hạn sau khoảng 90 ngày; unit của gói có thể không cộng dồn vô hạn | FAQ của Colab |
| A5 | CU tiêu hao mỗi giờ | T4 ≈ 1,8, L4 ≈ 4,8, A100 ≈ 12 CU/giờ | Bảng resource trong notebook đang chạy hiển thị tốc độ hiện tại cho từng runtime. Tốc độ đã thay đổi theo thời gian; ghi lại hằng tuần |
| A6 | FLOP/s đỉnh dense (data sheet) | T4 65 T (fp16), L4 121 T (bf16), A100 312 T (bf16) | Data sheet của NVIDIA |
| A7 | Model FLOPs utilisation (MFU) | T4 25%, L4 35%, A100 40% | Đo tokens/s trên 500 bước đầu; MFU = 6·N·tokens/s ÷ đỉnh |
| A8 | Goodput (tỷ lệ thời gian GPU trả tiền trở thành tiến độ train được giữ lại) | 0,75 trên Pro, 0,85 trên Pro+, 0,95 trên VM thuê | Ghi log mọi session: bắt đầu, kết thúc, checkpoint cuối, lý do dừng |
| A9 | Đệm chạy lại / thí nghiệm thất bại | +15% cho mọi job | Thay bằng tỷ lệ đo được sau tháng 1 |
| A10 | Compute train | 6 × số tham số × số token (quy tắc kinh nghiệm cho transformer dense) | Xấp xỉ chuẩn; attention và encoder đa phương thức cộng thêm một chút |
| A11 | Chi phí đội | Không có trong yêu cầu. Chỉ dùng định tính: một tuần công kỹ sư đáng giá hơn nhiều so với 40 USD | Đưa chi phí tháng thực tế (đầy đủ) vào model |

Không giả định H100 có trên Colab hay mức CU của nó; nếu menu runtime có H100, hãy đo tokens/s và CU/giờ rồi thêm làm loại GPU thứ tư.

---

## 2. 9,99 USD mua được gì

Công thức driver (theo loại GPU):

- Số giờ trả tiền cho 100 CU = 100 ÷ CU mỗi giờ
- FLOP hữu ích mỗi giờ = đỉnh × MFU × 3.600 × goodput
- FLOP hữu ích cho 9,99 USD = FLOP hữu ích mỗi giờ × số giờ trả tiền

| GPU | Số giờ cho 100 CU | USD/GPU-giờ hiệu dụng | FLOP hữu ích cho 9,99 USD (goodput 0,75) | Tương đương |
|---|---|---|---|---|
| T4 | 55,6 | 0,18 | 2,4 × 10^18 | Debug, xử lý tokenizer, eval nhỏ; chỉ fp16, 16 GB |
| L4 | 20,8 | 0,48 | 2,4 × 10^18 | SFT model nhỏ, quét eval, QLoRA 4-bit trên 1B |
| A100 | 8,3 | 1,20 | 2,8 × 10^18 | Các lần train tính giờ |

Cách đọc bảng:
- Tính theo mỗi đô la, ba loại GPU chênh nhau chỉ khoảng 20%, nên **chọn GPU theo thời gian thực và bộ nhớ, không theo giá**. Dùng T4/L4 cho code còn lỗi, chỉ dùng A100 cho những lần chạy đã debug xong.
- **2,8 × 10^18 FLOP hữu ích ≈ một model 150M tham số trên 3B token** (6 × 1,5×10^8 × 3×10^9 = 2,7 × 10^18). Đây là câu hữu ích nhất cho đội: một tháng Pro = một nấc của thang, một lần, không chạy lại.
- Mac Mini không tốn thêm gì đáng kể cho mỗi token. Với giả định ~30 W khi tải và ~80 tokens/s cho model 1B 4-bit, một triệu token mất khoảng 3,5 giờ và ~0,1 kWh, tức vài cent. Chi phí inference không phải vấn đề của phase 1; compute train mới là vấn đề.

---

## 3. Model compute theo driver cho phase 1 (đã gồm tiếng Việt + Omni)

### 3.1 Sổ khối lượng công việc

Giờ A100 hữu ích, trước goodput và đệm. Các job tính theo FLOP dùng 6·N·D với 312 TFLOP/s × 40% MFU = 4,49 × 10^17 FLOP mỗi giờ. RL, SFT, adapter và eval được ước tính theo giờ vì rollout và nạp dữ liệu chiếm phần lớn; thay bằng giá trị đo được sau 50 bước đầu của từng job.

| Job | Lean | Base | Stretch | Driver |
|---|---|---|---|---|
| Track A: smoke run + nấc 20M (0,4B token) và 60M (1,2B token) | 2,1 | 3,1 | 4,1 | 6ND + giờ debug |
| Track A: 150M × 3B token (nấc được dự đoán) | 6,0 | 6,0 | 6,0 | 6ND |
| Track A: 400M × 8B token | 0 | 0 | 42,7 | 6ND |
| Track A: ablation tỷ lệ tiếng Việt ở 60M | 1,9 (2 run) | 3,8 (2 nhánh × 2 seed) | 3,8 | 6ND |
| Track B: continued pretraining tiếng Việt cho base ~1B | 6,7 (0,5B token) | 13,4 (1B token) | 26,7 (2B token) | 6ND |
| Track B: SFT gồm tool call, tiếng Việt + tiếng Anh | 4 | 7 | 10 | đo sau |
| Track B: RLVR, 3 seed | 15 | 30 | 45 | rollout chiếm phần lớn |
| Omni: adapter thị giác (image encoder đóng băng + projector) | 4 | 8 | 16 | token qua LM 1B |
| Omni: adapter giọng nói (audio encoder đóng băng + projector, ASR tiếng Việt) | 4 | 8 | 16 | số giờ audio |
| Eval trên GPU (tham chiếu bf16, quét checkpoint) | 6 | 10 | 15 | số item × checkpoint |
| **Tổng giờ A100 hữu ích** | **49,7** | **89,3** | **185,3** | |

### 3.2 Từ giờ hữu ích sang tiền và lịch

Giờ trả tiền = hữu ích ÷ goodput × 1,15; CU = giờ trả tiền × 12; USD = CU × 0,0999.

| Kịch bản | Giờ A100 trả tiền (Pro, g = 0,75) | CU | USD | Số tháng nếu chỉ dùng Pro (100 CU/tháng) | Giờ A100 trả tiền (Pro+, g = 0,85) | USD trên Pro+ | Số tháng trên Pro+ (500 CU/tháng) |
|---|---|---|---|---|---|---|---|
| Lean | 76 | 914 | 91 | 9,1 | 67 | 81 | 1,6 |
| Base | 137 | 1.643 | 164 | 16,4 | 121 | 145 | 2,9 |
| Stretch | 284 | 3.411 | 341 | 34,1 | 251 | 301 | 6,0 |

Để so sánh, kế hoạch base trên một VM A100 thuê với giá giả định 1,50–2,00 USD/giờ và goodput 0,95 tốn 162–216 USD: tiền gần như bằng nhau, nhưng có ổ đĩa bền và không bị ngắt kết nối cưỡng bức.

**Yếu tố thay đổi kết quả nhiều nhất** (độ nhạy xếp hạng, kế hoạch base):

| Driver | Thay đổi | Tác động lên chi phí base |
|---|---|---|
| Giờ RLVR | 30 → 45 giờ | +28 USD (giá Pro) |
| Goodput | 0,75 → 0,60 | +25% (164 → 205 USD) |
| MFU | 40% → 30% cho các job tính theo FLOP | +15 USD (chỉ ~24 trong 89 giờ là job tính theo FLOP) |
| Fertility của tokenizer tiếng Việt | +30% token mỗi từ cho cùng văn bản | +30% compute CPT và ablation (~10 USD) và +30% độ trễ trên Mac mỗi từ |
| Phạm vi Omni | adapter → pretraining đa phương thức native | vượt ngân sách phase 1; trở thành một dòng của phase 2 |
| Mức CU của A100 | 12 → 15 CU/giờ | +25% cho mọi việc trên A100 |

Model chi phí bị chi phối bởi **goodput và giờ RL**, không phải giá mỗi unit. Hãy dồn công sức vào checkpoint và đo sớm chi phí mỗi vòng RL.

---

## 4. Gói Colab so với các phương án khác: điều khoản và điểm hòa vốn

### 4.1 So sánh điều khoản

| Điều khoản | Colab Free | Colab Pro (9,99 USD) | Colab Pro+ (49,99 USD) | Pay-as-you-go | VM GPU thuê (marketplace theo giờ hoặc cloud) |
|---|---|---|---|---|---|
| Compute bao gồm | không đảm bảo | 100 CU/tháng | 500 CU/tháng | phần đã mua | phần đã thuê |
| Giá mỗi CU | — | ~0,10 USD | ~0,10 USD | ~0,10 USD | không áp dụng (USD/GPU-giờ, giả định 1,5–2,0 cho A100) |
| Đảm bảo GPU | không | không | không (ưu tiên) | không | có, trong thời gian thuê |
| Background execution (đóng trình duyệt) | không | không | có | không | có |
| Session dài nhất | ngắn | có giới hạn (kiểm tra) | dài hơn (kiểm tra) | theo gói | không giới hạn |
| Multi-GPU | không | không | không | không | có (giá cao hơn) |
| Ổ đĩa bền | không | không | không | không | có |
| Chi phí thoát | không | hủy theo tháng | hủy theo tháng | unit hết hạn ~90 ngày | tắt VM, trả phí lưu trữ |

### 4.2 Điểm hòa vốn

**Pro so với pay-as-you-go.** Cùng giá mỗi unit, và Pro có thêm bộ nhớ cao hơn và ưu tiên. Nếu dùng ít nhất 100 CU trong tháng, Pro tốt hơn hoặc bằng. Nếu dùng rải rác, pay-as-you-go tránh trả tiền cho tháng nhàn rỗi.

**Pro+ so với Pro cộng mua thêm.** 500 CU tốn 49,99 USD trên Pro+ so với 9,99 + 4 × 9,99 = 49,95 USD trên Pro cộng gói: giá mỗi unit như nhau. **Pro+ chỉ đáng mua vì background execution và session dài hơn**, tức là vì goodput. Quy tắc: mua Pro+ cho tháng nào dự kiến dùng ≥ 500 CU **và** có ít nhất một job chạy không người trông quá ~3 giờ. Với giả định goodput tăng từ 0,75 lên 0,85, kế hoạch base tiết kiệm 19 USD compute, và tiết kiệm nhiều hơn về lịch và các lần chạy qua đêm.

**A100 trên Colab so với A100 thuê.** Chi phí mỗi giờ hữu ích = giá mỗi giờ trả tiền ÷ goodput.
- Colab: 1,20 ÷ 0,75 = **1,60 USD mỗi giờ A100 hữu ích**.
- Thuê: r ÷ 0,95. Hòa vốn khi r = 1,60 × 0,95 = **1,52 USD/giờ**.
- Nếu thuê được A100 dưới ~1,50 USD/giờ (kiểm tra báo giá marketplace hiện tại), thuê rẻ hơn ngay cả trước khi tính thời gian kỹ sư. Trên mức đó, Colab rẻ hơn về tiền mặt, nhưng thuê vẫn tốt hơn cho job dài liên tục.

**Quy tắc độ dài job (quy tắc thực tế).** Dùng VM thuê cho mọi job có thời gian thực dự kiến vượt ~20 giờ trên một GPU: trong kế hoạch base đó là continued pretraining tiếng Việt 1B (13–27 giờ hữu ích) và, trong stretch, lần chạy 400M (43 giờ). Mọi thứ khác vừa với Colab.

**Cam kết.** Không trả trước thuê dài hạn hoặc reserved capacity ở phase 1. Cam kết chỉ có lợi nếu mức sử dụng dự kiến của phần công suất cam kết vượt tỷ lệ giá cam kết ÷ giá on-demand; với chương trình nghiên cứu 10 tuần có nhu cầu bất định ±2 lần, không thể vượt qua phép thử này một cách chắc chắn. Xem lại ở phase 2, khi đã có baseline hằng tháng.

### 4.3 Chi phí ẩn lớn hơn 9,99 USD

| Hạng mục | Vì sao quan trọng | Ước tính (giả định) | Hành động |
|---|---|---|---|
| Lưu trữ checkpoint | Checkpoint train đầy đủ của model 1B kèm trạng thái Adam ~16 byte/tham số ≈ 16 GB; chỉ trọng số bf16 ≈ 2 GB | Giữ 3 bản đầy đủ + lịch sử chỉ trọng số: ~60–100 GB → gói Google One 2 TB (trước đây 9,99 USD/tháng) hoặc bucket cloud (kiểm tra giá mỗi GB) | Lập dòng ngân sách lưu trữ; tự động xóa trạng thái optimizer cũ |
| Chuẩn bị dữ liệu | Sao chép hàng chục GB từ Drive vào mỗi session mới tốn 10–30 phút GPU trả tiền | 5–10% giờ GPU nếu làm thô | Chia shard và tokenize trước; stream từ bucket; giữ shard trên VM cho job dài |
| Thời gian kỹ sư khi mất kết nối | Mỗi lần dừng cưỡng bức tốn thời gian khởi động lại cộng tiến độ kể từ checkpoint cuối | Với chu kỳ checkpoint 20 phút, mất ~10 phút GPU cộng ~15 phút công người mỗi lần dừng | Theo dõi số lần ngắt mỗi ngày; đổi gói nếu > 1 lần/ngày |
| Thanh toán tại Việt Nam | Thẻ, VAT và tỷ giá cho tài khoản Việt Nam | Kiểm tra hóa đơn đầu tiên | Ghi chi phí thực tế bằng VND mỗi CU vào sổ |

---

## 5. Omni và tiếng Việt có vừa ngân sách này và Mac 8 GB không?

### 5.1 Phạm vi vừa với phase 1

Giữ Omni, nhưng ở dạng **adapter trên model văn bản**, không phải pretraining đa phương thức native:
- Thị giác: image encoder pretrained đóng băng + projector nhỏ vào language model ~1B, train trên chú thích ảnh tiếng Việt và tiếng Anh và QA biểu đồ/ảnh chụp màn hình.
- Giọng nói: speech encoder pretrained đóng băng + projector, train trên cặp giọng nói–văn bản tiếng Việt (có các bộ dữ liệu giọng nói tiếng Việt công khai; kiểm tra license từng bộ trước khi dùng).
- Đầu ra vẫn là văn bản. Đầu ra giọng nói (text-to-speech) để phase 2.

Giới hạn Omni ở **~20% compute phase 1** (16 trên 89 giờ hữu ích ở base). Nếu các gate văn bản trễ, Omni là dòng bị cắt đầu tiên, vì luận điểm xin hardware dựa trên bằng chứng scaling và post-training, không dựa trên số lượng modality.

### 5.2 Ngân sách bộ nhớ trên Mac Mini M2 8 GB (ước tính; đo bộ nhớ đỉnh)

| Thành phần | Kích thước xấp xỉ |
|---|---|
| macOS + ứng dụng demo | ~3,0 GB (giả định) |
| LM 1B, trọng số 4-bit | ~0,6–0,7 GB |
| Image encoder (~0,1–0,4B tham số, fp16) | ~0,2–0,8 GB |
| Speech encoder (~0,1B tham số, fp16) | ~0,2 GB |
| KV cache, context 4k (tùy số layer/head) | ~0,1–0,5 GB |
| **Tổng** | **~4,1–5,2 GB**, dưới 8 GB và còn dư |

Model đa phương thức 3B ở 4-bit cộng encoder sẽ sát giới hạn 8 GB và có nguy cơ swap khi demo; giữ demo Omni trên model ~1B.

### 5.3 Tiếng Việt như một driver chi phí

Đo **fertility của tokenizer**: số token trên 1.000 từ tiếng Việt trên một mẫu giữ riêng, cho từng tokenizer ứng viên. Compute train mỗi từ, độ trễ trên Mac mỗi từ và mức dùng context đều tỷ lệ với nó. Nếu tokenizer thiên về tiếng Anh sinh ra nhiều hơn ~1,3 lần token so với tokenizer được mở rộng cho tiếng Việt, mọi job tiếng Việt tốn thêm ~30%. Một nghiên cứu tokenizer trong một ngày là việc tiếng Việt có lợi suất cao nhất trong phase 1.

### 5.4 Gate bổ sung (thêm vào tám gate trước)

| Gate | Điều phải đúng | Ngưỡng đề xuất |
|---|---|---|
| G9 Omni chạy trên Mac | QA ảnh và chép lời giọng nói tiếng Việt chạy cục bộ trong một ứng dụng | Bộ nhớ đỉnh ≤ 6 GB; trả lời ảnh ≤ 5 giây; word error rate tiếng Việt tốt hơn baseline encoder đóng băng, có CI 95% trên tập giữ riêng† |
| G10 Tiếng Việt là thật | Năng lực tiếng Việt cải thiện nhờ continued pretraining mà không làm hỏng tiếng Anh | Bits-per-byte tiếng Việt trên tập giữ riêng cải thiện; guardrail tiếng Anh giảm ≤ 2 điểm % |
| G11 Kỷ luật chi phí | Đội biết đơn giá của mình | Báo cáo hằng tháng chi phí mỗi giờ A100 hữu ích, goodput và CU mỗi thí nghiệm; compute phase 1 nằm trong trần 250 USD |

† Đặt tương đối so với baseline đo trong tháng 1.

---

## 6. Plan of record khuyến nghị (kế hoạch công suất theo tháng)

| Tháng | Gói | CU có | Việc chính | Quyết định cuối tháng |
|---|---|---|---|---|
| 1 | Colab Pro, 9,99 USD | 100 | Hiệu chỉnh: CU/giờ mỗi GPU, tokens/s, MFU, goodput, tần suất ngắt; nghiên cứu fertility tokenizer; nấc 20M/60M; harness eval; thang chẩn đoán | Cập nhật mọi giả định ở Mục 1. Nếu goodput < 0,7 hoặc > 1 lần ngắt/ngày, chuyển Pro+ |
| 2 | Pro+ 49,99 USD (+ VM thuê cho CPT 1B) | 500 + ~20 giờ thuê | Nấc 150M được dự đoán; ablation tiếng Việt; SFT; bắt đầu RLVR | Dự đoán scaling có đúng trong ±3% không? |
| 3 | Pro+ 49,99 USD | 500 | RLVR 3 seed; adapter Omni; lượng tử hóa 4-bit; test trên Mac G1/G2/G9 | G4 và G10 có đạt không? Nếu không, cắt Omni trước |
| 4 | Pro+ 49,99 USD hoặc Pro 9,99 USD, theo nhu cầu đo được | 100–500 | Eval cuối trên tập sinh mới; bộ bằng chứng; nghiên cứu interpretability | Viết yêu cầu phase 2 |

Dự báo tiền (base): 9,99 + 3 × 49,99 = **160 USD** cho 1.600 CU, cộng ~25–35 USD thuê VM cho job CPT dài (16 giờ trả tiền ở 1,50–2,00 USD) = **~185–195 USD**. Lưu trữ (~10 USD/tháng) lập ngân sách riêng. **Trần compute: 250 USD.** Phương án lean: Pro + 2 tháng Pro+ = 110 USD cho 1.100 CU.

**Quy tắc cắt lỗ.**
- Job nào vượt ước tính > 50% thì tạm dừng và ước tính lại trước khi tiêu thêm CU.
- Nếu chi tiêu lũy kế chạm 60% trần trước khi đánh giá gate dự đoán 150M (G3), dừng việc Omni và RLVR mới cho đến khi đọc được G3.

---

## 7. Gói ngân sách hằng tháng và variance bridge

### 7.1 Sổ ghi (mỗi session một dòng; ở quy mô này bảng tính là đủ)

Cột: ngày, người chạy, mã job, git commit, loại GPU, số dư CU trước và sau, CU/giờ hiển thị trên bảng, giờ bắt đầu, giờ kết thúc, bước checkpoint cuối, số token đã xử lý, lý do dừng (xong / mất kết nối / OOM / bug / thủ công), và ghi chú. Từ sổ này tính hằng tuần: CU đã dùng, giờ GPU trả tiền theo loại, goodput, tokens/s, MFU, và CU mỗi job so với ước tính.

### 7.2 Variance bridge (ngân sách linh hoạt)

Đo đầu ra bằng **giờ A100 hữu ích của tiến độ được giữ lại** (khối lượng), đầu vào bằng giờ GPU trả tiền, và "giá" bằng CU mỗi giờ.

- Ngân sách tĩnh = khối lượng ngân sách ÷ goodput ngân sách × CU/giờ ngân sách × USD/CU
- Ngân sách linh hoạt = khối lượng thực tế ÷ goodput ngân sách × CU/giờ ngân sách × USD/CU
- Chênh lệch khối lượng = linh hoạt − tĩnh (làm ít hoặc nhiều hơn kế hoạch)
- Chênh lệch hiệu suất = (giờ trả tiền thực tế − khối lượng thực tế ÷ goodput ngân sách) × CU/giờ ngân sách × USD/CU
- Chênh lệch đơn giá = (CU/giờ thực tế − CU/giờ ngân sách) × giờ trả tiền thực tế × USD/CU
- Kiểm tra: linh hoạt + hiệu suất + đơn giá = thực tế

**Tháng minh họa (số giả định):** ngân sách 40 giờ hữu ích với goodput 0,75 và 12 CU/giờ; thực tế 32 giờ hữu ích từ 52 giờ trả tiền ở 12,5 CU/giờ.

| Dòng | USD | CU |
|---|---|---|
| Ngân sách tĩnh (40 ÷ 0,75 × 12) | 63,94 | 640 |
| Chênh lệch khối lượng (ít hơn 8 giờ hữu ích) | −12,79 (có lợi về tiền, nhưng trễ tiến độ 20%) | −128 |
| Ngân sách linh hoạt | 51,15 | 512 |
| Chênh lệch hiệu suất (52 giờ trả tiền so với 42,7 cho phép) | +11,19 bất lợi | +112 |
| Chênh lệch đơn giá (12,5 so với 12 CU/giờ) | +2,60 bất lợi | +26 |
| **Thực tế** | **64,94** | **650** |

Dòng tiêu đề "vượt ngân sách 1 USD" che mất hai sự thật quan trọng: đội làm ít hơn 20% khối lượng và goodput rơi từ 0,75 xuống 0,62. Luôn báo cáo cả ba chênh lệch, cộng khối lượng đã làm so với kế hoạch.

### 7.3 Dự báo mỗi tháng

- Dự báo CU tháng sau = Σ (giờ hữu ích kế hoạch mỗi job × hệ số lạc quan) ÷ goodput đo được × CU/giờ đo được.
- **Hệ số lạc quan:** trung vị tỷ lệ giờ thực tế so với giờ ước tính trên các job đã xong (bắt đầu ở 1,3 cho đến khi có dữ liệu). Kỹ sư tự ước tính lần chạy của mình thường neo vào kịch bản tốt nhất.
- Theo dõi độ chính xác: sai số phần trăm tuyệt đối của dự báo CU hằng tháng, và so với benchmark naive ("tháng sau = thực tế tháng này"). Nếu dự báo bottom-up không tốt hơn naive sau hai tháng, hãy đơn giản hóa nó.
- Đối chiếu ước tính job bottom-up với trần top-down mỗi tháng; khi lệch nhau, thay đổi phạm vi, không thay đổi trần.

### 7.4 Danh sách kiểm soát

- [ ] Mọi con số trong model chi phí được gắn nhãn "đo được" hoặc "giả định", kèm ngày đo.
- [ ] CU/giờ mỗi loại GPU được đọc lại hằng tuần từ bảng resource.
- [ ] Mỗi job có mã, ước tính trước khi chạy và số thực tế sau khi chạy.
- [ ] Chu kỳ checkpoint ≤ 20 phút trên Colab; test resume mỗi tuần một lần.
- [ ] Trạng thái optimizer cũ được xóa tự động; rà soát lưu trữ hằng tháng.
- [ ] Báo cáo chi tiêu so với trần 250 USD hằng tuần; áp dụng quy tắc cắt lỗ.
- [ ] Hóa đơn bằng VND được đối chiếu với CU đã mua.

---

## 8. Unit economics cần báo cáo

| Đơn vị | Công thức | Vì sao nhà tài trợ quan tâm |
|---|---|---|
| Chi phí mỗi giờ A100 hữu ích | USD đã chi ÷ giờ hữu ích | Thể hiện hiệu quả vận hành; mục tiêu ≤ 1,60 USD trên Colab |
| Goodput | giờ hữu ích ÷ giờ trả tiền | Chứng minh đội vận hành train ổn định, một kỹ năng hạ tầng cốt lõi |
| Chi phí mỗi tỷ token train (theo kích thước model) | USD ÷ (token/10^9) | Đưa thẳng vào ước tính chi phí phase 2 |
| Chi phí mỗi thí nghiệm hoàn thành | USD mỗi job, gồm chạy lại | Thể hiện tốc độ nghiên cứu trên mỗi đô la |
| Chi phí mỗi gate đạt | chi tiêu phase ÷ số gate đạt | Tóm tắt đơn giản cho bài pitch |
| Chi phí trên Mac mỗi triệu token | năng lượng × giá điện | Cho thấy triển khai cục bộ gần như miễn phí ở quy mô này |

Ví dụ base cần điền sau tháng 1: nếu lần chạy 150M trên 3B token tốn ~10 USD theo giá Colab (6 giờ hữu ích ÷ 0,75 × 1,20 USD), chi phí là ~3,3 USD mỗi tỷ token ở 150M tham số, và tăng xấp xỉ tuyến tính theo số tham số khi hiệu suất phần cứng không đổi.

---

## 9. Chuyển phase 1 thành yêu cầu hardware

### 9.1 Giai đoạn sau sẽ tốn bao nhiêu (thuê, một lần train, giá giả định)

Giả định H100 ở 989 TFLOP/s dense bf16 × 35% MFU và 2,50 USD mỗi GPU-giờ (kiểm tra báo giá hiện tại).

| Phương án phase 2 | FLOP train (6ND) | Giờ A100 ở 40% MFU | Giờ H100 ở 35% MFU | Chi phí một lần chạy ở 2,50 USD/giờ H100 |
|---|---|---|---|---|
| 1B trên 20B token (from scratch, có tiếng Việt) | 1,2 × 10^20 | 267 | 96 | ~240 USD |
| 3B trên 60B token | 1,1 × 10^21 | 2.404 | 867 | ~2.200 USD |
| 7B trên 140B token | 5,9 × 10^21 | 13.088 | 4.719 | ~11.800 USD |

Một chương trình không bao giờ chỉ là một lần chạy. Nhân **3–5 lần** cho ablation, lần chạy hỏng, post-training và eval: chương trình 3B khoảng 7–11 nghìn USD compute và chương trình 7B khoảng 35–60 nghìn USD, chưa tính lưu trữ, xử lý dữ liệu và nhân sự. **Lần chạy 1B from scratch rẻ về tiền nhưng không thể làm trên Colab** (267 giờ A100 một GPU liên tục); nó cần một node 8 GPU trong một đến hai ngày. Đây là cách rõ nhất để cho nhà tài trợ thấy ràng buộc là công suất, không phải tiền.

### 9.2 Thuê hay mua cho phase 2 (minh họa; kiểm tra mọi đầu vào)

Server 8×H100 sở hữu, giá giả định 300 nghìn USD, đời sống 4 năm, chi phí vốn 12%/năm (1%/tháng), 10,2 kW khi tải đầy, PUE 1,3, 0,10 USD/kWh, colocation 1.500 USD/tháng:
- Chi phí vốn (niên kim) = 300.000 × 0,01 ÷ (1 − 1,01^−48) = **7.901 USD/tháng**
- Điện = 10,2 × 1,3 × 730 × 0,10 = **968 USD/tháng**
- Tổng sở hữu ≈ **10.370 USD/tháng**
- Thuê 8 H100 ở 2,50 USD cho mọi giờ trong tháng = 8 × 2,50 × 730 = 14.600 USD
- **Mức sử dụng hòa vốn = 10.370 ÷ 14.600 ≈ 71%**

Một đội nhỏ trong giai đoạn scale đầu tiên khó giữ 8 GPU bận trên 70% suốt bốn năm, và đời sống của accelerator AI không chắc chắn (lỗi thời kinh tế có thể đến trước hỏng hóc vật lý). **Khuyến nghị: xin công suất thuê hoặc dạng credit cho phase 2, chia thành các đợt (tranche) theo giai đoạn**, và xem lại việc mua khi có 6 tháng dữ liệu sử dụng. Kiểm tra thời gian khấu hao và cách xử lý thuế theo quy định kế toán hiện hành tại địa phương.

### 9.3 Cấu trúc yêu cầu thành các quyền chọn theo giai đoạn

| Đợt | Mở khóa khi | Compute | Chi phí tham khảo (giá giả định) |
|---|---|---|---|
| T1 | Đạt gate phase 1 G1–G4, G7; sai số dự đoán scaling ≤ 3% | 1B from scratch + post-training | ~1–2 nghìn USD |
| T2 | 1B rơi vào dải loss dự đoán; lợi ích tiếng Việt và tool use lặp lại được | Chương trình 3B | ~7–11 nghìn USD |
| T3 | 3B cho điểm khác sàn trên các tập con benchmark agentic đầu tiên | Chương trình 7B, pretraining đa phương thức | ~35–60 nghìn USD trở lên |

Chia giai đoạn giới hạn rủi ro của nhà tài trợ ở đợt kế tiếp và cho đội một mục tiêu rõ ràng. Mỗi yêu cầu đợt cần nêu: loss và năng lực dự đoán ở kích thước đó (từ đường fit scaling của chính đội), ước tính FLOP và GPU-giờ dùng MFU và goodput **đo được**, và gate sẽ được đọc ở cuối đợt.

---

## 10. Code model chi phí

Python ≥ 3.10, chỉ dùng thư viện chuẩn, nên chạy được trên Colab hoặc Mac mà không cần cài đặt. Thay mọi mức giá bằng giá trị đo được.

```python
"""Phase-1 compute cost model: Colab compute units, scenarios, variance bridge.
Standard library only (Python >= 3.10). All rates are ASSUMPTIONS: overwrite
them with the values shown in your own Colab resource panel and billing page."""
from dataclasses import dataclass

USD_PER_CU = 9.99 / 100          # Pro / pay-as-you-go pack price, verify locally
PEAK = {"T4": 65e12, "L4": 121e12, "A100": 312e12}   # dense fp16/bf16 FLOP/s
MFU = {"T4": 0.25, "L4": 0.35, "A100": 0.40}         # assumed, measure
CU_PER_HOUR = {"T4": 1.8, "L4": 4.8, "A100": 12.0}   # assumed, read from UI

def train_flops(params: float, tokens: float) -> float:
    return 6.0 * params * tokens                     # dense transformer rule

@dataclass
class Job:
    name: str
    a100_hours: dict  # scenario -> useful A100-hours (before goodput/buffer)

def a100h(flops: float) -> float:
    return flops / (PEAK["A100"] * MFU["A100"] * 3600)

JOBS = [
    Job("A smoke + 20M/60M ladder", {"lean": a100h(train_flops(20e6, .4e9) + train_flops(60e6, 1.2e9)) + 1,
                                     "base": a100h(train_flops(20e6, .4e9) + train_flops(60e6, 1.2e9)) + 2,
                                     "stretch": a100h(train_flops(20e6, .4e9) + train_flops(60e6, 1.2e9)) + 3}),
    Job("A 150M x 3B tokens", {s: a100h(train_flops(150e6, 3e9)) for s in ("lean", "base", "stretch")}),
    Job("A 400M x 8B tokens", {"lean": 0, "base": 0, "stretch": a100h(train_flops(400e6, 8e9))}),
    Job("A vi-share ablation 60M", {"lean": a100h(2 * train_flops(60e6, 1.2e9)),
                                    "base": a100h(4 * train_flops(60e6, 1.2e9)),
                                    "stretch": a100h(4 * train_flops(60e6, 1.2e9))}),
    Job("B vi continued pretraining 1B", {"lean": a100h(train_flops(1e9, .5e9)),
                                          "base": a100h(train_flops(1e9, 1e9)),
                                          "stretch": a100h(train_flops(1e9, 2e9))}),
    Job("B SFT + tool calls", {"lean": 4, "base": 7, "stretch": 10}),
    Job("B RLVR 3 seeds", {"lean": 15, "base": 30, "stretch": 45}),
    Job("Omni vision adapter", {"lean": 4, "base": 8, "stretch": 16}),
    Job("Omni speech adapter (vi ASR)", {"lean": 4, "base": 8, "stretch": 16}),
    Job("GPU evals", {"lean": 6, "base": 10, "stretch": 15}),
]

def scenario_total(scenario: str, goodput: float, buffer: float = 0.15) -> dict:
    useful = sum(j.a100_hours[scenario] for j in JOBS)
    paid = useful / goodput * (1 + buffer)
    cu = paid * CU_PER_HOUR["A100"]
    return {"useful_h": useful, "paid_h": paid, "cu": cu, "usd": cu * USD_PER_CU}

def variance_bridge(budget_work, budget_goodput, budget_rate,
                    actual_work, actual_paid_h, actual_rate, usd_per_cu=USD_PER_CU):
    """Static budget -> flexible budget -> actual, in USD (work = useful A100-hours)."""
    static = budget_work / budget_goodput * budget_rate * usd_per_cu
    flexible = actual_work / budget_goodput * budget_rate * usd_per_cu
    actual = actual_paid_h * actual_rate * usd_per_cu
    efficiency = (actual_paid_h - actual_work / budget_goodput) * budget_rate * usd_per_cu
    rate = (actual_rate - budget_rate) * actual_paid_h * usd_per_cu
    assert abs(flexible + efficiency + rate - actual) < 1e-9
    return {"static": static, "volume_var": flexible - static, "flexible": flexible,
            "efficiency_var": efficiency, "rate_var": rate, "actual": actual}

if __name__ == "__main__":
    for gpu in PEAK:
        flop_per_pack = PEAK[gpu] * MFU[gpu] * 3600 * 0.75 * 100 / CU_PER_HOUR[gpu]
        print(f"{gpu}: {100 / CU_PER_HOUR[gpu]:.1f} h per 100 CU, {flop_per_pack:.2e} useful FLOP per $9.99")
    for s in ("lean", "base", "stretch"):
        for plan, g in (("Pro", 0.75), ("Pro+", 0.85)):
            t = scenario_total(s, g)
            print(s, plan, {k: round(v) for k, v in t.items()})
    print({k: round(v, 2) for k, v in variance_bridge(40, 0.75, 12.0, 32, 52, 12.5).items()})
```

Chạy code sẽ tái tạo các bảng ở Mục 2, 3.2 và 7.2 (base trên Pro: 1.643 CU, 164 USD; variance bridge: 63,94 → 51,15 → 64,94).

**Yêu cầu cho vòng lặp train trên Colab (bảo vệ goodput):** checkpoint model, optimizer, scheduler, trạng thái RNG và vị trí data loader mỗi ≤ 20 phút vào bucket hoặc Drive; resume theo global step; ghi git commit và config vào mỗi checkpoint; ghi tokens/s và số dư CU vào sổ khi bắt đầu và kết thúc session.

---

## 11. Thông điệp cho lãnh đạo (một đoạn cho bài pitch)

"Phase 1 chạy trên thời gian GPU đơn thuê ngoài với giá khoảng 1,60 USD mỗi giờ A100 hữu ích. Toàn bộ chương trình, gồm tiếng Việt và adapter đa phương thức, cần khoảng 90 giờ GPU hữu ích và dưới 250 USD compute. Chúng tôi đo chi phí mỗi giờ hữu ích, goodput và sai số dự đoán scaling hằng tháng. Điều cản trở chúng tôi không phải tiền mà là công suất: model tiếp theo cần hàng trăm đến hàng nghìn GPU-giờ liên tục trên node nhiều GPU, điều mà không dịch vụ notebook nào cung cấp. Vì vậy chúng tôi đề nghị các đợt compute theo giai đoạn, mỗi đợt được định giá từ hiệu suất đo được của chính chúng tôi và chỉ được giải ngân khi kích thước trước rơi vào dải loss đã dự đoán."

---

## 12. Dữ liệu cần thu thập trong tháng 1

1. CU/giờ mỗi loại GPU, đọc từ bảng resource hằng tuần.
2. Tokens/s và bộ nhớ đỉnh cho mỗi kích thước model trên mỗi loại GPU; tính MFU.
3. Log session kèm lý do dừng; tính goodput và số lần ngắt mỗi ngày.
4. Thời gian mỗi vòng RL và tỷ trọng thời gian rollout trong 50 bước RLVR đầu.
5. Fertility tokenizer trên văn bản tiếng Việt giữ riêng cho từng tokenizer ứng viên.
6. Bộ nhớ đỉnh, tokens/s và thời gian đến token đầu trên Mac Mini cho model 1B khi có và không nạp encoder.
7. Hóa đơn thực tế tại địa phương (VND, thuế) cho mỗi 100 CU.
8. Báo giá hiện tại thuê A100/H100 theo giờ từ ít nhất ba nhà cung cấp, lưu kèm ngày.

## 13. Giới hạn

- Giá Colab, hạn mức unit, tốc độ tiêu hao, khả năng có GPU và giới hạn session thay đổi không báo trước và khác nhau theo quốc gia; mọi con số ở đây là giả định cần xác minh.
- Giá phần cứng, giá thuê, thời gian khấu hao và chi phí điện cho accelerator AI thay đổi nhanh; ví dụ thuê hay mua chỉ mang tính minh họa.
- Số giờ RL, SFT, adapter và eval là ước tính; thay bằng giá trị đo được sau các bước đầu.
- Đây là phân tích lập kế hoạch và ngân sách, không phải tư vấn đầu tư, thuế hay pháp lý; kiểm tra điều khoản dịch vụ và quy định kế toán, thuế tại địa phương trước khi cam kết tiền.
