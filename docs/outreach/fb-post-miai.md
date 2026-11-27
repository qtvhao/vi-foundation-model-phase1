# Bản nháp bài đăng: group "Hội những anh em thích ăn Mì AI"

> Trạng thái: NHÁP, chưa đăng. Đối tượng: senior và người ra quyết định (trưởng lab, CTO, quản lý quỹ, người phụ trách hạ tầng GPU).
> Các chỗ [trong ngoặc vuông] cần bạn điền hoặc quyết định trước khi đăng.

---

**Đề xuất hợp tác: làm chủ quy trình xây foundation model tiếng Việt, với ngân sách compute được kiểm soát theo từng đợt**

Kính gửi các anh chị đang dẫn dắt đội AI, lab nghiên cứu và hạ tầng GPU,

Em xin trình bày ngắn một đề xuất, mong nhận góp ý và hỗ trợ có điều kiện.

**Tóm tắt (30 giây)**
- **Mục tiêu:** chứng minh một đội nhỏ ở Việt Nam làm chủ được toàn bộ quy trình xây foundation model: pre-training, post-training (RL có kiểm chứng), đánh giá và chạy offline. Có tiếng Việt và đa phương thức (ảnh, giọng nói tiếng Việt).
- **Phase 1 (8–10 tuần):** cần khoảng **90 giờ GPU A100**. Ước tính khoảng **190 USD**, với **trần cứng 250 USD**.
- **Cam kết:** công khai toàn bộ code, log và kết quả; báo cáo chi phí hằng tháng; chỉ xin đợt tiếp theo khi đã đạt các tiêu chí đo được.
- **Định hướng:** phù hợp với mục tiêu làm chủ mô hình AI và dữ liệu tiếng Việt trong Chiến lược dữ liệu quốc gia (Quyết định 1308/QĐ-TTg ngày 18/7/2026).

**Vì sao không chỉ dùng model có sẵn**
Dùng model nước ngoài thì nhanh, nhưng không tạo ra năng lực tự làm. Mục tiêu của phase 1 không phải điểm benchmark cao. Mục tiêu là bằng chứng rằng đội có thể **dự đoán trước** kết quả khi tăng compute. Đó là điều kiện để mọi khoản đầu tư hạ tầng về sau không bị lãng phí.

**Phase 1 đo bằng gì**
Có 11 tiêu chí đạt/không đạt, kèm khoảng tin cậy và nhiều seed. Các tiêu chí chính:
1. **Dự đoán scaling:** train 20M → 60M → 150M tham số, dự đoán loss của model lớn nhất **trước khi train**, sai lệch ≤ 3%.
2. **Post-training có tác dụng thật:** RL có kiểm chứng cải thiện kết quả trên tập kiểm tra mới, nhất quán qua 3 seed.
3. **Chạy được trên thiết bị phổ thông:** model chạy offline trên Mac Mini M2 8GB, bản lượng tử hóa không giảm chất lượng quá 2 điểm %.
4. **Tiếng Việt và Omni:** tiếng Việt cải thiện mà không làm giảm tiếng Anh; nhận dạng giọng nói và hiểu ảnh chạy trên cùng thiết bị.
5. **Đo lường sạch:** mọi con số tái lập được và đã kiểm tra nhiễm dữ liệu.

**Kiểm soát rủi ro**
- Ngân sách có trần. Nếu đã tiêu 60% mà chưa kiểm chứng được dự đoán scaling, tạm dừng phần đa phương thức và RL cho đến khi kiểm chứng xong.
- Báo cáo chi phí hằng tháng: chi phí cho mỗi giờ GPU thực dùng, tỷ lệ mất phiên, chi phí cho mỗi tỷ token.
- Phần đa phương thức được giới hạn ở khoảng 20% compute, và là phần bị cắt đầu tiên nếu trễ tiến độ.

**Lộ trình sau phase 1: chỉ mở đợt sau khi đợt trước đạt**

| Đợt | Điều kiện mở | Mục tiêu | Chi phí compute ước tính |
|---|---|---|---|
| T1 | Phase 1 đạt tiêu chí, dự đoán scaling ≤ 3% | Model 1B train từ đầu | ~1–2 nghìn USD |
| T2 | Model 1B nằm trong vùng loss đã dự đoán | Model 3B | ~7–11 nghìn USD |
| T3 | Model 3B có điểm thật trên benchmark agent | Model 7B, đa phương thức | ~35–60 nghìn USD trở lên |

Với cách chia này, rủi ro của người hỗ trợ chỉ giới hạn ở đợt kế tiếp.

**Em mong nhận được**
1. **Compute:** credit cloud, giờ GPU rảnh, hoặc quyền dùng cụm máy của lab hay doanh nghiệp, bắt đầu từ khoảng 90 giờ A100.
2. **Một đơn vị đồng hành có pháp nhân** (trường, viện hoặc doanh nghiệp) để cùng đăng ký hạ tầng tính toán dùng chung và Kho dữ liệu AI quốc gia khi các cơ chế theo Quyết định 1308 được ban hành.
3. **Cố vấn** 30 phút mỗi tháng ở một trong các mảng: pre-training, RL, đánh giá mô hình, interpretability, dữ liệu tiếng Việt.

**Đổi lại**
- Toàn bộ code, config, log và kết quả công khai trên GitHub: https://github.com/qtvhao/vi-foundation-model-phase1
- Báo cáo tiến độ và chi phí hằng tháng gửi người hỗ trợ.
- Ghi công rõ ràng trong model card và mọi bài công bố.

Kế hoạch chi tiết (tiêu chí đánh giá, mô hình chi phí, lộ trình theo tháng) và code đã chạy được (bộ eval kiểm chứng tự động, vòng lặp gọi tool, mô hình chi phí, 22 test): https://github.com/qtvhao/vi-foundation-model-phase1

Anh chị quan tâm xin để lại bình luận hoặc nhắn tin trực tiếp. Em xin cảm ơn đã dành thời gian đọc.

#MìAI #FoundationModel #TiengViet #OpenSource
