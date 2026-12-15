# 06. Điểm khác biệt giữa code và luận văn, điểm yếu có thể bị hỏi

Phần này liệt kê những chỗ **giáo viên đọc kỹ code có thể bắt được**. Với mỗi điểm: hiện trạng, tác động thực tế, cách trả lời.
Nguyên tắc: **thừa nhận thẳng thắn + giải thích tác động + nêu hướng sửa** — nói vậy cho thấy bạn hiểu code hơn là chối.

---

<a id="1"></a>
## 1. ⚠️ Thuộc tính ASSIGN và TRIP_RETURN gần như không có tác dụng (quan trọng nhất)

**Luận văn nói** (Bảng "Các loại thuộc tính Tabu", `latex/11_03_2026/Chuong/3_De_xuat.tex`): ASSIGN áp dụng cho Relocate, Or-opt(2), Swap; TRIP_RETURN cho Trip-relocate.

**Code làm**: `diffTabuAttributes` (`evaluate_move.hpp:244-247`) tính
`extractExtraAttributes(s, m)` và `extractExtraAttributes(s', m)` rồi lấy hiệu tập hợp.
- Relocate/Or-opt: hàm chỉ đọc trường của move `m` (`m.customerId`, `m.sourceVehicleId`) → **hai phía giống hệt nhau → hiệu rỗng**.
- Trip-relocate: `predUid` là uid của chuyến đứng trước ở xe nguồn; chuyến đó không bị move đụng tới → hai phía giống nhau → **hiệu rỗng**.
- Swap giữa hai xe khác nhau: phía cũ `Assign(i, xe_i)`, phía mới `Assign(i, xe_j)` → **có tác dụng thật**.

**Tác động thực tế**: nhỏ. Thuộc tính cung đã chứa `vehicleId`, nên đưa khách/chuyến về lại xe cũ ở đúng vị trí cũ vẫn bị chặn
qua các cung của xe cũ (ví dụ ở file 03 mục 9). Thứ mất đi là việc cấm *mọi* cách đưa khách về xe cũ (kể cả ở vị trí khác).

**Cách trả lời nếu bị hỏi**:
> "Trong cài đặt, removed/added được tính bằng hiệu tập hợp thuộc tính trước và sau move. Với Relocate và Trip-relocate,
> thuộc tính ASSIGN/TRIP_RETURN được dựng từ thông tin của move nên trùng nhau ở hai phía và triệt tiêu; chỉ Swap giữa hai xe
> thực sự ghi ASSIGN. Việc cấm quay lại vẫn được đảm bảo qua thuộc tính cung vì cung gắn với mã phương tiện.
> Hướng sửa là sinh ASSIGN theo vị trí thực tế của khách trong từng lời giải, như cách đang làm với Swap."

**Khuyến nghị**: đừng sửa code lúc này (kết quả thực nghiệm đã chạy với code hiện tại). Nên sửa **câu chữ trong luận văn**
cho khớp, hoặc chuẩn bị sẵn câu trả lời trên.

---

## 2. Chọn thành phần: so sánh quãng đường drone với L_D (đơn vị thời gian)

`select_components.hpp:88`: `overRange = drone && t.travelDistance > inst.drone_range`. Nhưng `L_D = 700` là **giây bay**,
còn `travelDistance` tính bằng **mét** (drone_vel ≈ 31.3 m/s ⇒ 700 m ≈ 22 s). Hầu như mọi chuyến drone đều bị đánh dấu "quá tầm".

**Tác động**: chỉ xảy ra ở giai đoạn 1 (chưa có nghiệm khả thi) và chỉ làm **tập khách được chọn làm nguồn lớn hơn** (thêm khách đi drone).
Không ảnh hưởng tính đúng: ràng buộc tầm bay thật trong `recomputeVehicle`, `staticCompatible`, validator đều dùng `flightTime` đúng.

**Trả lời**: "Đây là lỗi đơn vị trong heuristic chọn thành phần; nó chỉ ảnh hưởng tới việc ưu tiên khách nào làm nguồn sinh move ở
giai đoạn tìm lời giải khả thi đầu tiên, không ảnh hưởng tới đánh giá hay kiểm tra ràng buộc. Sửa đúng là so `t.flightTime`."

---

<a id="3"></a>
## 3. λ không tham gia chọn move ở giai đoạn 1

Chưa có nghiệm khả thi → chọn theo `(V_Σ, C̃_max, Dist)`, `V_Σ` là tổng **không trọng số** (`select_move.hpp:17-31`),
Recreate cũng vậy. Strategic Oscillation vẫn cập nhật λ nhưng λ chỉ thực sự được dùng (qua `F_λ`) sau khi có `bestFeasible`.

**Trả lời**: "Đó là thiết kế hai pha: pha 1 ưu tiên tuyệt đối việc đạt khả thi nên dùng tổng vi phạm; pha 2 mới cân bằng
makespan với vi phạm qua F_λ. λ được cập nhật từ đầu để khi sang pha 2 đã phản ánh độ khó của từng ràng buộc."

---

## 4. Thời gian cấm thực tế là θ − 1 vòng

Ghi `tabuUntil = t + θ`, cấm khi `tabuUntil > iteration` ⇒ cấm ở vòng `t+1 … t+θ−1`. Với θ ∈ {7..14}: 6–13 vòng.
Ngoài ra `setUntil` **ghi đè**, nên nếu một cung bị cấm lại với θ nhỏ hơn thì hạn có thể bị rút ngắn. Không ảnh hưởng đáng kể.

---

## 5. Khi mọi ứng viên bị tabu

Code tìm `earliest` trên **toàn bảng**, kể cả mục đã hết hạn (bảng không dọn mục hết hạn) — khi đó bước "giải phóng sớm" không có tác dụng.
Nhưng sau đó code nhận **toàn bộ pool** làm admissible, nên thực chất vòng đó **bỏ qua tabu hoàn toàn** và chọn move tốt nhất.

**Trả lời**: "Trường hợp này hiếm vì pool có tới N_s = 1000 ứng viên; khi xảy ra, thuật toán chọn move tốt nhất trong toàn bộ pool
để không đứng yên, sau đó tabu vẫn được ghi bình thường."

---

## 6. Trip-relocate trong cùng một xe không bao giờ bị tabu

Đổi thứ tự chuyến trong một xe: chuyến giữ nguyên uid và nội dung ⇒ `removed = added = ∅` ⇒ không ghi gì, không bị cấm.
Có thể đảo qua đảo lại hai chuyến. Thực tế ít xảy ra vì move đảo lại thường không phải move tốt nhất ở vòng ngay sau,
và vòng `seq` chỉ quay lại Trip-relocate sau 6 vòng.

---

## 7. Nghiệm ban đầu chỉ xét trễ giờ của khách vừa chèn

`evaluateInsertion` (`construction.hpp:131-139`): `ΔTW` = độ trễ của **khách vừa chèn**, không tính khách phía sau bị đẩy trễ,
không xét tải/tầm bay. ⇒ s0 có thể không khả thi; đây là chủ ý (khởi tạo nhanh, vòng tabu sửa vi phạm).

---

## 8. Mô hình hóa — giả thiết cần nói rõ nếu bị hỏi

- Thời gian phục vụ tại khách = 0; không có thời gian nạp hàng/đổi pin giữa các chuyến (chuyến sau bắt đầu ngay khi chuyến trước về).
- `flightTime` của drone = tổng thời gian **di chuyển**, **không tính thời gian chờ** tới `e_i` tại khách (validator cũng tính như vậy, `validator.hpp:139,147`).
  Nếu thầy hỏi "drone chờ thì có tốn pin không?" → trả lời: giả thiết theo dữ liệu benchmark (mô hình endurance tính theo thời gian bay),
  drone đến sớm được coi như chờ không tiêu hao; mở rộng là cộng thời gian chờ vào flightTime.
- Ràng buộc `L_w`: thời gian từ lúc lấy hàng ở khách tới lúc về kho ≤ 3600 s.

---

## 9. Một số chi tiết nhỏ khác

| Chi tiết | Vị trí | Ghi chú |
|---|---|---|
| Comment 2-opt "đảo 1 phần tử = không đổi" khi `q = p+1` | `operators.hpp:469` | Thực ra là đổi 2 khách kề nhau; đã có Swap bao |
| Cập nhật λ bị bỏ qua nếu vòng `iteration % 20 == 0` là vòng R&R | `tabu_search.hpp:156-177, 258` | Đoạn đếm kéo dài 40 vòng nhưng vẫn chia cho 20 → tỉ lệ có thể > 1 → λ giảm. Ảnh hưởng nhỏ |
| `seq`: vòng R&R cũng tăng `iteration` nên chu kỳ toán tử bị lệch | `candidate_pool.hpp:116` | Mỗi toán tử vẫn được dùng đều |
| Loại ứng viên có `V_Σ > 5.0` | `evaluate_move.hpp:299` | Ngưỡng an toàn, tránh đi quá xa vùng khả thi |
| Move không thể thêm khách chưa phục vụ (`customerCountMismatch` loại) | `evaluate_move.hpp:290` | Không xảy ra thực tế vì s0 luôn chèn được (chuyến mới trên xe tải) |
| Thí nghiệm `seq` vs `random`: chênh lệch nhỏ hơn độ dao động giữa các seed | Chương 5 | Luận văn đã tự nêu: chưa đủ để khẳng định ý nghĩa thống kê |
