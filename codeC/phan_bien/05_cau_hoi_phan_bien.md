# 05. Câu hỏi phản biện có thể gặp và gợi ý trả lời

Mỗi câu: **trả lời ngắn** (nói trước), sau đó **dẫn chứng code** nếu thầy hỏi tiếp.

---

## A. Tổng quan và mô hình

**A1. Hàm mục tiêu của bạn là gì? Tại sao chuẩn hóa?**
Tối thiểu makespan. Trong tìm kiếm dùng `F_λ = C_max/H + Σ λ_x·V_x`. Chia cho H (`= max{1, C_max(s0), max l_i}`) để C̃_max ≈ 1,
cùng thang với các V_x (đều không thứ nguyên, đã chia cho cap, L_D, H, L_w và cho n). Nếu không chuẩn hóa, makespan hàng nghìn giây sẽ lấn át vi phạm. — `evaluate.hpp:26-70`

**A2. Ràng buộc nào là cứng, ràng buộc nào là mềm?**
Cứng (không bao giờ vi phạm): mỗi khách đúng 1 lần, C1 không đi drone, tương thích tĩnh (khách quá nặng/quá xa với drone, quá xa kho với L_w).
Mềm trong tìm kiếm (phạt): tải, thời gian bay, cửa sổ thời gian, thời gian lưu hàng. Lời giải cuối cùng phải thỏa **tất cả** (V_Σ ≤ 1e-9). — `evaluate_move.hpp:67`, `schedule.hpp:18`

**A3. Tại sao cho phép lời giải không khả thi?**
Vùng khả thi bị cửa sổ thời gian chia cắt mạnh; nhiều cải thiện chỉ đi tới được bằng cách đi tạm qua lời giải vi phạm. Strategic Oscillation điều tiết mức vi phạm cho phép.

**A4. Lịch trình được tính thế nào? Đến sớm thì sao?**
`a_i = max(t_prev + τ, e_i)` — đến sớm phải chờ tới e_i; đến sau l_i là vi phạm TW. Chuyến sau bắt đầu khi chuyến trước về kho. — `schedule.hpp:69-73`

**A5. Drone range là quãng đường hay thời gian?**
Thời gian bay (giây), `L_D = drone_lim = 700`. So sánh với `flightTime = Σ dist/drone_vel`. — `schedule.hpp:76, 81-83, 108-110`

**A6. Lời giải khởi tạo xây thế nào? Có khả thi không?**
Greedy insertion theo l_i tăng dần; mỗi khách thử mọi vị trí + mở chuyến mới; ưu tiên vị trí khách không trễ và makespan nhỏ nhất. Không đảm bảo khả thi. — `construction.hpp:167`

---

## B. Chọn move

**B1. Mỗi vòng lặp bạn xét bao nhiêu move?**
Chế độ `seq`/`random`: 1 toán tử, lấy mẫu ngẫu nhiên tối đa `N_s = 1000` move. Chế độ `all`: mọi move của 6 toán tử (có giới hạn trong từng toán tử). — `candidate_pool.hpp:120-133`

**B2. Chọn move tốt nhất theo tiêu chí nào?**
Chưa khả thi: từ điển `(V_Σ, C̃_max, Dist)`. Đã khả thi: `(F_λ, V_Σ, C̃_max, Dist)`. Best-improvement trên tập đã lọc tabu. — `select_move.hpp:12`

**B3. Nếu move tốt nhất làm lời giải tệ đi thì sao?**
Vẫn thực hiện. Đó là cách Tabu Search thoát cực tiểu địa phương; danh sách tabu ngăn quay ngược lại ngay. — `tabu_search.hpp:232`

**B4. Tại sao giai đoạn 1 không dùng F_λ?**
Ưu tiên tuyệt đối việc đạt khả thi; khi chưa có lời giải khả thi, makespan nhỏ không có giá trị. (Xem 06 mục 3.)

**B5. Vì sao không duyệt hết lân cận?**
Với 100 khách, Relocate có thể sinh hàng chục nghìn move, mỗi move cần lập lịch lại xe bị ảnh hưởng. Lấy mẫu giảm chi phí mỗi vòng, bù lại bằng nhiều vòng hơn. Instance nhỏ thì vẫn duyệt đủ.

**B6. Chọn khách/chuyến nào làm nguồn sinh move? Vì sao?**
Chưa khả thi: khách vi phạm nhiều + khách trên chuyến quá tải/quá tầm + 30% ngẫu nhiên. Đã khả thi: toàn bộ khách/chuyến của **xe critical** + 30% ngẫu nhiên. Vì makespan = completion time của xe critical; move không chạm xe critical thì không thể giảm makespan. — `select_components.hpp:65`

**B7. Phân biệt `seq` và `random`?**
Cùng chi phí mỗi vòng, chỉ khác cách chọn toán tử. `seq` đảm bảo mỗi 6 vòng lời giải được xét đủ 6 kiểu lân cận; `random` chọn đều ngẫu nhiên. — `candidate_pool.hpp:109-118`

**B8. Nếu toán tử được chọn không sinh được move hợp lệ?**
Thử toán tử tiếp theo trong thứ tự của vòng đó (seq: kế tiếp; random: ngẫu nhiên khác). — `candidate_pool.hpp:120-133`

**B9. Đánh giá một move có phải tính lại toàn bộ lời giải không?**
Không. Chỉ lập lịch lại các xe bị move chạm vào, các xe khác dùng số liệu cache; tổng hợp O(số xe). Sao chép lời giải dùng copy-on-write (`shared_ptr` + `detachVehicle`). — `evaluate_move.hpp:251`, `solution.hpp:79`

**B10. Tại sao không tính delta chi phí kiểu cộng/trừ cung?**
Đa chuyến + cửa sổ thời gian: thay đổi một chuyến làm dời thời điểm của mọi chuyến sau trên cùng xe, và chờ e_i làm hiệu ứng phi tuyến. Lập lịch lại xe là cách đúng và vẫn đủ nhanh.

**B11. Một move bị loại ngay khi nào?**
Khách trùng/thiếu, khách không tương thích với xe, hoặc `V_Σ > 5.0`. — `evaluate_move.hpp:281-302`

---

## C. Tabu

**C1. Bạn cấm cái gì?**
Các **cung có hướng gắn với phương tiện** `(xe, u, v)` vừa bị xóa bởi move được chọn. Ngoài ra ASSIGN khi Swap giữa hai xe. — `tabu.hpp:47`, `evaluate_move.hpp:216`

**C2. Một move bị coi là tabu khi nào?**
Khi tập `addedAttributes` của nó (cung mới xuất hiện sau move) chứa ít nhất một thuộc tính có `tabuUntil > iteration`. — `tabu.hpp:38`

**C3. Tại sao ghi `removed` nhưng kiểm tra `added`?**
Ghi những gì vừa phá → kiểm tra xem move mới có xây lại đúng thứ vừa phá không. Đó là cách ngăn quay lui (cycling).

**C4. Tenure bao nhiêu? Tại sao ngẫu nhiên?**
θ ~ U{7..14}, rút một lần cho mỗi move được chọn. Ngẫu nhiên để tránh chu kỳ có độ dài cố định. Thực tế cấm θ−1 vòng. — `tabu.hpp:31`

**C5. Tại sao cung gắn với xe?**
Cùng cung trên xe khác có thời gian và ngữ cảnh lịch trình khác. Gắn xe giúp cấm việc đưa cung về đúng xe cũ, đồng thời ngầm cấm phân công lại về xe cũ ở vị trí cũ.

**C6. Tại sao cung có hướng?**
Với cửa sổ thời gian, đi 5→3 và 3→5 cho lịch khác nhau.

**C7. Aspiration là gì trong code?**
Đã có nghiệm khả thi: ứng viên khả thi và makespan < best. Chưa có: ứng viên tốt hơn bestInfeasible theo `(V_Σ, C_max, Dist)` (nghiệm khả thi đầu tiên luôn được nhận). — `tabu.hpp:60`

**C8. Nếu mọi move đều tabu?**
Giải phóng các thuộc tính hết hạn sớm nhất và cho phép xét toàn bộ pool. Nếu pool rỗng thì ép Ruin & Recreate ở vòng sau. — `tabu_search.hpp:195-216`

**C9. Danh sách tabu lưu ở đâu, độ phức tạp?**
`unordered_map<TabuAttribute, iteration_hết_hạn>`, tra O(1) trung bình. Không cần xóa mục hết hạn (so sánh với iteration). Xóa sạch khi R&R thành công. — `tabu.hpp:15`

**C10. Cho ví dụ cụ thể.**
Dùng ví dụ ở file 03 mục 9 (Relocate khách 5 từ xe tải sang drone, cung `(D,2,0)` bị cấm làm mọi cách gỡ 5 khỏi sau 2 đều tabu).

**C11. ASSIGN có tác dụng với Relocate không?**
Thừa nhận: với cách tính hiệu tập hợp hiện tại thì không (triệt tiêu), chỉ Swap giữa hai xe ghi ASSIGN; việc cấm vẫn đảm bảo qua cung có mã xe. (Xem 06 mục 1.)

**C12. Tại sao xóa danh sách tabu sau Ruin & Recreate?**
Lời giải mới khác xa; cung cấm cũ không còn ý nghĩa chống quay lui mà chỉ hạn chế vô ích.

---

## D. Strategic Oscillation, đa dạng hóa, dừng

**D1. λ thay đổi thế nào?**
Mỗi 20 vòng: ràng buộc bị vi phạm >80% số vòng → λ×1.5; được thỏa >80% → λ×0.85; kẹp trong [0.001, 1000]. Độc lập cho từng ràng buộc. — `strategic_oscillation.hpp:22`

**D2. Khi nào Ruin & Recreate? Phá bao nhiêu?**
30 vòng liên tiếp không cải thiện best. Xóa 15% khách (1/3 vi phạm nặng, 1/3 hoặc 1/2 trên xe critical, còn lại ngẫu nhiên), chèn lại theo l_i tăng dần bằng best insertion. — `ruin_recreate.hpp`

**D3. Kết quả R&R tệ hơn thì có nhận không?**
Có. Mục đích là đa dạng hóa, best luôn được lưu riêng.

**D4. "Không cải thiện" tính theo gì?**
Sau khi có nghiệm khả thi: makespan khả thi tốt nhất không giảm. Trước đó: bestInfeasible không tốt hơn. — `best_solutions.hpp:16`

**D5. Điều kiện dừng?**
N_max, T_lim, hoặc (đã khả thi và 5000 vòng không cải thiện). H_stop chỉ áp dụng khi đã có nghiệm khả thi. — `tabu_search.hpp:149-151`

**D6. Vì sao H_div = 30 mà không phải 100?**
Với bài 100 khách mỗi vòng tốn nhiều thời gian; ngưỡng lớn khiến R&R hầu như không được kích hoạt. — `main.cpp:174-177`

---

## E. Thực nghiệm và kiểm chứng

**E1. Làm sao chắc lời giải đúng?**
Validator độc lập tự mô phỏng lại lịch trình từ tọa độ gốc, kiểm tra mọi ràng buộc và đối chiếu số liệu đã lưu. — `validator.hpp:68`

**E2. Kết quả có tái lập được không?**
Có: một bộ sinh `mt19937` với seed cố định cho mọi quyết định ngẫu nhiên; seed 1..5 trong thí nghiệm. (Lưu ý: điều kiện dừng theo thời gian có thể làm khác số vòng giữa các máy.)

**E3. Vì sao `seq` tốt hơn khi chạy đầy đủ nhưng `random` tốt hơn khi giới hạn thời gian?**
Chạy đủ: `seq` xét đều 6 kiểu lân cận nên tiếp tục cải thiện lâu hơn ở bài lớn. Ngắn: `random` tìm được nghiệm khả thi thường xuyên hơn ở bài 50/100 khách. Chênh lệch nhỏ hơn độ dao động giữa các seed → chưa có ý nghĩa thống kê (luận văn đã nêu).

**E4. Độ phức tạp một vòng lặp?**
≈ N_s × (sao chép con trỏ O(m) + lập lịch lại ≤ 2 xe O(độ dài xe) + diff thuộc tính O(độ dài chuyến đổi)) + chọn thành phần O(n log n). Với N_s cố định, chi phí ~tuyến tính theo độ dài tuyến.

**E5. Vì sao thời gian chạy tăng theo n²?**
Số vòng tới khi dừng tăng theo n và chi phí mỗi vòng (lập lịch lại xe dài hơn) cũng tăng theo n ⇒ ≈ n². Đây là cơ sở cho T_lim = C·n².

---

## F. Câu hỏi "bẫy" — trả lời chính xác

| Câu hỏi | Trả lời đúng |
|---|---|
| Tabu cấm move hay cấm lời giải? | Cấm **thuộc tính** (cung `(xe,u,v)`) |
| Ghi tabu cho mọi ứng viên hay chỉ move được chọn? | Chỉ move được chọn |
| Aspiration có áp dụng cho ứng viên không khả thi khi đã có bestFeasible? | Không |
| Có kiểm tra tabu ở bước Ruin & Recreate không? | Không; R&R không dùng tabu và xóa bảng tabu sau đó |
| Drone có thể phục vụ khách C1? | Không, loại ngay khi sinh move (`staticCompatible`) |
| Drone đi nhiều khách trong một chuyến được không? | Được, nếu thỏa tải 2.27 và thời gian bay 700 s (các toán tử không giới hạn 1 khách/chuyến drone) |
| Mỗi vòng dùng bao nhiêu toán tử ở `seq`? | Một (trừ khi toán tử đó không cho ứng viên hợp lệ thì chuyển sang toán tử kế) |
| λ khởi tạo? | 1 cho cả 4 ràng buộc |
| H có đổi trong quá trình tìm kiếm? | Không, tính một lần từ s0 |
| Trip-relocate trong cùng xe có bị tabu? | Không bao giờ (không đổi cung nào) |
