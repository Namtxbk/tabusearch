# Tài liệu chuẩn bị phản biện — Adaptive Tabu Search cho MVRPD-TW

Thư mục này tóm lược **code thực tế** (không phải lý thuyết chung) để bạn trả lời được khi giáo viên hỏi
"code chạy thế nào", "move được chọn ra sao", "cái gì bị cấm, cấm bao lâu, khi nào được phá cấm".
Mọi khẳng định đều có dẫn chiếu `file:dòng` để bạn mở code ra chỉ trực tiếp khi bị hỏi.

| File | Nội dung | Khi nào đọc |
|---|---|---|
| [01_luong_chay_tong_the.md](01_luong_chay_tong_the.md) | Dữ liệu, cấu trúc lời giải, lập lịch, hàm mục tiêu, nghiệm ban đầu, vòng lặp chính từng bước | Đọc đầu tiên |
| [02_sinh_va_chon_move.md](02_sinh_va_chon_move.md) | Chọn thành phần, 6 toán tử, 4 chế độ lân cận, đánh giá move, cách chọn move tốt nhất | Câu hỏi "chọn move tiếp theo thế nào" |
| [03_co_che_tabu.md](03_co_che_tabu.md) | Thuộc tính tabu, removed/added, tenure, aspiration, trường hợp tất cả bị cấm, bảng theo từng toán tử, ví dụ tay | Câu hỏi "cấm cái gì" |
| [04_phat_da_dang_hoa_dung.md](04_phat_da_dang_hoa_dung.md) | Strategic Oscillation, Ruin & Recreate, AOS, điều kiện dừng, validator | Câu hỏi về cơ chế thoát cực tiểu |
| [05_cau_hoi_phan_bien.md](05_cau_hoi_phan_bien.md) | ~45 câu hỏi có thể bị hỏi + câu trả lời ngắn gọn | Ôn trước buổi bảo vệ |
| [06_diem_yeu_va_khac_biet.md](06_diem_yeu_va_khac_biet.md) | Những chỗ code **khác** với mô tả trong luận văn / điểm yếu thầy có thể bắt bẻ, và cách trả lời | **Bắt buộc đọc** |
| [07_ly_thuyet_bao_ve.md](07_ly_thuyet_bao_ve.md) | Lý thuyết nền: phân loại phương pháp giải, NP-khó của VRP, khung lý thuyết Tabu Search (Glover), intensification/diversification, cơ sở Strategic Oscillation/Ruin\&Recreate/ALNS, so sánh TS vs SA/GA/ALNS, giới hạn lý thuyết cần thừa nhận | Câu hỏi "cơ sở lý thuyết của..." / "vì sao phương pháp này đúng" |

## Tóm tắt 30 giây (để mở đầu khi được hỏi "trình bày thuật toán")

1. **Bài toán**: K xe tải + D drone xuất phát từ 1 kho, mỗi phương tiện chạy **nhiều chuyến** nối tiếp; khách có cửa sổ thời gian
   `[e_i, l_i]`, hàng lấy từ khách phải về kho trong `L_w`; drone chỉ phục vụ khách C2, có tải `M_D` và thời gian bay `L_D`.
   Mục tiêu: **tối thiểu makespan** `C_max` = thời điểm phương tiện về kho muộn nhất.
2. **Nghiệm ban đầu**: chèn tham lam từng khách theo `l_i` tăng dần vào vị trí cho makespan nhỏ nhất (ưu tiên không trễ giờ).
3. **Vòng lặp Tabu**: mỗi vòng sinh tập move lân cận (6 toán tử, chế độ `seq`/`random` chỉ dùng 1 toán tử/vòng và lấy mẫu `N_s` move) →
   đánh giá từng move trên bản sao → loại move bị tabu (trừ khi thỏa aspiration) → chọn move tốt nhất theo thứ tự từ điển →
   **luôn** thực hiện move đó (kể cả khi tệ hơn) → ghi các **cung vừa bị xóa** vào danh sách tabu trong `θ ~ U[7,14]` vòng.
4. **Ràng buộc mềm**: vi phạm tải/tầm bay/cửa sổ thời gian/thời gian lưu hàng được phạt với hệ số `λ` tự điều chỉnh (Strategic Oscillation).
5. **Đa dạng hóa**: 30 vòng không cải thiện → Ruin & Recreate (xóa 15% khách, chèn lại), xóa sạch danh sách tabu.
6. **Dừng**: đã có nghiệm khả thi và 5000 vòng không cải thiện, hoặc hết thời gian / số vòng.

## Bản đồ file code

```
main.cpp                đọc tham số dòng lệnh, chạy từng instance, validator, ghi record/report
instance.hpp            đọc JSON, ma trận khoảng cách Euclid, travelTime = dist / vận tốc
solution.hpp            Trip / Vehicle / Solution, trọng số phạt λ
schedule.hpp            staticCompatible (khách có đi được xe này không), recomputeVehicle (lập lịch)
evaluate.hpp            tính V_Q, V_D, V_TW, V_W, makespan chuẩn hóa, F_λ
feasibility.hpp         isFeasible, betterInfeasible (so sánh 2 nghiệm không khả thi)
construction.hpp        nghiệm ban đầu (greedy insertion) — dùng lại cho Recreate
select_components.hpp   chọn khách/chuyến "đáng sửa" làm nguồn sinh move
operators.hpp           6 toán tử: sinh move + áp dụng move
evaluate_move.hpp       EVALUATE_MOVE: áp move lên bản sao, kiểm tra, tính removed/added attributes
candidate_pool.hpp      BUILD_CANDIDATE_POOL theo 4 chế độ all/random/seq/adaptive
move.hpp, tabu.hpp      thuộc tính tabu, danh sách tabu, tenure, aspiration
select_move.hpp         chọn ứng viên tốt nhất (thứ tự từ điển)
strategic_oscillation.hpp  cập nhật λ
ruin_recreate.hpp       đa dạng hóa
operator_weights.hpp    chế độ adaptive (roulette wheel kiểu ALNS)
best_solutions.hpp      cập nhật bestFeasible / bestInfeasible
tabu_search.hpp         vòng lặp chính adaptiveTabuSearch
validator.hpp           kiểm tra lời giải độc lập (mô phỏng lại từ đầu)
```
