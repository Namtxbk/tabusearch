# 04. Strategic Oscillation, Ruin & Recreate, AOS, điều kiện dừng, validator

## 1. Strategic Oscillation — tự điều chỉnh λ (`strategic_oscillation.hpp`)

Mỗi vòng thường (không tính vòng Ruin & Recreate), `collectFeasibilityStats` (`:41`) đếm ràng buộc nào **được thỏa** ở `current`:
`count_Q, count_D, count_TW, count_W`.

Cứ mỗi `L_λ = 20` vòng (`iteration % 20 == 0`, `tabu_search.hpp:258`), với từng x ∈ {Q, D, TW, W} (`:22`):

```
ρ_x = count_x / 20
ρ_x < 0.2  (vi phạm > 80% số vòng)  → λ_x ← min(1000, 1.5 · λ_x)    # phạt nặng hơn, kéo về vùng khả thi
ρ_x > 0.8  (thỏa > 80% số vòng)     → λ_x ← max(0.001, 0.85 · λ_x)  # nới phạt, cho phép đi xuyên vùng không khả thi
còn lại                              → giữ nguyên
reset count
```

Khởi đầu λ = 1 cho cả bốn. Mỗi ràng buộc được điều chỉnh **độc lập** → nếu chỉ cửa sổ thời gian là khó thì chỉ λ_TW tăng.

**Ý nghĩa**: lời giải tốt nhất thường nằm **sát biên** vùng khả thi. Dao động λ làm tìm kiếm đi qua lại hai phía biên
thay vì bị nhốt trong vùng khả thi (nơi các move cần thiết có thể phải tạm vi phạm).

**Điểm cần biết**: λ chỉ ảnh hưởng tới quyết định khi đã có `bestFeasible`, vì giai đoạn 1 chọn move theo `V_Σ` không trọng số
(xem [06](06_diem_yeu_va_khac_biet.md#3)). Bộ đếm vẫn chạy ở giai đoạn 1 nên khi bước sang giai đoạn 2, λ đã được "hâm nóng".

## 2. Ruin & Recreate — đa dạng hóa (`ruin_recreate.hpp:98`)

**Kích hoạt**: `hDiv ≥ H_div = 30` (30 vòng liên tiếp không cải thiện best). Vòng này **không** sinh lân cận.

**Ruin** (`selectRuinCustomers`, `:20`): xóa `q = max(1, ⌊ρ·n⌋)` khách, `ρ = 0.15`:
1. ≈ q/3 khách có đóng góp vi phạm TW + W lớn nhất (chỉ lấy khách có đóng góp > 0);
2. ≈ q/3 khách trên **xe critical** (q/2 nếu `current` đang khả thi — vì lúc đó mục tiêu là giảm makespan);
3. phần còn lại ngẫu nhiên cho đủ q.
Sau khi xóa, chuyến rỗng bị bỏ, lịch được tính lại.

**Recreate**: sắp khách bị xóa theo `l_i` tăng dần, mỗi cặp liền kề đổi chỗ với xác suất 0.1 (nhiễu nhẹ), rồi lần lượt chèn
**best insertion trên toàn hệ thống** (mọi vị trí, mọi xe tương thích, kể cả chuyến mới):
- Không chèn vào **xe tải đầu tiên** (`vehicles[0]`) nếu còn lựa chọn khác — tránh dồn khách vào một xe (`:130-140`);
- Tiêu chí chọn: như `selectBestCandidate` — `(V_Σ, C̃_max, Dist)` khi chưa khả thi; `(F_λ, V_Σ)` khi đã khả thi.

**Thất bại** (một khách không có vị trí chèn hợp lệ nào): `ρ ← max(0.05, 0.8·ρ)` và thử lại, tối đa 5 lần.

**Sau đó** (`tabu_search.hpp:156-177`): nếu thành công `current ← kết quả` (**kể cả khi tệ hơn**), xóa sạch danh sách tabu;
**luôn** `hDiv ← 0`; cập nhật best và hStop như vòng thường.

Tại sao xóa tabu? Lời giải sau R&R đã khác nhiều; các cung cấm cũ không còn liên quan và chỉ làm hạn chế vô ích.

Tại sao luôn reset hDiv? Nếu không, khi R&R thất bại, vòng sau lại rơi vào nhánh R&R → kẹt vĩnh viễn (lỗi đã sửa, xem comment `:163-166`).

## 3. Adaptive Operator Selection — chế độ `adaptive` (`operator_weights.hpp`)

(Luận văn chỉ làm thí nghiệm chính với `seq` và `random`, nhưng cơ chế này vẫn có trong code.)

- Chọn toán tử bằng **roulette wheel**: `p_i = w_i / Σw`; nếu toán tử không sinh được ứng viên, rút tiếp không hoàn lại.
- Sau mỗi move, cộng điểm cho toán tử vừa dùng (`tabu_search.hpp:243-252`):
  `σ1 = 33` nếu tạo best mới; `σ2 = 9` nếu tốt hơn current trước đó (V_Σ nhỏ hơn, hoặc bằng V_Σ mà C_max nhỏ hơn); `σ3 = 1` còn lại.
- Mỗi 100 lần ghi nhận: `w_i ← max(0.05, (1 − r)·w_i + r·(điểm_i / số_lần_dùng_i))`, `r = 0.1`. Chặn dưới 0.05 để không toán tử nào "chết".

## 4. Điều kiện dừng (`tabu_search.hpp:149-151`)

```
dừng khi:  iteration ≥ N_max
      hoặc thời gian ≥ T_lim
      hoặc (đã có bestFeasible  VÀ  hStop ≥ H_stop = 5000)
```
- `H_stop` **chỉ áp dụng khi đã có nghiệm khả thi** → bài khó không bị dừng sớm khi còn đang tiến về vùng khả thi.
- `hStop` cũng tăng ở vòng R&R không cải thiện.
- `--hstop=0` → `H_stop = +∞` (chạy hết ngân sách thời gian, dùng cho thí nghiệm `T_lim = C·n²`).

## 5. Kết quả trả về và kiểm chứng

- `result.best` = `bestFeasible` nếu có, ngược lại `bestInfeasible` (in cảnh báo "No feasible solution found").
- Code còn ghi `bestAny` (makespan nhỏ nhất đã gặp, có thể vi phạm) **chỉ để báo cáo**, không ảnh hưởng thuật toán.
- Ghi `timeFirstFeasible`, `timeBestFeasible`, `iterBestFeasible` (dùng cho bảng thời gian ở Chương 5).
- **Validator độc lập** (`validator.hpp:68`): không dùng `recomputeVehicle` hay `distMat`, tự tính lại khoảng cách Euclid từ tọa độ và
  mô phỏng lịch trình, kiểm tra: đúng số xe, mỗi khách phục vụ đúng 1 lần, C1 không đi drone, tải, thời gian bay, `a_i ≤ l_i`,
  `ret − a_i ≤ L_w`, và các số liệu lưu trong lời giải (start/arrival/return/load/makespan…) khớp với mô phỏng (sai số 1e-6).
  ⇒ Câu "thuật toán luôn tìm được lời giải khả thi **được kiểm chứng độc lập**" trong luận văn dựa vào đây.

## 6. Bảng tham số đầy đủ (giá trị thực tế khi chạy)

| Ký hiệu | Ý nghĩa | Giá trị | Vị trí |
|---|---|---|---|
| θ0 | Tenure cơ sở, θ ~ U{θ0..2θ0} | 7 | `tabu_search.hpp:45` |
| H_div | Vòng không cải thiện → R&R | **30** (main ghi đè mặc định 100) | `main.cpp:177` |
| H_stop | Vòng không cải thiện → dừng | 5000 (0 = tắt) | `main.cpp:54` |
| L_λ | Chu kỳ cập nhật λ | 20 | `tabu_search.hpp:46` |
| ρ_min, ρ_max | Ngưỡng tỉ lệ thỏa | 0.2; 0.8 | `strategic_oscillation.hpp:15` |
| γ+, γ− | Hệ số tăng/giảm λ | 1.5; 0.85 | `strategic_oscillation.hpp:17` |
| [λ_min, λ_max] | Khoảng λ | [0.001, 1000] | `solution.hpp:111` |
| ρ_ruin | Tỉ lệ phá hủy ban đầu | 0.15 (giảm ×0.8, min 0.05) | `tabu_search.hpp:47` |
| Số lần thử R&R | | 5 | `tabu_search.hpp:48` |
| maxAllowedInfeasibility | Loại ứng viên có V_Σ > ngưỡng | 5.0 | `tabu_search.hpp:49` |
| N_s | Số move lấy mẫu/vòng | 1000 trong thí nghiệm | dòng lệnh `--sample` |
| Relocate/Or-opt cap | Vị trí/khách | 80 | `operators.hpp:133, 256` |
| Swap cap | Cặp | 600 | `operators.hpp:409` |
| Cross-trip cap | Tổ hợp/cặp chuyến; tổng | 40; 800 | `operators.hpp:503` |
| Tỉ lệ ngẫu nhiên khi chọn thành phần | | 30% (tối thiểu 3 khách / 2 chuyến) | `select_components.hpp:66` |
| Phạt khách chưa phục vụ | | 1000 · (số khách)/n | `evaluate.hpp:69` |
