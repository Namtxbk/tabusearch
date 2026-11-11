# 02. Sinh move và cách chọn move tiếp theo

Một vòng lặp thông thường đi qua 5 bước:

```
(1) selectSearchComponents   → chọn khách / chuyến làm "nguồn"
(2) generate*Moves           → sinh move thô của 1 (hoặc 6) toán tử, lấy mẫu N_s move
(3) evaluateMove             → áp move lên bản sao, loại move sai cấu trúc, tính chỉ số + removed/added attributes
(4) lọc tabu / aspiration    → admissible pool
(5) selectBestCandidate      → chọn 1 move theo thứ tự từ điển và THỰC HIỆN nó
```

## Bước 1 — Chọn thành phần tìm kiếm (`select_components.hpp:65`)

Mục đích: không sinh move cho **mọi** khách (quá tốn), chỉ cho những chỗ "đáng sửa".

**Chưa có nghiệm khả thi** (`bestFeasible == nullptr`):
- Xếp hạng khách theo đóng góp vi phạm `max(0, a_i − l_i) + max(0, (ret − a_i) − L_w)`; lấy **n/3** khách đứng đầu.
- Thêm mọi khách trên chuyến **quá tải** hoặc chuyến drone **quá tầm** (xem lưu ý ở file 06).
- Thêm `max(3, 0.3·n)` khách ngẫu nhiên.
- Chuyến được chọn = các chuyến chứa những khách trên.

**Đã có nghiệm khả thi**:
- Tìm các **xe critical**: `completionTime == makespan`. Lấy mọi chuyến và mọi khách của chúng
  (vì muốn giảm makespan thì *phải* làm xe về muộn nhất về sớm hơn).
- Thêm `max(3, 0.3·n)` khách ngẫu nhiên và `max(2, 0.3·số chuyến)` chuyến ngẫu nhiên (để không chỉ đào một chỗ).

Toán tử dựa trên **khách** (Relocate, Swap) dùng `selectedCustomers`; toán tử dựa trên **chuyến** (Or-opt, 2-opt, Cross-trip,
Trip-relocate) dùng `selectedTrips`.

## Bước 2 — Sáu toán tử (`operators.hpp`)

| # | Toán tử | Hành động | Phạm vi | Giới hạn kích thước |
|---|---|---|---|---|
| 0 | **Relocate** (`:131`) | Lấy 1 khách ra, chèn vào mọi vị trí của mọi chuyến của xe tương thích, hoặc mở chuyến mới tại mọi vị trí trong chuỗi chuyến | Trong chuyến / giữa chuyến / giữa xe | >80 vị trí/khách → lấy mẫu 80 |
| 1 | **Or-opt(2)** (`:254`) | Như Relocate nhưng di chuyển khối 2 khách liền kề (giữ thứ tự) | Như trên | >80 vị trí/khối → lấy mẫu 80 |
| 2 | **Swap** (`:407`) | Đổi chỗ 2 khách i, j (bất kỳ đâu), cả hai phải tương thích với xe mới | Mọi nơi | >600 cặp → lấy mẫu 600 |
| 3 | **2-opt** (`:456`) | Đảo ngược đoạn `[p..q]` trong **một** chuyến, `q ≥ p+2` | Trong 1 chuyến | Duyệt đủ |
| 4 | **Cross-trip** (`:500`) | Cắt chuyến A tại cutA, chuyến B tại cutB, đổi hai **đuôi** | Giữa 2 chuyến (cùng/khác xe) | >40 tổ hợp/cặp → lấy mẫu 40; tổng ≤ 800 |
| 5 | **Trip-relocate** (`:592`) | Chuyển **nguyên một chuyến** sang vị trí khác trong chuỗi chuyến (cùng xe hoặc xe khác) | Mức chuyến | Duyệt đủ |

Chi tiết cần nhớ:
- Mọi toán tử đều gọi `staticCompatible` khi sinh → không bao giờ sinh move đưa khách C1 lên drone hoặc khách quá nặng lên drone.
- Relocate bỏ qua vị trí y hệt vị trí cũ (`:159`); Or-opt bỏ qua vị trí chèn chồng lên khối gốc `p..p+2` (`:287`).
- 2-opt bỏ `q = p+1` (`:469`). Comment trong code ghi "đảo 1 phần tử = không đổi", nhưng thực ra đảo đoạn `[p, p+1]` là
  đổi chỗ 2 khách liền kề — trường hợp này đã được Swap và Relocate bao, nên bỏ đi không làm mất lời giải lân cận nào.
  Nếu bị hỏi, trả lời theo ý này, đừng nói "không đổi".
- Cross-trip bỏ trường hợp cả hai đuôi rỗng; `cutA = cutB = 0` nghĩa là đổi toàn bộ nội dung hai chuyến.
- Trip-relocate bỏ `destPos == srcTi` trong cùng xe (vị trí gốc).
- Sau move, chuyến rỗng bị xóa (`removeEmptyTrips`, `:63`) → Relocate khách duy nhất của chuyến sẽ làm **giảm số chuyến**.
- Ý nghĩa mỗi toán tử với makespan đa chuyến:
  Relocate/Or-opt/Swap = phân công lại khách; 2-opt = sửa thứ tự trong chuyến (giảm quãng đường, sửa cửa sổ thời gian);
  Cross-trip = cấu trúc lại hai chuyến cùng lúc; Trip-relocate = cân bằng tải **giữa các xe** và đổi thứ tự chuyến
  (chuyến chạy sớm/muộn ảnh hưởng tới a_i của mọi chuyến sau).

## Bước 2' — Bốn chế độ sinh lân cận (`candidate_pool.hpp:85`)

| Chế độ | Toán tử dùng ở vòng t | Số move đánh giá |
|---|---|---|
| `all` | Cả 6 | Toàn bộ (chỉ bị chặn bởi giới hạn trong từng toán tử) |
| `random` | 1 toán tử ngẫu nhiên đều (`shuffle`, `:110`) | Tối đa `N_s` (lấy mẫu ngẫu nhiên) |
| `seq` | Toán tử `(t−1) mod 6`: Relocate→Or-opt→Swap→2-opt→Cross→Trip-reloc→… (`:116`) | Tối đa `N_s` |
| `adaptive` | Roulette wheel theo trọng số học được (`operator_weights.hpp`) | Tối đa `N_s` |

**Dự phòng**: nếu toán tử được chọn không cho ra candidate hợp lệ nào, thử toán tử tiếp theo trong `order`
(random: toán tử ngẫu nhiên khác; seq: toán tử kế tiếp; adaptive: rút thăm tiếp không hoàn lại) — `:120-133`.
Lưu ý với `seq`: vòng Ruin & Recreate cũng tăng `iteration`, nên chu kỳ toán tử bị lệch sau mỗi lần đa dạng hóa (không ảnh hưởng tính đúng).

## Bước 3 — Đánh giá một move: `evaluateMove` (`evaluate_move.hpp:251`)

```
sPrime ← copy(s)                      # chỉ copy con trỏ xe (copy-on-write)
applyMove(sPrime, m); removeEmptyTrips(sPrime)
touched ← các xe bị move chạm vào
if cấu trúc sai trên các xe touched (khách trùng, id sai, không tương thích tĩnh): loại
recomputeVehicle cho từng xe touched  # lập lịch lại từ chuyến 0
if tổng số khách ≠ n: loại
aggregateSolutionMetrics(sPrime)      # C_max, V_*, F_λ
if V_Σ(sPrime) > 5.0: loại            # maxAllowedInfeasibility — chặn move quá tệ
diffTabuAttributes(s, sPrime) → removedAttributes, addedAttributes
```

Mỗi `Candidate` chứa: lời giải mới đầy đủ, move, `removedAttributes`, `addedAttributes`.
Không có "delta cost" kiểu cộng trừ cung — code tính **lại lịch của các xe bị ảnh hưởng** vì với đa chuyến + cửa sổ thời gian,
thay đổi một chuyến làm dời thời điểm xuất phát của mọi chuyến sau, nên không thể tính chênh lệch cục bộ đơn giản.

## Bước 4 — Lọc admissible (`tabu_search.hpp:187-216`)

`c` được giữ nếu `!isTabu(c)  ||  satisfiesAspiration(c)` (chi tiết ở file 03).
Nếu không còn ai: giải phóng sớm thuộc tính có hạn sớm nhất và **nhận toàn bộ pool** (không chỉ những move vừa được giải phóng).

## Bước 5 — Chọn move tốt nhất: `selectBestCandidate` (`select_move.hpp:12`)

So sánh **thứ tự từ điển** với sai số `EPS = 1e-9`:

| Giai đoạn | Khóa 1 | Khóa 2 | Khóa 3 | Khóa 4 |
|---|---|---|---|---|
| Chưa có nghiệm khả thi | `V_Σ` | `C̃_max` | `Dist` | — |
| Đã có nghiệm khả thi | `F_λ` | `V_Σ` | `C̃_max` | `Dist` |

Ví dụ (đã có nghiệm khả thi):

| Move | F_λ | V_Σ | C̃_max | Dist | |
|---|---|---|---|---|---|
| A | 0.8120 | 0.0000 | 0.8120 | 51 000 | |
| B | 0.8095 | 0.0012 | 0.8050 | 49 000 | ← **được chọn** (F_λ nhỏ nhất, dù vi phạm) |
| C | 0.8095 | 0.0000 | 0.8095 | 50 000 | ← nếu F_λ(B) = F_λ(C) thì C thắng nhờ V_Σ nhỏ hơn |

Điểm cần nói được khi bị hỏi:
- Đây là **best-improvement trên tập lân cận đã lấy mẫu**, không phải first-improvement.
- Move tốt nhất **luôn được thực hiện, kể cả khi làm lời giải xấu đi** — đó là bản chất của Tabu Search
  (cho phép đi "lên dốc" để thoát cực tiểu địa phương; danh sách tabu ngăn quay lại ngay).
- Giai đoạn 1 dùng `V_Σ` (tổng **không trọng số**) làm khóa chính → ưu tiên tuyệt đối việc đạt khả thi.
- Giai đoạn 2 dùng `F_λ` → cho phép chấp nhận move hơi vi phạm nếu makespan giảm đủ nhiều; λ (Strategic Oscillation) quyết định "đủ nhiều" là bao nhiêu.
- Khi hòa ở mọi khóa, giữ ứng viên xuất hiện **trước** trong pool (thứ tự sinh, đã bị xáo bởi lấy mẫu ngẫu nhiên).

## Tóm tắt một vòng lặp chế độ `seq`, `N_s = 1000`, vòng t = 8

1. `(8−1) mod 6 = 1` → toán tử Or-opt(2).
2. `selectSearchComponents` → giả sử đã khả thi: lấy các chuyến của xe critical + ~30% chuyến ngẫu nhiên.
3. Or-opt sinh, ví dụ, 2400 move → xáo trộn, giữ 1000.
4. Đánh giá 1000 move → còn (ví dụ) 950 hợp lệ.
5. Loại các move tabu không thỏa aspiration → còn 900.
6. Chọn move có `F_λ` nhỏ nhất → thực hiện → ghi các cung bị xóa vào tabu đến vòng `8 + θ`.
7. Nếu makespan khả thi tốt nhất giảm → `hDiv = hStop = 0`.
