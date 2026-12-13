# 03. Cơ chế Tabu — cấm cái gì, cấm bao lâu, khi nào được phá cấm

## 1. Ý tưởng một câu

> Khi thực hiện một move, các **cung (cạnh có hướng) vừa bị xóa** khỏi lời giải bị cấm trong θ vòng.
> Một move ứng viên bị coi là **tabu** nếu nó **tạo lại** bất kỳ cung nào đang bị cấm.

Đây là **tabu theo thuộc tính** (attribute-based), không cấm cả lời giải hay cả move. Lý do:
- Lưu cả lời giải thì tốn bộ nhớ và gần như không bao giờ trùng lặp chính xác.
- Cấm "move ngược" thì phải định nghĩa move ngược cho 6 toán tử khác nhau; còn cấm theo cung thì **chung cho mọi toán tử**
  và tự động chặn mọi cách (bằng toán tử nào cũng vậy) để quay lại cấu trúc vừa rời đi.

## 1bis. Kịch bản trả lời miệng khi giám khảo hỏi "em cấm như thế nào" + ví dụ dễ hình dung

**Trả lời 1 câu trước:**
> "Em không cấm cả lời giải, cũng không cấm cả move. Em cấm từng **cung** (đoạn nối có hướng giữa 2 điểm, gắn với
> 1 xe cụ thể) vừa bị phá — trong vài vòng lặp tiếp theo, bất kỳ move nào tạo lại đúng cung đó đều bị từ chối."

**Ví dụ cụ thể (nói kèm khi trình bày):** xe tải đang chạy `0 → 2 → 5 → 7 → 0`. Thuật toán chọn Relocate khách 5
ra khỏi giữa 2 và 7, kết quả `0 → 2 → 7 → 0`.
- Cung **mất đi** (bị cấm tái tạo): `2→5` và `5→7`.
- Cung **mới xuất hiện**: `2→7`.

Trong ~10 vòng tới (tenure ngẫu nhiên 7–14 vòng), thuật toán **không được phép** đưa khách 5 trở lại đúng vị trí
giữa 2 và 7 nữa (vì sẽ tái tạo 1 trong 2 cung đang bị cấm) — đây là cách chặn quay đầu ngay lập tức. Nhưng vẫn được
phép đưa khách 5 vào vị trí khác hẳn (ví dụ `0→5→2→7→0`, tạo cung `0→5`/`5→2` chưa từng bị cấm), hoặc di chuyển các
khách khác.

**Van an toàn (aspiration) — trả lời nếu hỏi tiếp "lỡ cấm nhầm move tốt thì sao":**
> "Nếu move đang bị cấm lại cho ra lời giải tốt nhất từ trước đến giờ, em vẫn chấp nhận, bỏ qua lệnh cấm — vì chắc
> chắn nó không phải đang quay lại lời giải cũ (lời giải cũ không thể tốt hơn chính kỷ lục của nó)."

**Vì sao không cấm cả lời giải cho đơn giản — trả lời nếu hỏi:**
> "Lời giải là tổ hợp nhiều xe/nhiều chuyến/nhiều khách nên gần như không bao giờ lặp lại y hệt, lưu cả lời giải để
> so sánh vừa tốn bộ nhớ vừa vô ích. Cấm theo cung thì gọn, và áp dụng chung cho cả 6 toán tử mà không cần định
> nghĩa 'move ngược' riêng cho từng toán tử."

Ví dụ chi tiết hơn (nhiều xe, có drone, tra bảng tabu/aspiration cụ thể) xem Mục 9 bên dưới — dùng khi giám khảo
muốn đi sâu hơn ví dụ miệng ở trên.

## 2. Các loại thuộc tính (`move.hpp:70-110`)

| Loại | Khóa | Ý nghĩa |
|---|---|---|
| `Arc` | `(vehicleId, from, to)` | Cung có hướng `from → to` trên phương tiện `vehicleId`; depot = 0 |
| `Assign` | `(customerId, vehicleId)` | Khách đang được phục vụ bởi phương tiện đó |
| `TripReturn` | `(tripUid, sourceVehicleId, predecessorTripUid)` | Vị trí của chuyến trong chuỗi chuyến của xe nguồn |

Ví dụ chuyến `0 → 5 → 3 → 0` của xe 2 cho 3 thuộc tính cung: `(2,0,5)`, `(2,5,3)`, `(2,3,0)`.

**Vì sao cung gắn với `vehicleId`?** Cùng một cung `5→3` trên xe tải và trên drone có thời gian di chuyển khác nhau,
và ở xe khác thì nằm trong lịch trình khác. Gắn xe vào khóa nghĩa là "cấm đưa cung 5→3 trở lại **xe 2**", còn đặt 5→3 lên xe khác vẫn được.
Hệ quả hay: chuyển khách/chuyến sang xe khác rồi chuyển về xe cũ **sẽ bị chặn** qua chính các cung của xe cũ — tức là
thuộc tính cung đã ngầm bao hàm thông tin phân công.

**Vì sao cung có hướng?** Với cửa sổ thời gian, `5→3` và `3→5` cho lịch trình hoàn toàn khác nhau, nên xem là hai thuộc tính khác nhau.
(Hệ quả: 2-opt đảo đoạn làm đổi **mọi** cung bên trong đoạn, nên một move 2-opt ghi nhiều thuộc tính tabu hơn 2-opt của TSP đối xứng.)

> ⚠️ Về `Assign` và `TripReturn`: theo cách code hiện tại tính hiệu tập hợp, hai loại này **chỉ thực sự có tác dụng với Swap giữa
> hai xe khác nhau**; với Relocate/Or-opt/Trip-relocate chúng triệt tiêu nhau và không bao giờ được ghi. Bảng trong luận văn
> (Bảng "Các loại thuộc tính Tabu") nói khác. Xem giải thích và cách trả lời ở [06_diem_yeu_va_khac_biet.md](06_diem_yeu_va_khac_biet.md#1).

## 3. Tính `removedAttributes` và `addedAttributes` (`evaluate_move.hpp:216`)

Định nghĩa (trên tập thuộc tính của các xe bị move chạm vào):

```
removed = attrs(s)  \ attrs(s')      # có trước move, mất sau move
added   = attrs(s') \ attrs(s)       # chưa có trước move, xuất hiện sau move
```

Cài đặt tối ưu `diffTabuAttributes`:
1. Với mỗi xe bị chạm, chỉ xét các chuyến **thay đổi** (chuyến cùng `uid` và cùng danh sách khách ở cả hai phía bị bỏ qua vì triệt tiêu).
2. Dựng `ArcIndex` (mảng `succ[x]`, `start[x]`) cho các chuyến đổi phía cũ và phía mới → hỏi "cung x→y có ở phía kia không" trong O(1).
3. Cung phía cũ không có ở phía mới → `removed`; ngược lại → `added`.
4. `Assign`/`TripReturn`: tính `extractExtraAttributes(s, m)` và `extractExtraAttributes(s', m)` rồi lấy hiệu.

Kết quả bằng đúng `setDifference(extractTabuAttributes(s), extractTabuAttributes(s'))` — bản tham chiếu chậm vẫn giữ ở `evaluate_move.hpp:140`.

Lưu ý: so sánh cung theo **cả xe** (không theo từng chuyến), nên một cung chuyển từ chuyến 1 sang chuyến 2 của **cùng xe** được xem là không đổi.

## 4. Ghi tabu — `registerTabu` (`tabu.hpp:47`)

```cpp
int tenure = sampleTenure(tau0 = 7, rng);       // θ ~ U{7, …, 14} (số nguyên, tabu.hpp:31)
for a in selected.removedAttributes:
    tabuUntil[a] = iteration + tenure;           // ghi đè nếu đã có
```

- Chỉ **move được chọn** mới ghi tabu; mọi thuộc tính của cùng một move dùng **chung một θ**.
- θ ngẫu nhiên để tránh chu kỳ có độ dài cố định (nếu θ cố định, tìm kiếm có thể lặp lại cùng một vòng gồm θ+1 lời giải).
- `tabuUntil` là `unordered_map<TabuAttribute, long long>` — tra cứu O(1) trung bình; phần tử hết hạn không bị xóa, chỉ không còn tác dụng.
  Toàn bộ bảng bị **xóa sạch** khi Ruin & Recreate thành công (`tabu_search.hpp:161`).

## 5. Kiểm tra tabu — `isTabu` (`tabu.hpp:38`)

```cpp
for a in candidate.addedAttributes:
    if tabuUntil[a] > iteration: return true;    // tạo lại thuộc tính đang bị cấm
return false;
```

Chỉ cần **một** thuộc tính bị cấm là cả move bị tabu.

**Thời gian cấm thực tế**: ghi ở vòng `t` với hạn `t + θ`; điều kiện cấm là `t + θ > iteration`
⇒ bị cấm ở các vòng `t+1, …, t+θ−1`, tức **θ − 1 vòng** (6 đến 13 vòng). Đến vòng `t+θ` được dùng lại.

## 6. Tiêu chí mong đợi (aspiration) — `satisfiesAspiration` (`tabu.hpp:60`)

Move tabu vẫn được nhận nếu nó dẫn tới lời giải **tốt hơn mọi thứ đã thấy** (nên chắc chắn không phải đang quay lại lời giải cũ):

| Đã có `bestFeasible`? | Ứng viên s' | Aspiration khi |
|---|---|---|
| Chưa | khả thi | **Luôn đúng** (nghiệm khả thi đầu tiên) |
| Chưa | không khả thi | `betterInfeasible(s', bestInfeasible)`: tốt hơn theo `(V_Σ, C_max, Dist)` |
| Có | khả thi | `C_max(s') < C_max(bestFeasible) − 1e-9` |
| Có | không khả thi | **Không bao giờ** |

## 7. Trường hợp mọi ứng viên đều bị cấm (`tabu_search.hpp:195-216`)

```
if admissible rỗng và pool khác rỗng:
    earliest ← min tabuUntil trên toàn bảng
    mọi thuộc tính có tabuUntil == earliest → đặt = iteration − 1 (hết hạn ngay)
    admissible ← TOÀN BỘ pool  (không lọc lại)
if pool rỗng (không sinh nổi move hợp lệ nào):
    hDiv ← H_div  → vòng sau bắt buộc Ruin & Recreate
```

Ý nghĩa: không để tìm kiếm "đứng im". Lưu ý `earliest` lấy trên cả các mục **đã hết hạn** còn nằm trong bảng — khi đó bước giải phóng
không có tác dụng thực, nhưng vì sau đó toàn bộ pool vẫn được nhận nên tìm kiếm vẫn đi tiếp được (xem file 06).

## 8. Bảng tổng hợp theo từng toán tử

Ký hiệu: khách `i` nằm giữa `a` và `b` (a, b có thể là depot 0); vị trí chèn giữa `c` và `d`. `T` = xe nguồn, `K` = xe đích.

| Toán tử | `removed` (sẽ bị cấm) | `added` (kiểm tra tabu) | Ghi chú |
|---|---|---|---|
| **Relocate** i: T→K | `(T,a,i) (T,i,b) (K,c,d)` | `(T,a,b) (K,c,i) (K,i,d)` | Chuyến mới trên K: chỉ thêm `(K,0,i) (K,i,0)`. Nếu chuyến nguồn chỉ có i: xóa `(T,0,i) (T,i,0)`, không thêm `(T,0,0)` |
| **Or-opt(2)** khối i→j | `(T,a,i) (T,j,b) (K,c,d)` (+ `(T,i,j)` nếu T≠K) | `(T,a,b) (K,c,i) (K,j,d)` (+ `(K,i,j)` nếu T≠K) | Cung trong khối triệt tiêu nếu cùng xe |
| **Swap** i↔j (không kề) | `(a,i) (i,b) (c,j) (j,d)` theo xe tương ứng; + `Assign(i,T) Assign(j,K)` nếu T≠K | `(a,j) (j,b) (c,i) (i,d)`; + `Assign(i,K) Assign(j,T)` | Kề nhau `a,i,j,d`: xóa `(a,i)(i,j)(j,d)`, thêm `(a,j)(j,i)(i,d)` |
| **2-opt** đoạn `x_p..x_q` | `(a,x_p)`, mọi cung trong đoạn theo chiều cũ, `(x_q,b)` | `(a,x_q)`, mọi cung trong đoạn theo chiều ngược, `(x_p,b)` | Cung có hướng nên đảo đoạn đổi hết cung bên trong |
| **Cross-trip** cùng xe | 2 cung nối tại điểm cắt | 2 cung nối mới | Cung trong đuôi không đổi |
| **Cross-trip** khác xe | cung nối + mọi cung của đuôi trên xe cũ | cung nối + mọi cung của đuôi trên xe mới | |
| **Trip-relocate** khác xe | mọi cung của chuyến trên xe nguồn | mọi cung của chuyến trên xe đích | |
| **Trip-relocate** cùng xe | **∅** | **∅** | Không bao giờ bị tabu, không ghi gì (chuyến giữ nguyên uid và nội dung) |

## 9. Ví dụ chạy tay

**Trạng thái trước vòng 10.** Xe tải `T` (id 0), drone `D` (id 1).
```
T: chuyến 0: 0 → 3 → 5 → 0
D: chuyến 0: 0 → 2 → 0
   chuyến 1: 0 → 4 → 0
```

**Vòng 10** — chọn Relocate khách 5 từ T sang chuyến 0 của D, chèn sau khách 2:
```
T: 0 → 3 → 0
D: 0 → 2 → 5 → 0 ;  0 → 4 → 0  (chuyến 1 không đổi → bị bỏ qua khi tính diff)
```
- Cung của T trước `{(T,0,3),(T,3,5),(T,5,0)}`, sau `{(T,0,3),(T,3,0)}`
- Cung chuyến 0 của D trước `{(D,0,2),(D,2,0)}`, sau `{(D,0,2),(D,2,5),(D,5,0)}`
- `removed = {(T,3,5), (T,5,0), (D,2,0)}`  `added = {(T,3,0), (D,2,5), (D,5,0)}`
- Giả sử rút được θ = 9 → `tabuUntil = 19` cho cả ba cung ⇒ bị cấm ở vòng 11..18.

**Vòng 12** — một số ứng viên:

| Ứng viên | added | Tabu? |
|---|---|---|
| Relocate 5 về T, sau khách 3 (khôi phục nguyên trạng) | `(T,3,5) (T,5,0) (D,2,0)` | **Có** — cả 3 cung bị cấm |
| Relocate 5 về T, **trước** khách 3 (`0→5→3→0`) | `(T,0,5) (T,5,3)` **và** `(D,2,0)` | **Có** — vì bỏ 5 khỏi D làm tái tạo `(D,2,0)` |
| Relocate 5 sang chuyến 1 của D (`0→4→5→0`) | `(D,2,0) (D,4,5)` — `(D,5,0)` có ở cả hai phía nên triệt tiêu | **Có** (cùng lý do) |
| Swap 3 ↔ 4 (giả sử khách 3 ∈ C2) | `(T,0,4) (T,4,0) (D,0,3) (D,3,0)` + `Assign(3,D) Assign(4,T)` | **Không** |
| 2-opt / Relocate khác không chạm `2→0` trên D, `3→5`, `5→0` trên T | … | **Không** |

Bài học: trong 8 vòng tới, mọi cách **gỡ khách 5 khỏi sau khách 2 trên drone** đều bị cấm (vì sẽ tạo lại cung `2→0` của D).
Cấm theo cung chặt hơn "chỉ cấm move ngược", giúp lời giải không bị kéo về ngay.

**Phá cấm bằng aspiration**: nếu ở vòng 12, "Relocate 5 về T trước khách 3" cho lời giải **khả thi** với makespan nhỏ hơn
`bestFeasible` hiện tại, nó vẫn được nhận dù tabu.

## 10. Tham số tabu trong code

| Tham số | Giá trị | Vị trí |
|---|---|---|
| `τ0` (`baseTabuTenure`) | 7 → θ ∈ {7..14} | `tabu_search.hpp:45`, `tabu.hpp:31` |
| Điều kiện cấm | `tabuUntil > iteration` | `tabu.hpp:41` |
| Xóa bảng tabu | Sau Ruin & Recreate thành công | `tabu_search.hpp:161` |
| Nới lỏng khi cấm hết | Giải phóng mục hết hạn sớm nhất + nhận cả pool | `tabu_search.hpp:195-208` |
