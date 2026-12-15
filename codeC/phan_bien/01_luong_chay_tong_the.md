# 01. Luồng chạy tổng thể của chương trình

## 1. Từ dòng lệnh đến kết quả

```
solver.exe [file.json] [max_wait] --mode=seq|random|all|adaptive --sample=N --seed=S
           --iter=N --time=T | --time-coef=C --hstop=H
```

`main()` (`main.cpp:408`):
1. Đọc tham số. Mặc định: `mode=all`, `sample=100`, `seed=42`, `iter=2000`, `hstop=5000` (`main.cpp:46-55`).
2. Không truyền file → chạy **tất cả** `data/*.json`, sắp theo tên số (6.5.1, 6.5.2, …).
3. Với mỗi instance, `runInstance()` (`main.cpp:143`):
   - `readJsonInstance()` đọc dữ liệu;
   - dựng `TabuSearchParams`; **ghi đè `H_div = 30`** (`main.cpp:177`); nếu có `--time-coef=C` thì `T_lim = C·n²`;
   - gọi `adaptiveTabuSearch()` (`tabu_search.hpp:84`), debug log mỗi vòng được chuyển vào `record/<tên>_....txt`;
   - chạy `validateSolution()` (`validator.hpp:68`) — **mô phỏng lại lịch trình độc lập** để kiểm chứng lời giải;
4. Ghi tổng hợp `report/report_<thời gian>.txt`.

**Cấu hình thí nghiệm trong luận văn (Chương 5):**
- Thí nghiệm chính: `--mode=seq` và `--mode=random`, `--sample=1000`, seed 1..5, `T_lim = 3000 s`, `N_max = 10^9`, `H_stop = 5000`.
- Thí nghiệm giới hạn thời gian (`scripts/run_time_limit.ps1`): `--sample=1000 --time-coef=0.002|0.001 --hstop=0 --iter=1000000000`
  (tắt H_stop để hai chế độ dùng đúng cùng ngân sách thời gian; mỗi tiến trình gắn vào 1 nhân P).

## 2. Dữ liệu (`instance.hpp`)

JSON có các khóa: `truck_num, drone_num, truck_cap (M_T=400), drone_cap (M_D=2.27), drone_lim (L_D=700), truck_vel (15.6464),
drone_vel (31.2928), close` và mảng `requests`, mỗi phần tử
`[x, y, demand, ableServiceByDrone, r_i(bỏ qua), e_i, l_i]` (`instance.hpp:124-134`).

- Kho ở `(0,0)`, khoảng cách Euclid (`buildDistanceMatrix`, `instance.hpp:66`).
- `travelTime(i,j) = dist(i,j) / speed` — **đơn vị thời gian là giây**.
- `ableServiceByDrone = 0` → khách thuộc **C1** (chỉ xe tải); `1` → **C2** (xe tải hoặc drone).
- `L_D = drone_lim = 700` là **thời gian bay** (giây) của 1 chuyến drone, không phải quãng đường.
- `L_w = max_wait = 3600` giây (mặc định, dữ liệu không có khóa này): hàng lấy tại khách phải về kho trong 1 giờ.
- Thời gian phục vụ tại khách = 0 (`L_W_SERVICE`, `instance.hpp:17`).

## 3. Cấu trúc lời giải (`solution.hpp`)

```
Solution
 └─ vehicles[]  (shared_ptr<Vehicle>)  — trước là K truck (id 0..K-1), sau là D drone
     └─ Vehicle { id, type, trips[], completionTime, rawVQ, rawVD, rawVTW, rawVW, distance, numCustomers }
         └─ Trip { uid, customers[], startTime, returnTime, load, travelDistance, flightTime, arrivalTime[], waitingTime[] }
```

- Mỗi chuyến là `0 → i1 → … → im → 0`; **depot không lưu trong `customers`**, ngầm hiểu ở hai đầu.
- Các chuyến của một phương tiện chạy **nối tiếp**: chuyến k bắt đầu đúng lúc chuyến k-1 về kho (không có thời gian nạp lại).
- `uid` là định danh ổn định của chuyến (dùng cho Trip-relocate và để so khớp chuyến trước/sau move).
- **Copy-on-write**: `Solution` giữ `shared_ptr<Vehicle>`; sao chép `Solution` chỉ sao chép con trỏ. Trước khi sửa một xe phải gọi
  `detachVehicle(idx)` (`solution.hpp:79`) để clone riêng xe đó. Nhờ vậy đánh giá hàng nghìn move mỗi vòng chỉ tốn
  chi phí tỉ lệ với các xe bị move chạm vào.

## 4. Lập lịch một phương tiện — `recomputeVehicle` (`schedule.hpp:43`)

Với mỗi chuyến, bắt đầu từ `t = startTime`:

```
với mỗi khách i theo thứ tự:
    t = t + τ(prev, i)            # τ = dist / vận tốc xe/drone
    a_i = max(t, e_i)             # đến sớm thì đợi tới e_i
    t = a_i
returnTime = t + τ(last, 0)
waiting_i  = returnTime − a_i     # hàng nằm trên xe bao lâu trước khi về kho
flightTime = tổng thời gian di chuyển (không tính thời gian đợi e_i)
```

Sau đó tính số liệu thô của xe (cộng dồn qua mọi chuyến):

| Đại lượng | Công thức (thô, trong code) |
|---|---|
| `rawVQ` | Σ_chuyến max(0, load − cap) / cap |
| `rawVD` | Σ_chuyến drone max(0, flightTime − L_D) / L_D |
| `rawVTW` | Σ_khách max(0, a_i − l_i) |
| `rawVW` | Σ_khách max(0, (returnTime − a_i) − L_w) / L_w |

`completionTime` của xe = `returnTime` của chuyến cuối.

**Tương thích tĩnh** `staticCompatible` (`schedule.hpp:18`) — kiểm tra trước khi sinh move, không phụ thuộc lời giải:
- Drone: khách ∈ C2, `q_i ≤ M_D`, thời gian bay khứ hồi `τ^D(0,i) + τ^D(i,0) ≤ L_D`, `τ^D(i,0) ≤ L_w`.
- Truck: `q_i ≤ M_T`, `τ^T(i,0) ≤ L_w`.

## 5. Hàm đánh giá — `aggregateSolutionMetrics` (`evaluate.hpp:26`)

```
C_max  = max_v completionTime_v                       (makespan)
C̃_max = C_max / H,   H = max{1, C_max(s0), max_i l_i}  (tính 1 lần từ nghiệm ban đầu, evaluate.hpp:15)
V_Q  = rawVQ_tổng / n          V_D = rawVD_tổng / n
V_TW = (rawVTW_tổng / H) / n   V_W = rawVW_tổng / n
V_Σ  = V_Q + V_D + V_TW + V_W + (số khách chưa phục vụ)/n

F_λ = C̃_max + λ_Q·V_Q + λ_D·V_D + λ_TW·V_TW + λ_W·V_W + 1000·(chưa phục vụ)/n
```

- Mọi vi phạm được **chuẩn hóa không thứ nguyên** (chia cho cap, L_D, H, L_w) rồi chia n → cộng được với nhau và với C̃_max.
- **Khả thi** ⇔ `V_Σ ≤ 1e-9` **và** không còn khách chưa phục vụ (`feasibility.hpp:11`).
- Đây là **delta evaluation**: chỉ các xe bị move chạm vào mới được `recomputeVehicle`, các xe khác giữ số liệu cache → tổng hợp O(số xe).

## 6. Nghiệm ban đầu — `buildInitialSolution` (`construction.hpp:167`)

1. Tạo lời giải rỗng (mọi xe chưa có chuyến).
2. Sắp khách theo **`l_i` tăng dần** (hạn chót sớm phục vụ trước).
3. Với từng khách, sinh **mọi** vị trí chèn (`generateAllInsertions`, `construction.hpp:34`):
   mọi vị trí trong mọi chuyến của mọi xe tương thích + mở chuyến mới `(0,i,0)` tại mọi vị trí trong chuỗi chuyến.
4. Đánh giá từng vị trí; chia hai nhóm:
   - `feasibleMoves`: khách vừa chèn **không bị trễ** (`a_i ≤ l_i`) → chọn cái cho **makespan nhỏ nhất**;
   - nếu nhóm trên rỗng → `penalizedMoves`, chọn theo thứ tự từ điển `(ΔTW, makespan, quãng đường tăng thêm)`.
5. Tính H từ makespan của s0.

Lưu ý: tiêu chí "không trễ" chỉ xét **khách vừa chèn**, không xét việc chèn có làm trễ khách đứng sau (`construction.hpp:131-139`),
và không xét tải/tầm bay → s0 thường **không khả thi**, việc sửa vi phạm do vòng lặp tabu làm.

## 7. Vòng lặp chính — `adaptiveTabuSearch` (`tabu_search.hpp:84`)

Các comment số `// 11-17`, `// 18`, … trong code ứng với dòng của mã giả Thuật toán 1–2 trong luận văn.

```
current ← s0; λ = (1,1,1,1); tính H
bestFeasible ← current nếu khả thi, ngược lại bestInfeasible ← current
tabuList ← rỗng; hDiv = hStop = 0; iteration = 0

while iteration < N_max  và  thời gian < T_lim  và  (chưa có bestFeasible  hoặc  hStop < H_stop):   # dòng 149
    iteration++
    if hDiv ≥ H_div (=30):                                   # dòng 156 — ĐA DẠNG HÓA
        rr ← RuinRecreate(current)
        if thành công: current ← rr; tabuList.clear()
        hDiv ← 0  (luôn reset kể cả thất bại)
        cập nhật best, hStop; continue

    pool ← BuildCandidatePool(current)                        # dòng 181
    admissible ← { c ∈ pool : không tabu  hoặc  thỏa aspiration }   # dòng 188-192
    if admissible rỗng:                                       # dòng 195
        if pool khác rỗng: cho hết hạn ngay các thuộc tính có hạn sớm nhất, admissible ← toàn bộ pool
        else: ép đa dạng hóa ở vòng sau (hDiv ← H_div); continue
    selected ← SelectBestCandidate(admissible)                # dòng 223
    current ← selected.solution          # LUÔN đi, kể cả khi tệ hơn current
    RegisterTabu(selected.removedAttributes)                  # dòng 233
    improved ← UpdateBestSolutions(current)                   # dòng 236
    if improved: hDiv = hStop = 0  else: hDiv++, hStop++
    (adaptive) cộng điểm cho toán tử vừa dùng
    đếm ràng buộc nào được thỏa ở current                     # dòng 255
    if iteration % 20 == 0: UpdatePenalties(λ)                # dòng 258
trả về bestFeasible (nếu có) hoặc bestInfeasible
```

### "Cải thiện" (`improved`) nghĩa là gì? (`best_solutions.hpp:16`)
- Nếu `current` khả thi và có makespan < `bestFeasible` → cập nhật, `improved = true`.
- Nếu `current` không khả thi: cập nhật `bestInfeasible` nếu tốt hơn theo `(V_Σ, C_max, Dist)`;
  nhưng chỉ tính là `improved` khi **chưa có** nghiệm khả thi nào.
- ⇒ Sau khi đã có nghiệm khả thi, bộ đếm `hDiv`/`hStop` **chỉ được reset khi makespan khả thi tốt nhất giảm**.

### Hai giai đoạn của tìm kiếm
| | Giai đoạn 1: chưa có nghiệm khả thi | Giai đoạn 2: đã có `bestFeasible` |
|---|---|---|
| Chọn thành phần sinh move | Khách vi phạm TW/W nhiều nhất, khách trên chuyến quá tải/quá tầm, + 30% ngẫu nhiên | Khách/chuyến của **xe critical** (xe có completion = makespan) + 30% ngẫu nhiên |
| Chọn move tốt nhất | Từ điển `(V_Σ, C̃_max, Dist)` — **không dùng λ** | Từ điển `(F_λ, V_Σ, C̃_max, Dist)` |
| Aspiration | Tốt hơn `bestInfeasible` | Khả thi và makespan < `bestFeasible` |
| Dừng theo H_stop | Không áp dụng | Có |
