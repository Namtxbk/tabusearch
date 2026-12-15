# MVRPD-TW Tabu Search Solver (C++)

Giải bài toán Multi-Vehicle Routing Problem with Drones and Time Windows (Multi-Trip),
theo đúng pseudocode trong tài liệu `docs/thuat toan tabu search_NAM.pdf`.

## Cấu trúc thư mục

| Thư mục        | Nội dung                                                                 |
|----------------|--------------------------------------------------------------------------|
| (gốc)          | Mã nguồn C++ (`main.cpp`, `*.hpp`), `solver.exe`                        |
| `scripts/`     | Script build + chạy thí nghiệm (`.bat`/`.ps1`), tự `cd` về `codeC`      |
| `data/`        | Bộ instance chạy thí nghiệm (solver chạy mọi `*.json` ở đây)            |
| `data_mau/`    | Instance mẫu lẻ để thử nhanh (`6_5_1.json`, `easy_test.json`, ...)       |
| `benchmark/`   | `result.csv` – bảng benchmark tham chiếu                                |
| `record/`, `logs/` | Log chi tiết từng lần chạy (không commit)                           |
| `report/`      | Báo cáo tổng hợp + script Python tổng hợp/sinh bảng                     |
| `docs/`        | Tài liệu giải thích thuật toán, tóm tắt code, PDF thuật toán            |
| `phan_bien/`   | Tài liệu chuẩn bị bảo vệ / phản biện                                    |
| `latex/`       | Luận văn (`11_03_2026/`), slide (`slide/`), bản nháp cũ                 |

## Cấu trúc file (theo 16 phần trong tài liệu)

| File                        | Nội dung                                                              |
|------------------------------|-------------------------------------------------------------------------|
| `instance.hpp`               | Đọc Instance từ JSON (tương thích `instance.py`)                       |
| `solution.hpp`                | Customer/Trip/Vehicle/Solution/PenaltyWeights (mục 1)                  |
| `schedule.hpp`                | STATIC_COMPATIBLE (mục 2) + RECOMPUTE_VEHICLE (mục 3)                  |
| `evaluate.hpp`                | EVALUATE_SOLUTION — đo vi phạm, makespan, penalized objective (mục 4)  |
| `feasibility.hpp`             | isFeasible + BETTER_INFEASIBLE (mục 5)                                 |
| `move.hpp`                    | Định nghĩa Move + thuộc tính tabu (mục 6, 9)                           |
| `operators.hpp`               | 6 toán tử lân cận: Relocate, Or-opt(2), Swap, 2-opt, Cross-trip, Trip-relocate (mục 6) + APPLY_MOVE |
| `evaluate_move.hpp`           | EVALUATE_MOVE — áp dụng tạm thời, kiểm tra cấu trúc, trích tabu attrs (mục 8) |
| `select_components.hpp`       | SELECT_SEARCH_COMPONENTS (mục 7)                                       |
| `tabu.hpp`                    | Tabu tenure, IS_TABU, REGISTER_TABU (mục 9) + Aspiration (mục 10)      |
| `select_move.hpp`             | SELECT_BEST_CANDIDATE (mục 11)                                         |
| `strategic_oscillation.hpp`   | UPDATE_PENALTIES — Strategic Oscillation (mục 12)                      |
| `best_solutions.hpp`          | UPDATE_BEST_SOLUTIONS + stagnation counters (mục 13)                   |
| `construction.hpp`            | Init solution (construction heuristic) + hàm insertion dùng chung      |
| `ruin_recreate.hpp`           | Ruin & Recreate (mục 14)                                                |
| `candidate_pool.hpp`          | BUILD_CANDIDATE_POOL (mục 15) + 4 chế độ sinh lân cận all/random/seq/adaptive |
| `operator_weights.hpp`        | Trọng số chọn toán tử + hàm cập nhật trọng số (chế độ adaptive)        |
| `tabu_search.hpp`             | ADAPTIVE_TABU_SEARCH — vòng lặp chính (mục 16)                         |
| `main.cpp`                    | Entry point: đọc tham số dòng lệnh, chạy solver, ghi record/report     |
| `scripts/run_all.bat`         | Build + chạy tất cả `data/` (chế độ all)                              |
| `scripts/run_compare.bat`     | Build + chạy so sánh 3 chế độ all / random / seq                       |
| `scripts/run_seq_random.ps1`  | Thí nghiệm luận văn: seq vs random, 5 seed, chạy đến điều kiện dừng H_stop |
| `scripts/run_time_limit.ps1`  | Thí nghiệm luận văn: seq vs random, 5 seed, ngân sách thời gian T_lim = C·n² |
| `report/tong_hop_seq_random.py` | Tổng hợp 10 report seq/random thành bảng so sánh tổng (+ CSV)          |
| `report/tong_hop_theo_nhom.py`  | Tổng hợp 10 report seq/random theo nhóm kích thước n (6, 10, 12, 20, 50, 100) |
| `report/sinh_phu_luc_A.py`    | Sinh lại Phụ lục A của luận văn từ các report                          |
| `json.hpp`                    | Thư viện nlohmann/json (single header, MIT license)                    |

## Build (MSYS2/MinGW hoặc Linux g++)

PowerShell (Windows, MSYS2 ucrt64), chạy trong thư mục `codeC`:
```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
g++ -std=c++17 -O2 -static main.cpp -o solver.exe
```

Linux / Git Bash:
```bash
g++ -std=c++17 -O2 -Wall -Wextra -o solver main.cpp
```

## Chạy

```bash
./solver [path_to_instance.json] [override_max_wait] [--mode=...] [--sample=N] [--seed=N] [--iter=N] [--time=S] [--time-coef=C] [--hstop=N]
```

- Không truyền file: chạy **tất cả** file `*.json` trong thư mục `data/`.
- `override_max_wait` (tuỳ chọn, số thực): override tạm giá trị L_w để test/debug —
  bỏ qua nếu không truyền, solver dùng trường `"max_wait"` trong JSON (mặc định 3600).
- Các tuỳ chọn `--...` đặt ở vị trí nào cũng được:

| Tuỳ chọn | Ý nghĩa | Mặc định |
|---|---|---|
| `--mode=all\|random\|seq\|adaptive` | Cách sinh lân cận (xem mục bên dưới) | `all` |
| `--sample=N` | Số move tối đa lấy mẫu ngẫu nhiên từ toán tử được chọn (chỉ dùng cho `random`/`seq`/`adaptive`; `0` = lấy hết) | `100` |
| `--aos-seg=N` | `adaptive`: số vòng lặp mỗi đoạn trước khi cập nhật trọng số | `100` |
| `--aos-r=R` | `adaptive`: hệ số phản ứng r ∈ [0,1] | `0.1` |
| `--aos-scores=a,b,c` | `adaptive`: điểm thưởng σ1, σ2, σ3 (xem mục chế độ adaptive) | `33,9,1` |
| `--seed=N` | Seed ngẫu nhiên | `42` |
| `--iter=N` | Số vòng lặp tối đa | `2000` |
| `--time=S` | Giới hạn thời gian cho mỗi instance (giây) | không giới hạn |
| `--time-coef=C` | Giới hạn thời gian theo kích thước: `T_lim = C · n²` giây, n = số khách của instance. Ghi đè `--time` | tắt |
| `--hstop=N` | Số vòng liên tiếp không cải thiện để dừng (H_stop). `0` = tắt, solver chạy hết `T_lim` | `5000` |

Kết quả:
- `record/<instance>_<tag>_<ngay-gio>.txt`: chi tiết từng instance (debug log, lời giải, validator).
  Ở chế độ `random`/`seq`/`adaptive` có thêm dòng `Operator usage`, tức số vòng lặp mà mỗi toán tử được dùng.
  Riêng `adaptive` có thêm bảng trọng số cuối cùng của từng toán tử (cũng in trong phần chi tiết của report).
- `report/report_<tag>_<ngay-gio>.txt`: bảng tổng hợp tất cả instance của lần chạy đó
  (dòng đầu ghi chế độ, sample, seed, iter, time).
- Thông số thời gian trong report:

  | Thông số | Ý nghĩa |
  |---|---|
  | `Time(s)` | Thời gian chạy thuật toán của instance, từ lúc bắt đầu đến khi dừng |
  | `T_first(s)` | Thời điểm có lời giải hợp lệ đầu tiên |
  | `T_best(s)` / `Iter_best` | Thời điểm / vòng lặp tìm ra lời giải hợp lệ tốt nhất, tức thời gian ra kết quả |

  Phần `THONG KE THOI GIAN` ở đầu report tổng hợp `Time`, `T_first` và `T_best` của tất cả instance
  trong lần chạy: tổng, trung bình, nhỏ nhất, lớn nhất (kèm tên instance). Nó cũng ghi thời gian thực tế
  của cả lần chạy, gồm cả đọc dữ liệu và ghi file. `T_first` và `T_best` chỉ tính trên các instance có lời giải hợp lệ.
- `<tag>` gồm chế độ, sample và seed, ví dụ `all_seed42` hay `seq_sample100_seed3`.
  Khi dùng `--time-coef` hoặc `--hstop` khác mặc định, tag có thêm `_tc<C>` / `_hs<N>`,
  ví dụ `seq_sample1000_tc0.002_hs0_seed1`.
  Nhờ vậy các lần chạy khác seed/sample trong cùng 1 phút không ghi đè file của nhau.

## Lệnh chạy mẫu (PowerShell, trong thư mục `codeC`)

Tất cả lệnh dưới đây cần build `solver.exe` trước (xem mục Build). Muốn dùng trong Git Bash
thì thay `.\solver.exe` bằng `./solver.exe` và `data\` bằng `data/`.

### 1. Chạy cơ bản (chế độ gốc `all`)

```powershell
# Chạy tất cả file trong data\
.\solver.exe

# Chạy 1 file
.\solver.exe data\10.10.1.json

# Chạy 1 file với L_w = 400 (override max_wait)
.\solver.exe data\10.10.1.json 400

# Đặt số vòng lặp và giới hạn thời gian
.\solver.exe data\50.10.1.json --iter=5000 --time=60
```

### 2. Chế độ chọn toán tử ngẫu nhiên (`random`)

```powershell
# 1 file
.\solver.exe data\50.10.1.json --mode=random --sample=1000 --time=3000 --iter=1000000000

# Tất cả data\
.\solver.exe --mode=random --sample=10000 --time=3000 --iter=1000000000
```

### 3. Chế độ tuần tự (`seq`)

```powershell
# 1 file
.\solver.exe data\50.10.1.json --mode=seq --sample=1000 --time=3000 --iter=1000000000

# Tất cả data\
.\solver.exe --mode=seq --sample=1000 --time=3000 --iter=1000000000
```

### 4. So sánh 3 chế độ với cùng ngân sách thời gian

```powershell
# Cách 1: dùng script có sẵn (tự build + chạy cả 3 chế độ trên tất cả data\)
.\scripts\run_compare.bat

# Cách 2: chạy tay trên 1 file
foreach ($m in "all", "random", "seq") {
    .\solver.exe data\50.10.1.json --mode=$m --sample=1000 --time=3000 --iter=1000000000
}
```

### 5. Chạy nhiều seed (để lấy trung bình / tốt nhất)

```powershell
# seq với seed 1..5 trên tất cả data\
foreach ($s in 1..5) {
    .\solver.exe --mode=seq --sample=1000 --seed=$s --time=3000 --iter=1000000000
}

# Cả random và seq, seed 1..5, trên 1 file
foreach ($m in "random", "seq") {
    foreach ($s in 1..5) {
        .\solver.exe data\50.10.1.json --mode=$m --sample=1000 --seed=$s --time=3000 --iter=1000000000
    }
}
```

### 6. Thử các kích thước mẫu `--sample` khác nhau

```powershell
foreach ($n in 50, 100, 200, 0) {   # 0 = lấy hết move của toán tử được chọn
    .\solver.exe data\50.10.1.json --mode=seq --sample=$n --time=3000 --iter=1000000000
}
```

### 7. Chế độ trọng số thích nghi (`adaptive`)

```powershell
# Tham số mặc định (seg=100, r=0.1, scores=33,9,1)
.\solver.exe data\50.10.1.json --mode=adaptive --sample=1000 --time=300 --iter=1000000000

# Tất cả data\
.\solver.exe --mode=adaptive --sample=1000 --time=300 --iter=1000000000

# Đổi tham số cập nhật trọng số
.\solver.exe data\50.10.1.json --mode=adaptive --sample=1000 --aos-seg=50 --aos-r=0.2 --aos-scores=20,5,1 --time=300 --iter=1000000000

# Thử nhiều hệ số phản ứng r
foreach ($r in 0.05, 0.1, 0.2, 0.5) {
    .\solver.exe data\50.10.1.json --mode=adaptive --sample=1000 --aos-r=$r --time=300 --iter=1000000000
}
```

Lưu ý: tên file record/report chỉ ghi mode, sample và seed, không ghi tham số AOS. Khi thử nhiều bộ tham số
AOS, hãy xem dòng `Tham so AOS` ở đầu mỗi report để phân biệt các lần chạy.

### 8. Thí nghiệm của luận văn (Chương 5): seq vs random

Nếu PowerShell chặn chạy script, gõ trước: `Set-ExecutionPolicy -Scope Process Bypass`.
Các lệnh tổng hợp cần Python 3.

**a) Chạy đến điều kiện dừng H_stop** (Bảng 5.4–5.7 và Phụ lục A):

```powershell
.\scripts\run_seq_random.ps1 -TimeLimit 3000           # 10 tiến trình song song: seq/random × seed 1..5
.\scripts\run_seq_random.ps1 -TimeLimit 3000 -Sequential   # chạy lần lượt, thời gian đo chính xác hơn
```

Script tự build, chạy `--mode=seq|random --sample=1000 --iter=1000000000`, rồi gọi
`report\tong_hop_seq_random.py` và `report\sinh_phu_luc_A.py`. **Lưu ý:** `sinh_phu_luc_A.py` ghi đè
`latex\11_03_2026\Chuong\Phu_luc_A.tex` bằng report mới nhất. Mặc định của script là `-TimeLimit 20`;
số liệu trong luận văn dùng `-TimeLimit 3000` (thực tế không instance nào chạm tới, solver dừng theo H_stop = 5000).

Tách kết quả theo nhóm kích thước n (bảng chi tiết của Bảng 5.4):

```powershell
python report\tong_hop_theo_nhom.py "" 2026-11-03_10
```

Tham số thứ 2 là tiền tố ngày-giờ trong tên report, dùng để chọn đúng lần chạy (ở đây là lần chạy 3000 s
ngày 03/11 lúc 10h). Bỏ trống thì script lấy report mới nhất khớp tag.

**b) Ngân sách thời gian giới hạn `T_lim = C · n²`** (Mục 5.7, Bảng 5.8–5.9):

```powershell
.\scripts\run_time_limit.ps1                         # C = 0.002 và 0.001, seed 1..5 (~25 phút)
.\scripts\run_time_limit.ps1 -Coefs 0.002 -Seeds 1,2,3
python report\tong_hop_theo_nhom.py _tc0.002_hs0
python report\tong_hop_theo_nhom.py _tc0.001_hs0
```

- Mỗi lần chạy dùng `--time-coef=C --hstop=0`: tắt H_stop để seq và random dùng đúng cùng ngân sách thời gian.
  Với C = 0.002, T_lim = 0.072 / 0.2 / 0.288 / 0.8 / 5 / 20 s cho n = 6 / 10 / 12 / 20 / 50 / 100.
- Mỗi tiến trình được gắn cố định vào 1 nhân P (logical 0, 2, …, 10 của i5-13500), tối đa 6 tiến trình
  cùng lúc, để thời gian chạy giữa các lần như nhau. Máy khác thì đổi tham số `-Cores`.
- Vì kết quả phụ thuộc thời gian, chạy trên máy khác hoặc khi máy đang bận sẽ cho số liệu hơi khác.
- Tiến độ từng lần chạy xem trong `logs\<mode>_tc<C>_seed<S>.log`.

Kết quả của `tong_hop_theo_nhom.py`: `report\theo_nhom<tag>_<ngày giờ>.md` và `.csv` (tag rỗng → `theo_nhom_day_du_<ngày giờ>`; ngày giờ `YYYY-MM-DD_HH-MM` lấy từ report mới nhất được dùng). Ý nghĩa các cột:

| Cột | Ý nghĩa |
|---|---|
| `Inst_tinh_tong` | Số instance mà cả 10 lần chạy (2 chế độ × 5 seed) đều có lời giải hợp lệ. Chỉ các instance này được tính vào tổng makespan và gap, để 2 chế độ so trên cùng tập instance |
| `Seq/Rnd_lan_tot_nhat` | Tổng makespan của nhóm ở lần chạy có tổng nhỏ nhất trong 5 lần |
| `Seq/Rnd_trung_binh` | Trung bình tổng makespan của nhóm qua 5 lần |
| `Tong_gap_best/avg(%)` | Tổng gap của các instance trong nhóm, gap = (seq − random) / seq × 100; dương = random tốt hơn |
| `Seq/Rnd_time(s)` | Tổng thời gian giải các instance của nhóm trong 1 lần chạy, trung bình 5 lần |
| `Seq/Rnd_lan_khong_hop_le` | Số lần chạy không tìm được lời giải hợp lệ (trên 5 × số instance của nhóm) |
| `Rnd_T/H/Th_best/avg` | Số instance random Thắng / Hòa / Thua seq, theo lời giải tốt nhất / trung bình |

Cuối file `.md` liệt kê các instance bị loại khỏi tổng và số lần không hợp lệ của từng chế độ.

## Các chế độ sinh lân cận (`--mode`)

Ở cả 3 chế độ, tập khách/trip được xét vẫn chọn bằng `SELECT_SEARCH_COMPONENTS`. Các bước sau đó
cũng giữ nguyên: lọc tabu + aspiration, chọn move tốt nhất, Strategic Oscillation và Ruin & Recreate.
3 chế độ chỉ khác nhau ở bước sinh candidate pool (`candidate_pool.hpp`):

| Chế độ | Mỗi vòng lặp |
|---|---|
| `all` | Chạy **cả 6 toán tử** (Relocate, Or-opt(2), Swap, 2-opt, Cross-trip, Trip-relocate), đánh giá toàn bộ move sinh ra (phiên bản gốc). |
| `random` | Chọn **ngẫu nhiên 1 toán tử**, sinh move của toán tử đó rồi lấy mẫu ngẫu nhiên tối đa `--sample` move để đánh giá. |
| `seq` | Chọn toán tử **tuần tự xoay vòng** theo số vòng lặp: Relocate → Or-opt(2) → Swap → 2-opt → Cross-trip → Trip-relocate → Relocate…, rồi lấy mẫu ngẫu nhiên tối đa `--sample` move như `random`. |
| `adaptive` | Chọn toán tử **theo trọng số** (roulette wheel, xác suất tỉ lệ với trọng số); trọng số tự cập nhật theo hiệu quả của toán tử. Lấy mẫu `--sample` move như `random`. |

- `random` và `seq` dùng chung cách lấy mẫu, chỉ khác cách chọn toán tử, nên so sánh được trực tiếp với nhau.
- Nếu toán tử được chọn không sinh được candidate hợp lệ nào, solver chuyển sang toán tử khác
  ngay trong vòng đó: ngẫu nhiên với `random`, toán tử kế tiếp với `seq`, rút roulette trong các toán tử còn lại với `adaptive`.

### Chế độ `adaptive`: cập nhật trọng số chọn toán tử (`operator_weights.hpp`)

Cách làm giống ALNS (Ropke & Pisinger, 2006):

1. Ban đầu mọi toán tử có trọng số `w_i = 1`. Mỗi vòng chọn toán tử i với xác suất `p_i = w_i / Σ w`.
2. Sau khi thực hiện move, toán tử vừa dùng được cộng điểm:

   | Kết quả của move | Điểm |
   |---|---|
   | Tạo ra nghiệm tốt nhất mới | σ1 = 33 |
   | Tốt hơn nghiệm hiện tại (ít vi phạm hơn, hoặc cùng vi phạm mà makespan nhỏ hơn) | σ2 = 9 |
   | Chỉ được thực hiện, không cải thiện | σ3 = 1 |

3. Sau mỗi đoạn `--aos-seg` vòng, cập nhật trọng số của các toán tử đã được dùng trong đoạn:
   `w_i ← (1 − r)·w_i + r·(tổng điểm_i / số lần dùng_i)`, với chặn dưới `w_i ≥ 0.05` để toán tử
   không bao giờ bị loại hẳn. Sau đó reset điểm của đoạn.

Các hàm chính, dùng lại được nếu sau này muốn đổi cách thưởng điểm:
- `OperatorWeights::selectOperator(rng)`: chọn 1 toán tử theo trọng số.
- `OperatorWeights::recordOutcome(op, outcome)`: cộng điểm, tự gọi `updateWeights()` khi hết đoạn.
- `OperatorWeights::updateWeights()`: công thức cập nhật trọng số ở bước 3.
- Chỗ quyết định `outcome` của mỗi move nằm trong vòng lặp chính ở `tabu_search.hpp`.

### So sánh 3 chế độ: `scripts\run_compare.bat`

Nhấp đúp `scripts\run_compare.bat`, hoặc gõ `scripts\run_compare.bat` trong terminal. Script sẽ build `solver.exe`
rồi lần lượt chạy `all`, `random`, `seq` trên toàn bộ `data/`, mỗi chế độ ra 1 file
`report/report_<tag>_...txt`. Các tham số chỉnh ở đầu file:

```bat
set TIME_LIMIT=30
set ITER=1000000000
set sample=1000
set SEED=42
```

- `TIME_LIMIT`: số giây cho mỗi instance, dùng chung cho cả 3 chế độ.
- `ITER`: đặt rất lớn để solver dừng theo thời gian.
- `SAMPLE`, `SEED`: giống `--sample`, `--seed`.

Lưu ý khi đánh giá kết quả:
- **So sánh theo cùng thời gian, không theo cùng số vòng lặp.** Mỗi vòng của `all` đánh giá nhiều move hơn hẳn,
  nên cùng số vòng thì `all` sẽ tốn thời gian gấp nhiều lần. Vì vậy script dùng `--time` chung và `--iter` rất lớn.
- `random`/`seq` có thể dừng trước `TIME_LIMIT` vì điều kiện dừng: 5000 vòng liên tiếp không cải thiện
  (`stoppingStagnation` trong `main.cpp`). Điều kiện này **chỉ áp dụng khi đã tìm được nghiệm hợp lệ**.
  Khi chưa có nghiệm hợp lệ, solver chạy tiếp đến khi hết `--time` hoặc `--iter`, nên instance khó
  có thể chạy hết toàn bộ `TIME_LIMIT`.
- `benchmark/result.csv` (benchmark) là lời giải của bài toán **không có khung thời gian**: thời gian xe chỉ tính
  quãng đường / vận tốc, không xét [open, close]. Vì vậy makespan của solver (có TW) bằng hoặc lớn hơn
  benchmark là bình thường; benchmark chỉ dùng làm mốc tham khảo.
- Kết quả phụ thuộc seed. Nên chạy vài seed (ví dụ `--seed=1` … `--seed=5`) rồi lấy trung bình / tốt nhất.
- Có thể thử thêm vài giá trị `--sample` (50, 100, 200) để xem ảnh hưởng của kích thước mẫu.

## Lưu ý quan trọng về instance mẫu `data_mau/6_5_1.json`

Đã verify với `benchmark/result.csv` (benchmark thực tế): solver cho `Makespan = 699.6657`,
khớp gần khít với đáp án chuẩn `Cost = 699.6656534991815` (route truck giống hệt
`[0,2,0]`; route drone khác cách chia trip nhưng phục vụ đúng tập khách và cho
makespan tương đương).

## Các bug quan trọng đã phát hiện & sửa trong quá trình test với dữ liệu thực tế

1. **`drone_range` ("Endurance fixed time") là GIỚI HẠN THỜI GIAN BAY (giây),
   KHÔNG PHẢI giới hạn quãng đường.** Tài liệu PDF mô tả mô hình "range" đơn giản
   (so khoảng cách), nhưng dữ liệu benchmark thực tế dùng mô hình "endurance"
   (so thời gian bay = quãng đường / vận tốc). Đã sửa `staticCompatible`
   (schedule.hpp) và vi phạm `V_D` (evaluate.hpp) để so sánh `flightTime`
   thay vì `travelDistance`. Trip có thêm trường `flightTime` (solution.hpp).

2. **Đơn vị thời gian toàn hệ thống là GIÂY, không phải phút.**
   `max_wait` (L_w) mặc định phải là **3600** (= 60 phút), không phải 60 như
   `instance.py` gợi ý (file đó tính bằng phút cho mục đích khác). Xác nhận từ
   cột `Waiting time limit = 3600` trong `benchmark/result.csv`. Đã sửa mặc định trong
   `instance.hpp`. Nếu JSON của em không có trường `"max_wait"`, solver dùng
   3600 — đúng theo mọi instance trong bộ benchmark (README dự án ghi rõ
   "L_w = 60 phút cho tất cả các instance").

3. **`evaluateSolution` không hề kiểm tra thiếu khách hàng.** Trước đây, nếu
   quá trình construction/insertion chỉ chèn được 1/6 khách (do static
   incompatibility ở bug #1+#2 gây ra), solver vẫn báo "Feasible: YES" với
   `Total violation: 0` vì hàm này chỉ tính V_Q/V_D/V_TW/V_W, không đếm số
   khách còn thiếu. Đã thêm `Solution::unassignedCount` — `isFeasible()` giờ
   yêu cầu cả `totalViolation <= epsilon` VÀ `unassignedCount == 0`. Số khách
   thiếu cũng được cộng vào `totalViolation` (đã chuẩn hoá theo n) và phạt rất
   nặng (hệ số 1000) trong `penalizedObjective` để Tabu Search luôn ưu tiên
   phục vụ đủ khách trước khi tối ưu makespan.

**File đính kèm `benchmark/result.csv`**: bảng benchmark đầy đủ (nhiều instance khác nhau,
mỗi instance có thể có nhiều dòng lời giải tối ưu tương đương) — dùng để so
sánh `Makespan` solver tìm được với cột `Cost [minute]` cho cùng `Problem`.
Lưu ý: cột 13 = `Truck paths`, cột 14 = `Drone paths` (dễ đọc nhầm ngược).

Với instance này, khoảng cách giữa depot và khách hàng rất lớn (hàng nghìn đơn vị)
so với vận tốc (~15-31 đơn vị/giây) — sau khi sửa 2 bug trên, mọi khách hàng đều
tìm được phương tiện tương thích và solver đạt nghiệm khả thi hoàn toàn.

## Trạng thái implementation

Đã hoàn thành đầy đủ 16 phần theo "Thứ tự code cần hoàn thành" ở cuối tài liệu.
Cách tiếp cận hiện tại là **deep-copy + tính lại toàn bộ nghiệm sau mỗi move**
(đúng khuyến nghị "Ở phiên bản đầu tiên" của tài liệu) — CHƯA tối ưu bằng
incremental evaluation (chỉ tính lại phương tiện/trip bị ảnh hưởng ở mức move
generation, dù RECOMPUTE_VEHICLE đã hỗ trợ `firstAffectedTrip` để làm việc này
khi cần tối ưu tốc độ sau).

### Các điểm em nên tự kiểm tra / tinh chỉnh thêm

1. **Tham số** `TabuSearchParams` trong `tabu_search.hpp` (Nmax, Tlim, HStop,
   HDiv, tau0, segment length, ruin rate) đang để giá trị thử nghiệm ban đầu
   theo mục 12 tài liệu — em có thể chỉnh qua `struct TabuSearchParams` hoặc
   thêm parser tham số dòng lệnh.
2. **Hiệu năng**: với instance lớn, độ phức tạp sinh move (đặc biệt Swap —
   O(n²) cặp khách, và Cross-trip — O(số trip² × độ dài trip²)) có thể chậm.
   Nên áp dụng candidate limiting mạnh hơn (mục 7) khi scale lên.
3. **SELECT_SEARCH_COMPONENTS / Ruin selection** dùng ngẫu nhiên (`std::mt19937`)
   — seed cố định trong `TabuSearchParams::randomSeed` để tái lập kết quả khi debug.
