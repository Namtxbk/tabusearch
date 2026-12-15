# 07. Lý thuyết nền để bảo vệ (bổ sung phần "vì sao", không chỉ "code làm gì")

Các file 01–06 giải thích **code chạy thế nào**. File này bổ sung **lý thuyết nền** đứng sau các lựa chọn thiết kế —
dùng khi giám khảo hỏi kiểu "cơ sở lý thuyết của...", "vì sao phương pháp này đúng/được chấp nhận trong lý thuyết tối ưu",
chứ không hỏi chi tiết dòng code. Tài liệu tham khảo dùng đúng các khóa `\cite{}` đã có trong
`latex/11_03_2026/Danh_sach_tai_lieu_tham_khao.bib` và đúng nội dung đã viết ở `2_Co_so_ly_thuyet.tex` — file này
diễn giải lại dưới dạng dễ nói miệng + hỏi-đáp, không thêm claim mới ngoài luận văn.

---

<a id="1"></a>
## 1. Phân loại phương pháp giải bài toán tối ưu tổ hợp

| Nhóm | Đặc điểm | Ví dụ | Áp dụng được cho MVRPD-TW? |
|---|---|---|---|
| **Chính xác** (exact) | Đảm bảo tìm tối ưu toàn cục, nhưng thời gian tăng theo hàm mũ với kích thước bài toán (NP-hard) | Nhánh-cận, nhánh-cắt, sinh cột, quy hoạch động | Chỉ với instance rất nhỏ (n ≤ ~10-15); không khả thi cho bộ test của đồ án (n đến 100) |
| **Heuristic xây dựng** | Xây 1 lời giải nhanh theo quy tắc tham lam, không tìm kiếm thêm | Greedy insertion, nearest neighbor | Dùng làm nghiệm ban đầu (`construction.hpp`) |
| **Tìm kiếm cục bộ** (local search) | Xuất phát từ 1 lời giải, lặp đi lặp lại cải thiện bằng lân cận, dừng khi không còn cải thiện (local optimum) | Hill-climbing, 2-opt thuần | Dễ kẹt ở cực tiểu địa phương do không gian tìm kiếm nhiều ràng buộc |
| **Metaheuristic** | Khung tổng quát điều khiển tìm kiếm cục bộ để thoát cực tiểu địa phương, không đảm bảo tối ưu nhưng cho lời giải tốt trong thời gian chấp nhận được | Tabu Search, Simulated Annealing, Genetic Algorithm, ALNS | **Lựa chọn của đồ án: Tabu Search** |

**Câu trả lời mẫu nếu được hỏi "vì sao không giải chính xác":** bài toán VRP là NP-khó (Mục 2 bên dưới), MVRPD-TW
là mở rộng còn phức tạp hơn (nhiều loại phương tiện, đa chuyến, makespan); với n lên đến 100 khách, không gian lời
giải quá lớn để duyệt chính xác trong thời gian hữu hạn, nên bắt buộc dùng metaheuristic.

---

<a id="2"></a>
## 2. Vì sao VRP (và do đó MVRPD-TW) là NP-khó

Lập luận chuẩn (Lenstra & Rinnooy Kan, 1981 — `\cite{lenstra1981complexity}`, đã trích trong `2_Co_so_ly_thuyet.tex`):

1. Nếu bài toán chỉ có **1 phương tiện** và bỏ mọi ràng buộc tải/cửa sổ thời gian, VRP suy biến đúng thành bài toán
   **người bán hàng du lịch (TSP)**: tìm 1 chu trình đi qua tất cả khách với chi phí nhỏ nhất.
2. TSP đã được chứng minh **NP-khó** (quy dẫn từ bài toán chu trình Hamilton, vốn NP-đầy đủ).
3. Vì TSP là **trường hợp riêng** của VRP, nên nếu VRP giải được trong thời gian đa thức thì TSP cũng giải được
   trong thời gian đa thức — mâu thuẫn với P ≠ NP (giả thuyết chuẩn). Do đó VRP cũng NP-khó.
4. MVRPD-TW của đồ án **chứa VRP cổ điển như một trường hợp đặc biệt** (bỏ drone, bỏ đa chuyến, đổi mục tiêu
   makespan thành tổng quãng đường vẫn còn ràng buộc tải/cửa sổ thời gian) → MVRPD-TW NP-khó ít nhất bằng VRP,
   trực giác còn khó hơn vì thêm biến "loại phương tiện" và "số chuyến mỗi phương tiện".

**Hệ quả thực tế cần nói rõ khi bảo vệ:** NP-khó không có nghĩa là *không giải được*, mà là *không có thuật toán nào
đã biết giải được trong thời gian đa thức trong trường hợp xấu nhất*. Với instance cỡ thực tế, metaheuristic như
Tabu Search vẫn tìm được lời giải tốt (không đảm bảo tối ưu) trong thời gian giây/phút.

---

<a id="3"></a>
## 3. Khung lý thuyết của Tabu Search (Glover 1986, Glover & Laguna 1997)

### 3.1 Local search và cực tiểu địa phương

Một lời giải $s$ có tập lân cận $\mathcal{N}(s)$ — tập các lời giải lấy được từ $s$ bằng **1 move**. Local search
thuần (hill-climbing) chỉ di chuyển sang lân cận **tốt hơn** $s$, nên dừng ngay khi $s$ tốt hơn mọi lân cận của nó —
đó là **cực tiểu địa phương** (local optimum), có thể rất xa cực tiểu toàn cục trên không gian lời giải lớn nhiều
ràng buộc như MVRPD-TW.

### 3.2 Ý tưởng cốt lõi của Tabu Search: chấp nhận bước đi xấu đi + bộ nhớ ngắn hạn

TS phá vỡ giới hạn của hill-climbing bằng cách **luôn di chuyển sang lời giải tốt nhất trong lân cận, kể cả khi nó
tệ hơn lời giải hiện tại** (đây chính là `select_move.hpp` — move tốt nhất trong `admissiblePool` luôn được thực
hiện). Nếu chỉ dừng ở đó, thuật toán sẽ dao động vô hạn giữa 2-3 lời giải tốt nhất lân cận nhau (gọi là *cycling*).
Glover giải quyết bằng **bộ nhớ ngắn hạn**: lưu lại các thuộc tính của những bước đi vừa thực hiện vào **danh sách
Tabu**, và cấm đảo ngược chúng trong một số vòng lặp (**tenure**). Đây là điểm khác biệt lý thuyết cốt lõi so với
Simulated Annealing (SA chấp nhận xấu đi theo xác suất ngẫu nhiên phụ thuộc nhiệt độ, không có bộ nhớ lịch sử các
bước đi) — xem bảng so sánh ở Mục 6.

### 3.3 Vì sao cấm theo *thuộc tính* (attribute) thay vì cấm cả lời giải

Lưu toàn bộ lời giải đã thăm để tránh lặp lại là đúng về mặt lý thuyết nhưng **không khả thi bộ nhớ** (không gian
lời giải của MVRPD-TW là tổ hợp của permutation nhiều chuyến × nhiều phương tiện). Glover đề xuất chỉ lưu
**thuộc tính** (attribute) của move — ví dụ 1 cạnh `(xe, from, to)` vừa bị phá — và cấm *mọi* lời giải tái tạo lại
thuộc tính đó, bất kể lời giải cụ thể là gì. Đánh đổi: nhanh/gọn nhưng **cấm nhầm** cả những lời giải tốt chưa từng
được thăm (vì nhiều lời giải khác nhau có thể cùng chứa 1 thuộc tính). Đây là lý do lý thuyết cho sự tồn tại của
**tiêu chí mong đợi (aspiration)** ở Mục 3.4 — để "gỡ" oan cho các lời giải bị cấm nhầm nhưng thực sự tốt.

### 3.4 Các loại tiêu chí mong đợi (aspiration) trong lý thuyết gốc — không chỉ loại code đang dùng

Glover & Laguna (1997) liệt kê nhiều loại aspiration, code chỉ cài loại đầu tiên:

1. **Aspiration by objective** (code đang dùng — `tabu_search.hpp`): chấp nhận move bị tabu nếu nó tạo ra lời giải
   **tốt hơn lời giải tốt nhất từng tìm được** (vì không thể "hối hận" khi vừa phá kỷ lục).
2. Aspiration by search direction: chấp nhận nếu hướng cải thiện phù hợp với xu hướng tìm kiếm gần đây.
3. Aspiration by default: khi toàn bộ lân cận đều bị tabu, nới lỏng tabu cho move ít "tệ" nhất (đồ án có cơ chế
   tương tự ở bước "nới tabu khi admissiblePool rỗng" — Phần 6.2 trong `chuan_bi_bao_ve.txt`).

**Nếu bị hỏi "có những loại aspiration nào, sao chỉ dùng 1 loại":** trả lời thẳng — aspiration by objective là loại
phổ biến nhất, dễ cài đặt, và đủ hiệu quả với quy mô bài toán của đồ án; các loại khác (search direction) phức tạp
hơn và không có bằng chứng cải thiện rõ rệt để đánh đổi chi phí cài đặt.

---

<a id="4"></a>
## 4. Intensification và Diversification — khung lý thuyết tổng quát

Đây là cặp khái niệm trung tâm của mọi metaheuristic hiện đại (Glover & Laguna, 1997), nên giám khảo hay hỏi thẳng
"cơ chế intensification/diversification của em là gì":

- **Intensification** (khai thác sâu vùng tốt): tìm kiếm chi tiết xung quanh các lời giải tốt đã biết.
  Trong đồ án: `selectSearchComponents` tập trung vào khách/trip của **xe critical** khi đã có nghiệm khả thi
  (Mục 4.2 trong `chuan_bi_bao_ve.txt`) — chỉ đào sâu đúng chỗ quyết định makespan.
- **Diversification** (mở rộng sang vùng mới): tránh kẹt mãi trong 1 vùng hẹp của không gian tìm kiếm.
  Trong đồ án: **Ruin & Recreate** (Mục 5 bên dưới) kích hoạt sau `H_div = 30` vòng không cải thiện, xóa tabu list
  để "khởi động lại" có kiểm soát.
- **Strategic Oscillation** (Mục 5.1) là cơ chế **kết hợp cả hai cùng lúc**: cho phép tìm kiếm dao động qua lại biên
  giới khả thi/không khả thi của không gian lời giải, vừa khai thác (tối ưu makespan trong vùng khả thi) vừa đa
  dạng hóa (đi qua vùng không khả thi để tìm đường tắt sang vùng khả thi khác tốt hơn).

---

<a id="5"></a>
## 5. Cơ sở lý thuyết của 2 cơ chế bổ trợ

### 5.1 Strategic Oscillation (Glover, trong `\cite{glover1997tabu}`; áp dụng cho VRPTW bởi Cordeau, Laporte, Mercier 2001 — `\cite{cordeau2001unified}`)

Ý tưởng gốc: thay vì giữ tìm kiếm **luôn luôn trong vùng khả thi** (cách làm của local search cổ điển, dễ bị kẹt vì
vùng khả thi có thể hẹp và rời rạc), Strategic Oscillation đưa vi phạm ràng buộc vào hàm mục tiêu dưới dạng **phạt
có hệ số λ điều chỉnh động**, cho phép tìm kiếm **"dao động" qua lại ranh giới khả thi/không khả thi**. Khi 1 ràng
buộc bị vi phạm quá thường xuyên, tăng λ tương ứng để ép tìm kiếm quay lại vùng khả thi (tăng áp lực); khi ràng buộc
luôn được thỏa, giảm λ để tìm kiếm dám "băng qua" vùng không khả thi tìm đường sang vùng khả thi khác — đây chính là
cơ chế `UPDATE_PENALTIES` (Phần 7.1 trong `chuan_bi_bao_ve.txt`). Cordeau et al. (2001) áp dụng đúng ý tưởng này cho
VRPTW với tiêu chí dựa trên **tỉ lệ lời giải khả thi** trong 1 đoạn vòng lặp — đồ án theo sát cách này.

### 5.2 Ruin & Recreate / Large Neighborhood Search (Shaw 1998 — `\cite{shaw1998using}`; Schrimpf et al. 2000 — `\cite{schrimpf2000record}`)

Ý tưởng: thay vì chỉ di chuyển 1 bước nhỏ (1 move) mỗi vòng, **phá hủy một phần lớn lời giải** (xóa 1 tỉ lệ khách)
rồi **xây dựng lại** bằng heuristic chèn — tương đương với việc nhảy tới 1 vùng *lân cận lớn* (large neighborhood)
chỉ trong 1 bước, điều mà các toán tử lân cận nhỏ (Relocate, Swap...) không làm được trong 1 vòng lặp. Đây là lý do
lý thuyết nó hiệu quả làm cơ chế diversification: nó thoát khỏi *toàn bộ* vùng lân cận hẹp quanh lời giải hiện tại,
chứ không chỉ 1 bước nhỏ như move thường. Việc **xóa sạch tabu list** sau Ruin & Recreate thành công (code:
`tabuList.clear()`) có cơ sở lý thuyết: lời giải mới đủ khác nên lịch sử tabu của lời giải cũ không còn ý nghĩa ràng
buộc, giữ lại chỉ làm giảm không gian tìm kiếm một cách vô ích.

### 5.3 Adaptive Operator Selection — vay mượn từ ALNS (Ropke & Pisinger, 2006 — `\cite{ropke2006adaptive}`)

ALNS gốc áp dụng cơ chế trọng số thích nghi **cho chính các toán tử phá hủy/xây dựng** trong Large Neighborhood
Search. Đồ án **vay mượn đúng cơ chế roulette-wheel + cập nhật trọng số theo điểm thưởng** đó nhưng áp dụng cho
**6 toán tử lân cận của Tabu Search** (không phải cho destroy/repair operator của 1 LNS thuần) — cần nói rõ điểm
này nếu bị hỏi "có phải code đang làm ALNS không": **không**, đây vẫn là Tabu Search, chỉ mượn ý tưởng chọn toán tử
có trọng số học được của ALNS để làm 1 trong 4 chế độ sinh lân cận (`--mode=adaptive`), là 1 đóng góp tổ hợp (hybrid)
chứ không phải cài đặt lại ALNS.

---

<a id="6"></a>
## 6. Bảng so sánh lý thuyết: Tabu Search vs Simulated Annealing vs Genetic Algorithm vs ALNS

| Tiêu chí | Tabu Search | Simulated Annealing | Genetic Algorithm | ALNS |
|---|---|---|---|---|
| Số lời giải duy trì mỗi bước | 1 (current) | 1 (current) | Quần thể (population) | 1 (current) |
| Cơ chế thoát local optimum | Chấp nhận move tốt nhất dù xấu đi + cấm quay lại (bộ nhớ) | Chấp nhận xấu đi theo xác suất phụ thuộc nhiệt độ, giảm dần | Lai ghép (crossover) + đột biến giữa nhiều cá thể | Phá hủy quy mô lớn + xây lại, trọng số toán tử học dần |
| Bộ nhớ lịch sử tìm kiếm | **Có** (danh sách Tabu) | Không | Gián tiếp qua quần thể | Không (nhưng có trọng số tích lũy) |
| Tham số nhạy cảm chính | tenure, ngưỡng aspiration | Lịch làm nguội (cooling schedule) | Tỉ lệ đột biến, kích thước quần thể | Tham số thưởng/phạt trọng số |
| Phù hợp VRP đa ràng buộc? | Rất phổ biến (TABUROUTE, Cordeau et al.) | Ít phổ biến hơn cho VRP lớn | Tốn kém với lời giải có cấu trúc phức tạp (nhiều chuyến/xe) | Rất mạnh, đặc biệt cho pickup-delivery |

**Câu trả lời mẫu "vì sao chọn TS mà không chọn GA/SA/ALNS thuần":**
> Tabu Search phù hợp với bài toán có cấu trúc lân cận rõ ràng (đổi vị trí khách/chuyến) và không gian lời giải lớn
> nhưng có cấu trúc tốt (không cần tái tổ hợp quần thể như GA). So với SA, TS dùng bộ nhớ tường minh để tránh quay
> lại lối cũ, kiểm soát được tốt hơn thay vì phụ thuộc hoàn toàn vào lịch làm nguội. ALNS thuần thường dùng cho các
> bài toán pickup-delivery với destroy/repair ở mức lớn; đồ án giữ khung Tabu Search (phù hợp hơn với ràng buộc
> cứng nhiều lớp của MVRPD-TW: tải, tầm bay, cửa sổ thời gian, thời gian lưu hàng) và chỉ vay mượn ý tưởng chọn
> toán tử có trọng số của ALNS cho 1 trong 4 chế độ thử nghiệm.

---

<a id="7"></a>
## 7. Giới hạn lý thuyết cần thừa nhận chủ động (ăn điểm trung thực)

- **Tabu Search không có bằng chứng toán học đảm bảo hội tụ tới lời giải tối ưu toàn cục** — đây là đặc điểm chung
  của mọi metaheuristic, không riêng đồ án. Chất lượng lời giải chỉ được đánh giá bằng thực nghiệm (so với benchmark
  `benchmark/result.csv`), không phải bằng chứng minh lý thuyết.
- Tham số (tenure, H_stop, H_div, sample...) là **tham số thực nghiệm (tuning)**, không suy ra từ công thức lý
  thuyết đóng — đã nêu ở Q6, `chuan_bi_bao_ve.txt` Phần 9.
- Việc dùng λ điều chỉnh động (Strategic Oscillation) giúp **thực nghiệm tốt hơn** nhưng cũng không có chứng minh
  hội tụ hình thức; cơ sở là các kết quả thực nghiệm của Cordeau et al. (2001) trên VRPTW cổ điển, đồ án kế thừa ý
  tưởng cho bài toán mở rộng (MVRPD-TW).

---

<a id="8"></a>
## 8. Câu hỏi lý thuyết dự kiến (bổ sung cho 05_cau_hoi_phan_bien.md)

**Q. VRP khác TSP ở điểm nào về mặt lý thuyết độ phức tạp?**
TSP là trường hợp riêng của VRP (VRP với 1 phương tiện, không ràng buộc tải/thời gian). VRP tổng quát hơn nên ít
nhất khó bằng TSP; TSP đã NP-khó nên VRP cũng NP-khó.

**Q. Vì sao không chứng minh được Tabu Search hội tụ tới tối ưu, vậy làm sao tin được kết quả?**
Không ai chứng minh metaheuristic hội tụ tối ưu toàn cục (đó là lý do chúng được gọi là *heuristic*, không phải
*exact method*). Độ tin cậy đến từ (i) validator độc lập xác nhận lời giải đúng ràng buộc, (ii) đối chiếu với
benchmark `benchmark/result.csv` cho thấy makespan sát với lời giải tối ưu đã biết trên instance có thể kiểm chứng.

**Q. Aspiration criterion về bản chất giải quyết vấn đề gì của cấm theo thuộc tính?**
Giải quyết hệ quả phụ của việc cấm theo thuộc tính (thay vì cấm cả lời giải cụ thể): có thể cấm nhầm 1 lời giải tốt
chưa từng thăm chỉ vì nó trùng 1 thuộc tính với lời giải cũ. Aspiration "ân xá" khi lời giải đó thực sự phá kỷ lục.

**Q. Strategic Oscillation có phải là Lagrangian relaxation không?**
Không hoàn toàn giống — cả hai đều đưa ràng buộc vào hàm mục tiêu bằng hệ số nhân, nhưng Lagrangian relaxation
cập nhật hệ số theo subgradient để xấp xỉ cận đối ngẫu trong 1 khung tối ưu toán học chặt chẽ (có đảm bảo hội tụ
dưới điều kiện lồi), còn Strategic Oscillation cập nhật λ theo **tỉ lệ thỏa ràng buộc quan sát được** trong thực
nghiệm (heuristic thuần, không có đảm bảo hội tụ hình thức). Nếu bị hỏi sâu, nên nói rõ: ý tưởng tương tự về mặt
"phạt động" nhưng cơ sở toán học khác nhau, Strategic Oscillation không kế thừa lý thuyết đối ngẫu Lagrange.

**Q. Vì sao mục tiêu là makespan chứ không phải tổng quãng đường như VRP cổ điển?**
Makespan buộc thuật toán phải **cân bằng tải công việc** giữa các phương tiện (chỉ phương tiện về muộn nhất quyết
định giá trị mục tiêu), khác hẳn tổng quãng đường (minimize sum) chỉ cần tổng nhỏ, có thể để 1 xe rất tải nặng miễn
tổng toàn hệ thống nhỏ. Về lý thuyết, đây là bài toán **min-max** (gần với lớp bài toán cân bằng tải/scheduling
makespan, ví dụ parallel machine scheduling) chứ không phải bài toán min-sum thuần của VRP cổ điển — đây cũng là lý
do khái niệm "xe critical" quan trọng trong thiết kế `selectSearchComponents`.

---

**Liên kết với các file khác:** đọc file này **trước** 05/06 nếu giám khảo hỏi lý thuyết tổng quát; đọc 01-04 nếu
hỏi chi tiết code; đọc 06 nếu hỏi "chỗ nào code khác với luận văn/điểm yếu".
