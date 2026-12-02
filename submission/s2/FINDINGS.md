# S2 · Phân tích thực nghiệm cụm worker trên CPU

Nguồn số liệu: [predictions.yaml](predictions.yaml) (commit `34577e5` trước khi đo), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), và [results/s2.json](../../results/s2.json).

---

## 1. Dự đoán vs Số đo Matrix (`n_workers = 8`)

| Workload | Mode | Dự đoán | Đo thực tế | Thời gian (s) | Giải thích chênh lệch |
|---|---|---:|---:|---:|---|
| **W1** `route_cost` (seq `5.61s`) | `threads` | `1.0×` | **`0.77×`** | `7.30` | Python thuần giữ **GIL**; 8 thread tranh giành GIL + context switch làm chậm hơn tuần tự 23%. |
| | `processes` | `2.0×` | **`1.17×`** | `4.78` | Song song thật qua nhiều process nhưng máy có 4 nhân vật lý (8 luồng logic) và chi phí `spawn` 8 process Python trên Windows ăn mòn phần lớn thời gian tiết kiệm được (vì tổng việc chỉ `~5.6s`). |
| | `async` | `1.0×` | **`0.82×`** | `6.82` | Hàm CPU-bound chạy đồng bộ trong coroutine trên 1 event loop nên không song song, cộng thêm overhead tạo/schedule 16 coroutine. |
| **W2** `checksum` (seq `9.46s`) | `threads` | `3.0×` | **`3.42×`** | `2.77` | Khớp sát dự đoán: `hashlib.sha256` (OpenSSL C) **nhả GIL**, không tốn chi phí `spawn` nên đạt `3.42×` (xấp xỉ số nhân vật lý + giới hạn băng thông RAM). |
| | `processes` | `2.5×` | **`1.80×`** | `5.25` | Chậm hơn dự đoán do overhead `spawn` 8 process mới + IPC/pickle trên Windows nặng hơn trên hệ thống dùng `fork`. |
| | `async` | `1.0×` | **`0.80×`** | `11.81` | Tương tự W1, coroutine gọi hàm CPU đồng bộ nên chạy tuần tự trên 1 luồng và chịu thêm overhead event loop. |
| **W3** `remote_call` (seq `6.82s`) | `threads` | `6.0×` | **`8.00×`** | `0.85` | IO-bound chờ socket 60 ms nhả GIL hoàn toàn; 8 thread chồng lấp đủ 100% thời gian chờ nên đạt đúng `8.00×` (vượt dự đoán `6.0×`). |
| | `processes` | `3.0×` | **`2.13×`** | `3.20` | Chờ IO chỉ mất `~0.85s` nhưng chi phí `spawn` 8 process mới đã chiếm tới `~2.35s`, kéo speed-up xuống còn `2.13×`. |
| | `async` | `7.0×` | **`6.19×`** | `1.10` | Dùng `asyncio.Semaphore(8)` chỉ tốn 1 process rất nhẹ, nhanh hơn `processes` gần 3×, nhưng hơi chậm hơn `threads` (`0.85s`) trên Windows do chi phí `ProactorEventLoop` + `open_connection` / `wait_closed` cho 96 kết nối TCP ngắn. |

---

## 2. Đường cong scaling W1 (`processes`) và định luật Amdahl

Từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json):

| Số process `n` | Thời gian (s) | Speed-up `S(n)` | Hiệu suất `S(n)/n` | Phần tuần tự suy ra `s = (1/S - 1/n)/(1 - 1/n)` |
|---:|---:|---:|---:|---:|
| `1` | `6.89` | `1.00×` | `100%` | — |
| `2` | `4.69` | `1.47×` | `73%` | `0.361` |
| `4` | `3.49` | `1.97×` | `49%` | `0.343` |
| `8` | `5.49` | `1.25×` | `16%` | `0.768` (bão hòa + overhead) |

- **Nhận xét Amdahl:** Với `n = 2` và `n = 4`, đường cong khớp khá ổn định quanh **`s ≈ 0.34 – 0.36`** (tức ~35% thời gian không song song được, chủ yếu đến từ chi phí khởi tạo pool `spawn`, import module ở process con và thu kết quả IPC).
- **Tại sao `n = 8` giảm từ `1.97×` xuống `1.25×`?** CPU laptop có 4 nhân vật lý (8 luồng SMT). Khi chạy 8 process tính toán nặng đồng thời, chúng tranh chấp tài nguyên thực thi trên cùng 4 nhân vật lý, đồng thời chi phí `spawn` 8 process tăng tuyến tính trong khi thời gian tính thực tế mỗi process chỉ còn `~0.86s`. Kết quả là càng thêm worker vượt ngưỡng nhân vật lý thì càng chậm đi.

---

## 3. Sharding & So sánh hai Autoscaling Policy

### Sharding (`shard.py`)
- **Starter ban đầu có 2 lỗi:** (1) dùng `shard_key = depot` nên `HCM` (chiếm 9/20 kiện) làm lệch tải nặng; (2) dùng built-in `hash(key) % n` vốn bị random hóa (`PYTHONHASHSEED`) giữa các process `spawn`, gây mất và trùng kiện hàng.
- **Sau khi sửa:** dùng `parcel_id` đầy đủ làm khóa + `hashlib.blake2b` định danh cố định → `6000/6000` kiện xử lý đúng 1 lần, `duplicates = 0`, `missing = 0`, **`imbalance = 1.02×`**.

### So sánh `policy_cpu` (A) vs `policy_queue` (B)
Với **`T_cold = 1.873 s`** (lấy từ `results/s1.json`) trên trace của MSSV `2A202603456` (`seed = 1964`, `2,119` requests, `SLO = 2.0 s`):

| Chỉ số | `policy_cpu` (A) | `policy_queue` (B) | Nhận xét |
|---|---:|---:|---|
| **p95 wait (s)** | `182.0 s` | **`2.0 s`** | `policy_queue` đạt đúng SLO `2.0s` (giảm **91×**). |
| **Tỷ lệ vi phạm SLO** | `96.0%` | **`4.0%`** | `policy_cpu` gần như vi phạm toàn bộ request. |
| **Worker-seconds** | `268` | `475` | B trả thêm `207` worker-giây để scale lên khi có burst. |
| **Late task-seconds** | `191,572` | **`85`** | Giảm hơn **2,250×** thời gian chờ quá SLO. |
| **Tổng Cost (`ws + 0.2×late`)** | `38,582.4` | **`492.0`** | **`policy_queue` rẻ hơn `78.4×`** so với `policy_cpu`. |

- **Vì sao `policy_cpu` thất bại hoàn toàn?** Worker IO-bound dù bận 100% cũng chỉ dùng `CPU_PER_BUSY = 15%` CPU (`0.15`), luôn thấp hơn ngưỡng `target = 60%` (`0.60`), nên `policy_cpu` **không bao giờ scale up** (`scale_changes = 0`) dù hàng đợi ùn tắc hàng trăm task.
- **Cách `policy_queue` hoạt động:** Ước lượng tốc độ đến từ `(waiting, running)` qua từng chu kỳ 5s, tính thêm thời gian xả backlog tỷ lệ với `cold_s` để tránh over-scale trong burst ngắn, tính cả `obs.starting` để không đếm lặp, và giữ cooldown khi scale-down để tránh trả cold start liên tục. Trên 6 cặp public seed (`11, 12, 13` × `cold_s = 10s, 40s`), `policy_queue` đạt cost bằng **`0.48× – 1.00×`** so với policy tham chiếu của grader.
