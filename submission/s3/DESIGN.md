# S3 · Thiết kế Scale 100× — LogiX-VN Parcel Sorter

Toàn bộ thông số định lượng khớp với [design.yaml](design.yaml) và đã qua `22/22` kiểm tra nhất quán bằng `python run.py s3 check`.

---

## 1. Ứng dụng và tải
- **Ứng dụng:** Hệ thống phân loại ảnh kiện hàng theo thời gian thực (**LogiX-VN Parcel Sorter**) sử dụng ResNet-18 (64×64) để điều khiển cần gạt băng chuyền tại các trung tâm phân loại tự động.
- **Đường đi một request:** Camera trạm quét chụp ảnh kiện hàng → `ingest-router` nhận ảnh, gắn `parcel_id` và gom micro-batch → đẩy vào hàng đợi / `parcel-classifier` (GPU) phân loại nhãn tuyến → `route-worker` (CPU) tính chi phí & sharding tuyến giao → trả quyết định về bộ điều khiển băng chuyền.
- **Giả định tải ở quy mô 100×:**
  - Một dây chuyền đơn phục vụ ~120 kiện/giây. Mở rộng 100× lên 100 làn phân loại đồng thời cho **`peak_rps (λ) = 12,000 req/s`**.
  - Lưu lượng thương mại điện tử tập trung mạnh vào khung giờ chốt đơn (18:00–21:00), nên **`peak_to_avg = 4.0`** (trung bình ~3,000 req/s).
  - Băng chuyền chạy tốc độ cao cần phản hồi phân luồng trước khi kiện đi qua cổng gạt, nên đặt **`SLO p95 = 150 ms`**.

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?
1. **Tầng `parcel-classifier` (GPU-bound):** Từ thực nghiệm **S1** ([results/s1.json](../../results/s1.json)), sau khi chuyển tiền xử lý ảnh `uint8` 32×32 lên GPU và bật `cudnn.benchmark`, 1 GPU đạt **`X_gpu = 4,136.61 img/s`** tại `batch = 256` (`p95 = 58.79 ms`, **`T_cold = 1.873 s`**). Nếu không có GPU hoặc giữ tiền xử lý PIL trên CPU (`baseline = 737.7 img/s`), tầng này sẽ vỡ ngay ở ~740 req/s.
2. **Tầng `ingest-router` (IO-bound):** Từ **S2** ([matrix.json](../../results/s2/matrix.json)), tác vụ IO mạng (`W3`) scale rất tốt bằng `threads` (`8.00×`) hoặc `async` (`6.19×`) trên 1 process, không bị nghẽn bởi GIL.
3. **Tầng `route-worker` (CPU-bound + Sharding):** Từ **S2** ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json) & [shard.json](../../results/s2/shard.json)), logic Python thuần (`W1`) bị GIL khóa và gặp điểm gãy Amdahl sau 4 nhân vật lý (`s ≈ 0.34–0.36`), nên phải tách thành nhiều process/pod; đồng thời sharding theo `depot` gây lệch tải do kho `HCM` chiếm ~45% lưu lượng, bắt buộc phải hash đều theo `parcel_id` (`blake2b`, `imbalance = 1.02×`).

## 3. Sizing (theo `design.yaml`)

Công thức áp dụng: $\text{replicas\_peak} = \lceil (\lambda \cdot \text{share}) / (X \cdot \rho) \rceil$ với $\rho = 0.7$, và định luật Little $L = \lambda \cdot W$.

| Tầng | Bound | `X` (req/s) | `replicas_peak` | `replicas_min` | `W` (s) | In-flight $L = \lambda W$ | `T_cold` (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ingest-router` | IO | `2,000` | **9** | 3 | `0.015` | `180` | `3.0` |
| `parcel-classifier` | GPU | `4,136.61` | **5** | 2 | `0.059` | `708` | `1.873` |
| `route-worker` | CPU | `2,500` | **7** | 2 | `0.010` | `120` | `2.0` |

- **Headroom cho Cold Start GPU:** Trong `T_cold = 1.873 s` để warm-up model + cuDNN autotuning trên một pod mới, lưu lượng đến ở peak là $\lambda \cdot T_{\text{cold}} = 12,000 \times 1.873 \approx \mathbf{22,476}$ **requests**. Vì vậy tầng GPU duy trì `target_util = 0.7` (dư ~30% capacity tức thời ở 5 replica ≈ 6,205 img/s headroom) và giữ `replicas_min = 2` luôn sẵn sàng.

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  C["100x Camera Trạm Quét<br/>(Peak λ = 12,000 req/s)"] --> S["Service: ingest-router"]
  S --> IR["Deployment: ingest-router<br/>(3..9 pods, IO/async, batching)"]
  IR --> Q[("Message Queue / Buffer<br/>metric: parcel_queue_waiting")]
  Q -. "KEDA ScaledObject<br/>(scale theo queue_depth)" .-> PC["Deployment: parcel-classifier<br/>(2..5 pods, 1× T4 GPU/pod)"]
  Q --> PC
  PC --> RW["Deployment: route-worker<br/>(2..7 pods, CPU, blake2b shard)"]
  RW --> D["Bộ điều khiển cần gạt<br/>(SLO p95 ≤ 150 ms)"]
```

- **Vì sao KHÔNG scale theo CPU?** Thực nghiệm S2 chứng minh khi hàng đợi IO/GPU ùn tắc (`p95 wait = 182 s`), CPU của worker vẫn nằm ở mức `~15%` (< target `60%`) khiến HPA theo CPU không bao giờ kích hoạt scale-up. Do đó hệ thống dùng **KEDA `ScaledObject`** đọc trực tiếp metric `parcel_queue_waiting` (`queue_depth`) tương tự `policy_queue` (`p95 wait = 2.0 s` ở S2).

## 5. Chiến lược GPU
- **Loại & số lượng GPU:** Dùng **NVIDIA T4 (16 GB VRAM)** — **5 GPU ở peak** (2 GPU ở min).
- **Chế độ chia sẻ (`dedicated` — 1 GPU/replica):** Mỗi pod `parcel-classifier` chạy batch 256 với băng thông ~4,137 img/s, chiếm gần trọn năng lực xử lý liên tục của 1 GPU cỡ T4/GTX 1650 trong khung giờ cao điểm và đòi hỏi `p95 ≤ 59 ms` ổn định để giữ tổng SLO 150 ms. Dùng `dedicated` tránh nhiễu latency (*noisy neighbor*) của time-slicing hay MPS; T4 cũng không hỗ trợ MIG phần cứng như A100/H100.
- **Chia sẻ đa team (Quota):** Nếu chạy chung cluster Kubernetes với các team khác, đặt `ResourceQuota` + **Kueue `ClusterQueue`** tách `guaranteed quota = 2 T4` cho production `parcel-classifier` (ưu tiên cao, không bị preempt) và cho phép mượn thêm tối đa 3 T4 nhàn rỗi từ pool batch-training trong giờ cao điểm.

## 6. Manifest Kubernetes
Gồm 3 file trong [manifests/](manifests/):
1. [01-parcel-classifier-deployment.yaml](manifests/01-parcel-classifier-deployment.yaml): `Deployment` cho tầng GPU với `nvidia.com/gpu: 1` (số nguyên), biến môi trường `INFER_BATCH=256`, `CUDNN_BENCHMARK=1`, và `readinessProbe` (`/readyz`) chỉ pass sau khi model load + warmup xong.
2. [02-parcel-classifier-service-keda.yaml](manifests/02-parcel-classifier-service-keda.yaml): `Service` nội bộ và `KEDA ScaledObject` scale từ `2 → 5` replica theo `sum(parcel_queue_waiting)` với `pollingInterval: 5s`, `cooldownPeriod: 30s`.
3. [03-ingest-router-deployment.yaml](manifests/03-ingest-router-deployment.yaml): `Deployment` + `Service` cho tầng `ingest-router`.

## 7. Khi hệ thống hỏng (Failure Modes đặc thù LogiX-VN)

| Tình huống hỏng | Phát hiện bằng metric nào | Phản ứng tự động / vận hành |
|---|---|---|
| **1. Lệch tải theo kho (Hub skew)** — Kho `HCM` đột biến 45%+ kiện hàng dịp flash sale làm nghẽn cục bộ 1 worker | `per_shard_queue_depth` và `shard_imbalance > 1.25×` | Không hash theo tên kho; dùng `parcel_id` + `blake2b` (S2) chia đều 1.02× và spill overflow sang worker dự phòng. |
| **2. GPU OOM hoặc lỗi driver `Xid`** khi batch tăng đột biến trên `parcel-classifier` | `DCGM_FI_DEV_XID_ERRORS > 0`, pod `OOMKilled`, hoặc `infer_5xx_rate > 1%` | Khóa trần `INFER_BATCH=256`, `readinessProbe` fail lập tức để rút pod khỏi `Service`, lưu lượng dồn về các pod `replicas_min=2` còn lại trong lúc K8s restart. |
| **3. Burst tăng nhanh hơn `T_cold`** (pod mới chưa kịp warm-up cuDNN / pull image) | `queue_wait_p95_s > 0.15s` đồng thời `starting_pods > 0` | KEDA kích hoạt scale sớm theo `queue_depth`, giữ `replicas_min=2` luôn ấm, và hạ `batch_wait_timeout` xuống `20 ms` (chạy partial batch) để giữ SLO latency thay vì đợi đủ 256 ảnh. |

## 8. Chi phí & Phương án rẻ hơn
- **Ước tính chi phí GPU (T4 on-demand/spot ~`$0.35 / GPU-giờ`):**
  - Mức tối thiểu (2 GPU × 24h): **`48 GPU-giờ/ngày`** (`$16.80/ngày`).
  - Thực tế có 4 giờ peak (5 GPU × 4h + 2 GPU × 20h): **`60 GPU-giờ/ngày`** (`$21.00/ngày`).
  - Với trung bình `3,000 req/s` (`259.2M req/ngày`), chi phí GPU là **`$0.000081 / 1,000 requests`** (nếu chạy thuần spot có thể rẻ hơn nữa, nhưng giữ 2 replica on-demand cho HA).
- **Phương án rẻ hơn & cái giá phải trả:**
  - Chuyển model ResNet-18 sang **TensorRT FP16** (trên **T4 có Tensor Core FP16**, khác với GTX 1650 không có Tensor Core ở S1) để tăng throughput mỗi GPU thêm ~2× (`~8,000 img/s`), giảm số GPU peak từ `5` xuống **`3` GPU** (tiết kiệm ~35–40% tiền GPU/ngày).
  - **Cái giá phải trả:** Tăng độ phức tạp build pipeline (compile TensorRT engine gắn cứng với đúng dòng GPU & phiên bản TensorRT), tăng rủi ro sai lệch output (`agreement` cần kiểm lại), và `T_cold` tăng mạnh nếu build engine lúc khởi động pod (bắt buộc phải pre-build engine vào image/artifact).
