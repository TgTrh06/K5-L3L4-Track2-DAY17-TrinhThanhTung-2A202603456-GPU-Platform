# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Trịnh Thanh Tùng
- MSSV: `2A202603456`
- Lớp: `K5-L3L4`
- Email: `26ai.tungtt2@vinuni.edu.vn`
- Link repo bài nộp: [https://github.com/TgTrh06/K5-L3L4-Track2-DAY17-TrinhThanhTung-2A202603456-GPU-Platform](https://github.com/TgTrh06/K5-L3L4-Track2-DAY17-TrinhThanhTung-2A202603456-GPU-Platform)
- Ngày học Day17 theo lịch lớp: `01/12/2026`
- Môi trường S1 và laptop S2: Chạy cùng trên máy local Windows 11, Python 3.12.6, GPU **NVIDIA GeForce GTX 1650 with Max-Q Design** (4096 MiB, driver 595.79, CUDA 12.6, PyTorch `2.14.1+cu126`).
- Nguồn S1: **Số đo trực tiếp trên GPU thật tại local** ([results/env.json](../../results/env.json), [results/s1.json](../../results/s1.json)), không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

Bài thực hành đi tuần tự từ đo đạc nút thắt trên một GPU (S1), sang mô hình hóa song song & autoscaling trên cụm worker CPU (S2), và cuối cùng dùng chính các số liệu đã đo để thiết kế hệ thống **LogiX-VN Parcel Sorter** ở quy mô 100× (S3). Toàn bộ 5 checkpoint (CP1–CP5) đều đã hoàn thành với điểm tự kiểm công khai **`67/67` scripted** ([results/score_public.json](../../results/score_public.json)), không có cảnh báo thay đổi file `FROZEN`.

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích stack & 2 câu hỏi tương thích: [STACK.md](../../submission/s1/STACK.md) (dựa trên [env.json](../../results/env.json)).
- Nhật ký tối ưu từng bước: [OPTIMISE.md](../../submission/s1/OPTIMISE.md) và code tại [lab/s1/pipeline.py](../../lab/s1/pipeline.py).
- Raw benchmark & profile:
  - Baseline & profile: [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (commit `74b2b6c`).
  - Các tag tối ưu: `batch` (`37d00fe`), `workers_bad` (`d030288` — bước không giúp ích #1), `gpu_preproc` (`b4b5866` — train đỉnh `705.6 img/s`), `amp` (`ea079d0` — bước không giúp ích #2 trên GTX 1650), `nosync` (`6938a10`), `cudnn_bench` (`ba9c2a6` — infer đỉnh `4136.6 img/s`, `5.61×` baseline, `T_cold = 1.873s`).
  - Kết quả export: [results/s1.json](../../results/s1.json).

### S2 — Cụm worker
- Dự đoán lưu & commit trước khi đo matrix: [predictions.yaml](../../submission/s2/predictions.yaml) (commit `34577e5`).
- Code đã sửa: [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py), [shard.py](../../lab/s2/shard.py), `policy_queue` trong [policy.py](../../lab/s2/policy.py).
- Phân tích chi tiết: [FINDINGS.md](../../submission/s2/FINDINGS.md).
- Bằng chứng kết quả (commit `a531cd9`): [matrix.json](../../results/s2/matrix.json) (`12/12` ô), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json) (`6000/6000`, `imbalance = 1.02×`), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json), và [results/s2.json](../../results/s2.json).

### S3 — Thiết kế scale
- Ứng dụng chọn: **LogiX-VN Parcel Sorter** (100× = `12,000 req/s`, `SLO p95 = 150 ms`).
- Thiết kế định lượng & trả lời 8 câu hỏi: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md).
- Manifest Kubernetes & KEDA (commit `3d0a7e0`):
  - [01-parcel-classifier-deployment.yaml](../../submission/s3/manifests/01-parcel-classifier-deployment.yaml)
  - [02-parcel-classifier-service-keda.yaml](../../submission/s3/manifests/02-parcel-classifier-service-keda.yaml)
  - [03-ingest-router-deployment.yaml](../../submission/s3/manifests/03-ingest-router-deployment.yaml)

## 4. Quyết định kỹ thuật

- **Loại bỏ PIL CPU resize & gửi `uint8` 32×32 lên GPU (`gpu_preproc`):** Giảm kích thước truyền PCIe 16 lần và bỏ vòng lặp Python per-item, giúp infer tăng từ `1479 → 3197 img/s` và train tăng lên `705.6 img/s`.
- **Giữ `fp32` thay vì `fp16` (`amp`):** Đo thực tế trên GTX 1650 (TU117 không có Tensor Core fp16) cho thấy `fp16` làm infer tụt `3.3×` (`3197 → 967 img/s`), nên giữ `fp32` kết hợp `cudnn.benchmark = True` để đạt `4136.6 img/s`.
- **Con số chuẩn bị cho vấn đáp 2 phút — `X_gpu_img_s = 4136.61 img/s` (đơn vị: ảnh/giây):**
  - *Nguồn:* Đo ở pass 2 của `python run.py s1 bench --tag cudnn_bench` ([bench_cudnn_bench.json](../../results/s1/bench_cudnn_bench.json), xuất ra [results/s1.json](../../results/s1.json)) trên 10,000 ảnh test với `INFER_BATCH = 256`, `p95 = 58.79 ms`.
  - *Tác động khi điều kiện đổi:* Trong S3 (`λ = 12,000 req/s`, `ρ = 0.7`), số replica GPU là $\lceil 12000 / (4136.61 \times 0.7) \rceil = 5$. Nếu triển khai trên GPU có Tensor Core fp16 (như T4 với TensorRT FP16) giúp `X_gpu` tăng gấp đôi (~8,000 img/s), số replica peak giảm từ `5` xuống `3`, nhưng nếu giảm `INFER_BATCH` xuống `16` để ép latency thấp hơn thì `X_gpu` giảm mạnh và cần nhiều replica hơn.

## 5. Khó khăn và cách xử lý

1. **PyTorch ban đầu là bản `+cpu` (`cuda: False`):** Máy có GTX 1650 nhưng môi trường Python global đang cài `torch 2.15.0+cpu` và thiếu `torchvision`. Đã tạo `.venv` riêng (được `.gitignore` bỏ qua) và cài `torch 2.14.1+cu126` + `torchvision 0.29.1+cu126` từ PyTorch CUDA 12.6 index; kiểm tra lại bằng `python run.py check env` thấy GPU `[7, 5]` hợp lệ.
2. **`NUM_WORKERS = 8` làm chậm 87× khi infer trên Windows (`workers_bad`):** Do Windows dùng `spawn` nên mỗi DataLoader phải khởi tạo lại 8 process và nạp lại `cifar10k.npz` (`cold_start_s = 138.45s`). Đã quay về `NUM_WORKERS = 0` và chuyển tiền xử lý lên GPU.
3. **Lỗi `ByteTensor` khi chạy `s1 profile` sau tối ưu:** `bench.py` (`FROZEN`) gọi `model(x)` trực tiếp trong hàm `profile()` bằng luồng baseline `fp32` chứ không qua `train_one_epoch`. Đã giữ nguyên profile gốc (`profile_baseline_summary.json`) đúng hướng dẫn và không chỉnh sửa `bench.py`.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 & Rubric:**
  - `python run.py status`: `14/14` mục hoàn tất.
  - `python run.py s3 check`: `22/22` kiểm tra nhất quán đạt.
  - `python run.py grade`: **`67/67` scripted** (lưu ý: `GPU_THRESHOLDS_CALIBRATED = False` trong `thresholds.py`, điểm chính thức còn bao gồm seed ẩn cho `policy_queue`, chấm nội dung `33J` của TA và vấn đáp 2 phút).
- **Khai báo sử dụng AI:** Sử dụng trợ lý AI (Antigravity) để kiểm tra môi trường CUDA `.venv`, gợi ý hướng tối ưu `pipeline.py`, sửa lỗi `spawn`/`pickle`/`asyncio` ở S2, xây dựng hàm `policy_queue`, kiểm tra tính nhất quán `design.yaml`/manifests ở S3 và hệ thống hóa số liệu vào báo cáo. Toàn bộ số đo, benchmark, simulation và kiểm tra đều được thực thi trực tiếp trên máy cá nhân và đối chiếu lại bằng `run.py` / `git log`.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn nội bộ repo: [README.md](../../README.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md).
- PyTorch Documentation: `torch.amp`, `torch.backends.cudnn.benchmark`, `torch.utils.data.DataLoader` (`spawn` on Windows).
- Kubernetes & KEDA Documentation: `ScaledObject` (Prometheus scaler), `readinessProbe`, `nvidia.com/gpu` resource requests/limits.
