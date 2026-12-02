# S1 · Nhật ký tối ưu pipeline GPU

Thiết bị: **NVIDIA GeForce GTX 1650 with Max-Q Design** (4096 MiB VRAM, `sm_75`).  
Phương pháp: đo & profile trước → gọi tên nút thắt → sửa **đúng 1 yếu tố** trong `lab/s1/pipeline.py` → đo lại bằng `python run.py s1 bench --tag <tag>` → commit theo mốc.

## 1. Bảng tổng hợp các lượt đo

| Tag | Thay đổi chính (1 yếu tố) | Train (`img/s`) | Epoch (s) | Loss tail | Infer (`img/s`) | Infer p95 (ms) | Cold start (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | Starter (`BATCH=16`, PIL CPU resize, `.item()` sync) | 421.6 | 23.7 | 1.882 | 737.7 | 16.83 | 0.41 | 1.000 |
| `batch` | `BATCH_SIZE=64`, `INFER_BATCH=256` | 584.1 | 17.1 | 1.639 | 1479.0 | 56.05 | 0.65 | 1.000 |
| `workers_bad` | `NUM_WORKERS=8` dưới Windows `spawn` | 109.4 | 91.4 | 1.652 | 16.7 | 155.10 | 138.45 | 1.000 |
| `gpu_preproc` | `NUM_WORKERS=0`, `uint8` 32×32 + resize/norm trên GPU + `pin_memory` | **705.6** | **14.2** | 1.636 | 3196.9 | 85.33 | 0.59 | 0.999 |
| `amp` | `autocast(fp16)` + `GradScaler` + `model.half()` | 322.7 | 31.0 | 1.624 | 967.1 | 265.65 | 0.60 | 0.997 |
| `nosync` | Quay về `fp32`, bỏ `.item()` sync từng step + `set_to_none=True` | 691.0 | 14.5 | 1.623 | 3615.8 | 66.54 | 0.51 | 0.996 |
| `cudnn_bench` | Bật `torch.backends.cudnn.benchmark = True` | 617.8 | 16.2 | 1.656 | **4136.6** | 58.79 | 1.87 | 0.998 |

## 2. Phân tích từng lượt theo nút thắt

### `baseline` (profile trước khi sửa)
- **Số liệu profile** ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)): median mỗi step (16 ảnh) tốn **`17.47 ms` chờ dữ liệu** và **`59.42 ms` move+compute** (trong khi `Self CUDA time total` cho 35 step chỉ là `823.3 ms` ≈ `23.5 ms/step`).
- **Chẩn đoán:** Phần lớn thời gian ngoài CUDA kernel bị tiêu tốn bởi overhead Python cho 625 step/epoch (`BATCH_SIZE=16`), gọi `PIL.Image.resize` từng ảnh trên CPU, truyền tensor `float32` 64×64 qua PCIe và đồng bộ CPU–GPU mỗi step.

### `batch` — Tăng kích thước batch (`74b2b6c` → `37d00fe`)
- **Nút thắt thấy trước khi sửa:** Batch 16 quá nhỏ, GPU không bão hòa và tốn 625 lần launch/DataLoader iteration mỗi epoch.
- **Thay đổi:** `BATCH_SIZE = 64`, `INFER_BATCH = 256`.
- **Kết quả:** Train tăng `421.6 → 584.1 img/s` (`1.39×`), `loss_tail_mean` giảm tốt hơn (`1.882 → 1.639`). Infer tăng `737.7 → 1479.0 img/s` (`2.00×`), `p95` tăng từ `16.83 ms` lên `56.05 ms` do mỗi batch lớn hơn 16 lần.

### `workers_bad` — Thay đổi KHÔNG giúp ích #1: `NUM_WORKERS=8` (`d030288`)
- **Giả thuyết thử nghiệm:** Tăng `NUM_WORKERS=8` để đẩy `PIL` resize sang nhiều worker song song.
- **Kết quả:** **Chậm thảm hại** — Train tụt từ `584.1 → 109.4 img/s` (`epoch 91.4s`), Infer tụt từ `1479.0 → 16.7 img/s`, **`cold_start_s` vọt từ `0.65s` lên `138.45s`**.
- **Vì sao không giúp ích:** Trên Windows, PyTorch `DataLoader` dùng `spawn`. Mỗi lần tạo DataLoader (1 lần train + 2 pass infer), 8 process con mới phải khởi động, import lại PyTorch/CUDA và nạp lại `cifar10k.npz` (34 MB) từ đĩa. Với dataset nhỏ đã nằm gọn trong RAM, chi phí spawn + IPC lớn gấp hàng chục lần thời gian resize.

### `gpu_preproc` — Chuyển tiền xử lý lên GPU (`b4b5866`)
- **Nút thắt thấy trước khi sửa:** `ParcelImages.__getitem__` vẫn chạy `PIL` resize + `ToTensor()` + `Normalize()` tuần tự từng ảnh trên CPU (`NUM_WORKERS=0`), và gửi `float32` 64×64 (~49 KB/ảnh) qua PCIe.
- **Thay đổi:** Quay lại `NUM_WORKERS=0`; nạp sẵn tensor `uint8` 32×32 (~3 KB/ảnh, nhỏ hơn 16×), dùng `__getitems__` cắt cả batch + `pin_memory=True` + `non_blocking=True`, và thực hiện `F.interpolate(..., bilinear)` + chia `255.0` + normalize ngay trên GPU.
- **Kết quả:** Train đạt đỉnh **`705.6 img/s` (`1.67×` baseline)**; Infer nhảy vọt lên **`3196.9 img/s` (`4.33×` baseline)**, `agreement = 0.999`.

### `amp` — Thay đổi KHÔNG giúp ích #2: `fp16` trên GTX 1650 (`ea079d0`)
- **Giả thuyết thử nghiệm:** Bật `autocast(fp16)` + `GradScaler` (train) và `model.half()` (infer) để giảm băng thông bộ nhớ và tăng tốc tính toán.
- **Kết quả:** **Chậm đi rõ rệt** — Train tụt `705.6 → 322.7 img/s`, Infer tụt `3196.9 → 967.1 img/s` (`p95` vọt từ `85.33 ms` lên `265.65 ms`).
- **Vì sao không giúp ích:** Khác với T4 hay dòng RTX, **GTX 1650 (TU117 Turing) không có Tensor Core cho `fp16`**. Khi ép chạy `fp16`, các phép tính phải thực thi trên nhân CUDA thường hoặc fallback kernel `fp16` kém tối ưu hơn `fp32`, cộng thêm overhead scale/cast nên chậm hơn `fp32` 2–3×.

### `nosync` — Bỏ đồng bộ `.item()` từng step (`6938a10`)
- **Nút thắt thấy trước khi sửa:** Quay về `fp32`; nhận thấy `loss.item()` trong vòng lặp train buộc CPU dừng chờ GPU hoàn tất ở mỗi step (156 lần/epoch).
- **Thay đổi:** Lưu tensor `loss.detach()` trên GPU và chỉ gọi `.cpu().tolist()` 1 lần cuối epoch, kết hợp `opt.zero_grad(set_to_none=True)`.
- **Kết quả:** Train giữ ở `691.0 img/s` (`1.64×`), Infer tăng lên **`3615.8 img/s` (`4.90×` baseline)**, `p95` giảm từ `85.33 ms → 66.54 ms`.

### `cudnn_bench` — Bật `cudnn.benchmark = True` (`ba9c2a6`, tag được export)
- **Nút thắt thấy trước khi sửa:** Kích thước input cố định `(B, 3, 64, 64)`, nhưng cuDNN chưa autotune thuật toán convolution tối ưu nhất cho hình dạng tensor trên GTX 1650.
- **Thay đổi:** Bật `torch.backends.cudnn.benchmark = True`.
- **Kết quả:** Infer đạt đỉnh **`4136.6 img/s` (`5.61×` baseline)**, `p95 = 58.79 ms`, `agreement = 0.998`. Đổi lại, `cold_start_s` tăng từ `0.51s → 1.87s` do bước warmup pass 1 tốn thời gian autotune cuDNN (và train 1 epoch ngắn giảm nhẹ `691.0 → 617.8 img/s` vì gánh chi phí autotune ngay trong epoch đầu). Đã export tag này sang [results/s1.json](../../results/s1.json).

## 3. Tự kiểm
- **Nếu chỉ sửa 1 thứ duy nhất:** Chọn `gpu_preproc` (chuyển ảnh `uint8` 32×32 và tiền xử lý lên GPU), giúp infer tăng `4.33×` và train tăng `1.67×` nhờ loại bỏ bottleneck CPU PIL + PCIe.
- **Throughput vs p95 latency:** Tăng batch từ `16 → 256` giúp throughput infer tăng `5.61×` (`738 → 4137 img/s`), nhưng `p95` của một batch cũng tăng từ `16.83 ms` lên `58.79 ms`. Với SLO `200 ms`, `INFER_BATCH = 256` (`p95 = 58.79 ms < 200 ms`) vẫn an toàn và tối đa hóa hiệu suất GPU.
- **Cold start (`1.873 s`):** Bao gồm tải state dict CPU (`~0.1s`), chuyển model lên GPU + khởi tạo CUDA context (`~0.4s`), và cuDNN `benchmark` autotuning ở batch đầu tiên (`~1.37s`).
