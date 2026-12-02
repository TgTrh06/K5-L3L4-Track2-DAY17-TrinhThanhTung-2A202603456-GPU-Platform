# S1 · Stack phần cứng đến framework

Nguồn dữ liệu: [results/env.json](../../results/env.json) (đo trực tiếp trên máy local bằng `python run.py check env`).

## 1. Chuỗi stack trên máy thực nghiệm

```text
Phần cứng (GPU)     : NVIDIA GeForce GTX 1650 with Max-Q Design · 4096 MiB VRAM · Compute Capability 7.5 (sm_75, Turing TU117)
Hệ điều hành        : Windows 11 (x86_64)
NVIDIA Driver       : 595.79 (hỗ trợ tối đa CUDA 13.2)
CUDA Runtime & Libs : CUDA 12.6 · cuDNN 91002
Python & Framework  : Python 3.12.6 · PyTorch 2.14.1+cu126 · torchvision 0.29.1+cu126
Code ứng dụng       : lab/s1/pipeline.py (ResNet-18, CIFAR-10k 64×64)
```

## 2. Trả lời hai câu hỏi về tương thích stack

1. **Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và ở tầng nào?**
   - **Tầng xảy ra lỗi:** ranh giới giữa **CUDA Runtime / PyTorch CUDA initialization** và **NVIDIA Kernel Driver** (user-space CUDA driver API gọi xuống kernel driver `nvcuda` / `libcuda`).
   - **Lỗi thường gặp:** Khi gọi `torch.cuda.is_available()` hoặc khởi tạo context CUDA, PyTorch báo `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` (ứng với mã lỗi CUDA `cudaErrorInsufficientDriver` — *CUDA driver version is insufficient for CUDA runtime version*).

2. **Một image chỉ build cho `sm_90` chạy trên GPU `sm_75` (GTX 1650 Max-Q) sẽ ra sao?**
   - GPU `sm_75` (Turing) không thể thực thi mã máy (SASS) biên dịch riêng cho kiến trúc Hopper (`sm_90`), và nếu image không nhúng PTX tương thích ngược thì trình điều khiển không thể JIT-compile lại cho `sm_75`.
   - **Kết quả:** Chạy kernel CUDA trên GPU sẽ thất bại với lỗi `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`).
