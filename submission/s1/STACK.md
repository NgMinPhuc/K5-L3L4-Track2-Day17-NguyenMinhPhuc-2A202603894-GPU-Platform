# S1 · GPU Stack (Kaggle Tesla T4)

## 1. Chuỗi stack từ phần cứng đến framework

Dựa trên số đo thực tế từ `results/env.json`:

```
[Application / Code]   lab/s1/pipeline.py (ResNet-18, CIFAR-10k 64×64)
        │
[Framework]            PyTorch 2.11.0+cu130 (Python 3.13.16)
        │
[GPU Libraries]        cuDNN 92700 · cuBLAS / Tensor Cores (FP16)
        │
[CUDA Runtime]         CUDA 13.0
        │
[Driver & OS]          NVIDIA Driver 580.178.04 · Linux 6.18.55+ (x86_64, 4 vCPU)
        │
[Hardware]             NVIDIA Tesla T4 · 15,360 MiB VRAM · Compute Capability 7.5 (sm_75, Turing)
```

## 2. Trả lời 2 câu hỏi stack

1. **Wheel PyTorch build cho CUDA mới hơn mức NVIDIA Driver hỗ trợ sẽ báo lỗi gì, và lỗi nằm ở tầng nào?**
   - Lỗi thường gặp: `CUDA driver version is insufficient for CUDA runtime version` (hoặc `torch.cuda.is_available() == False` khi khởi tạo CUDA context).
   - Lỗi nằm ở **biên giới giữa tầng CUDA Runtime (user-space, đi kèm wheel PyTorch) và tầng NVIDIA Driver (kernel-space)**: driver cài trên host phải có phiên bản tối thiểu bằng hoặc mới hơn phiên bản mà CUDA Runtime yêu cầu (trừ trường hợp có CUDA Forward Compatibility).

2. **Một image chỉ build cho `sm_90` (Hopper H100) chạy trên Tesla T4 (`sm_75`) sẽ ra sao?**
   - Khi thực thi kernel CUDA, PyTorch sẽ báo lỗi `CUDA error: no kernel image is available for execution on the device`.
   - Nguyên nhân: mã máy SASS biên dịch riêng cho kiến trúc `sm_90` không tương thích ngược với GPU Turing `sm_75`; nếu image không nhúng kèm mã trung gian PTX cho kiến trúc thấp hơn để JIT biên dịch lại thì GPU không thể chạy kernel đó.
