# S1 · Phân tích nút thắt và các lượt tối ưu

## 1. Kết quả baseline và profile (`results/s1/profile_baseline_summary.json`)

- **Baseline (`bench_baseline.json`):**
  - Train: **841 img/s** (11.9s / epoch), Infer: **1,639 img/s**, p95 latency: **4.59 ms**, cold start: **0.2s**.
- **Profile baseline:**
  - `data_wait_ms`: **6.27 ms/step** (~28% thời gian mỗi step)
  - `compute_ms`: **16.29 ms/step** (~72% thời gian mỗi step)
- **Chẩn đoán nút thắt trước khi sửa:**
  1. **Data/CPU:** `ParcelImages.__getitem__` dùng PIL resize 32×32 → 64×64 + normalize trên CPU với `NUM_WORKERS = 0`, gửi `float32` 64×64 qua PCIe.
  2. **Batch & Sync:** `BATCH_SIZE = 16`, `INFER_BATCH = 16` quá nhỏ so với 15.3 GB VRAM của T4 (GPU bị under-utilized, kernel launch overhead lớn), đồng thời `loss.item()` mỗi step ép CPU–GPU đồng bộ liên tục.
  3. **Compute precision:** Chạy thuần FP32 nên chưa khai thác Tensor Core FP16 trên Turing (`sm_75`).

## 2. Bảng tổng hợp các lượt đo

| Tag | Thay đổi chính | Train (img/s) | Train Speedup | Infer (img/s) | Infer Speedup | Infer p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | Code gốc (`batch=16, workers=0, CPU PIL, FP32`) | 841 | 1.00× | 1,639 | 1.00× | 4.59 | 0.2 | 1.000 |
| `workers8_only` | Chỉ tăng `NUM_WORKERS = 8` trên 4 vCPU | 920 | 1.09× | 1,841 | 1.12× | 5.77 | 0.4 | 1.000 |
| `gpu_preprocess` | Gửi `uint8` 32×32 + resize/normalize trên GPU + `workers=2`, `pin_memory`, `non_blocking` | 1,054 | 1.25× | 2,717 | 1.66× | 6.12 | 0.2 | ≥ 0.98 |
| `batch128` | Tăng `BATCH_SIZE = 128`, `INFER_BATCH = 128` | 2,344 | 2.79× | 8,443 | 5.15× | 14.39 | 0.2 | ≥ 0.98 |
| **`amp_fp16`** | Bật AMP FP16 (`autocast` + `GradScaler`) + `channels_last` + `cudnn.benchmark` | **3,169** | **3.77×** | **18,884** | **11.52×** | **8.03** | **0.2** | **≥ 0.98** |

## 3. Phân tích từng lượt

1. **`workers8_only` (thay đổi KHÔNG giúp ích đáng kể — bắt buộc phân tích):**
   - *Nút thắt nhắm tới:* `data_wait_ms = 6.27 ms` khi `NUM_WORKERS = 0`.
   - *Thay đổi:* Tăng `NUM_WORKERS = 8` nhưng giữ nguyên PIL resize trên CPU và `batch = 16`.
   - *Kết quả:* Train chỉ tăng nhẹ `841 → 920 img/s` (+9%), infer `1,639 → 1,841 img/s` (+12%), trong khi **p95 latency tệ hơn** (`4.59 → 5.77 ms`) và **cold start tăng gấp đôi** (`0.2s → 0.4s`).
   - *Vì sao:* Máy Kaggle chỉ có **4 vCPU**, mở 8 worker gây oversubscription (tranh chấp CPU/context-switch) và tốn thêm thời gian khởi tạo/IPC giữa 8 process, trong khi nút thắt chính (72% thời gian) vẫn là `compute_ms` do batch 16 và FP32.

2. **`gpu_preprocess`:**
   - *Nút thắt:* PIL resize trên CPU + truyền tensor `float32` 64×64 (lớn gấp 16× so với `uint8` 32×32).
   - *Thay đổi:* Trả `uint8` 32×32 từ Dataset, `NUM_WORKERS = 2`, `pin_memory=True`, `non_blocking=True`, thực hiện `F.interpolate` + normalize trên GPU, bỏ `loss.item()` mỗi step.
   - *Kết quả:* Train `841 → 1,054 img/s` (1.25×), Infer `1,639 → 2,717 img/s` (1.66×).

3. **`batch128`:**
   - *Nút thắt:* Batch 16 không đủ bão hòa các SM của Tesla T4; overhead launch kernel chiếm tỷ trọng cao.
   - *Thay đổi:* Tăng `BATCH_SIZE = 128`, `INFER_BATCH = 128`.
   - *Kết quả:* Train tăng mạnh lên **2,344 img/s (2.79×)**, Infer lên **8,443 img/s (5.15×)**. Tuy nhiên p95 latency mỗi batch tăng từ `6.12 ms → 14.39 ms` (đánh đổi kinh điển giữa throughput và latency theo batch size).

4. **`amp_fp16` (tag được export vào `results/s1.json`):**
   - *Nút thắt:* Tính toán FP32 chưa dùng Tensor Core FP16 trên Turing (`sm_75`).
   - *Thay đổi:* `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` cho train, `channels_last` memory format + `torch.backends.cudnn.benchmark = True`.
   - *Kết quả:* Train đạt **3,169 img/s (3.77×)**, Infer đạt **18,884 img/s (11.52×)**, đồng thời **giảm p95 latency từ 14.39 ms xuống 8.03 ms** ở cùng batch 128, cold start giữ nguyên **0.243s** và giữ nguyên prediction agreement ≥ 98%.
