# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Nguyễn Minh Phúc
- **MSSV:** `2A202603894`
- **Lớp:** K5 · L3/L4 · Track 2
- **Link repo bài nộp:** https://github.com/NgMinPhuc/K5-L3L4-Track2-Day17-NguyenMinhPhuc-2A202603894-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day17
- **Môi trường S1 và laptop S2:**
  - S1 (GPU): Kaggle Interactive Session · NVIDIA Tesla T4 (15,360 MiB, `sm_75`), Driver `580.178.04`, CUDA `13.0`, PyTorch `2.11.0+cu130`, 4 vCPU (`results/env.json`).
  - S2 & S3 (Laptop): macOS · Python `3.11.9`, `spawn` pool & local IO server đạt (`results/local.json`).
- **Nguồn S1:** Số đo thực tế trên GPU NVIDIA Tesla T4 (`valid: true`), không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

Bài lab đi theo 3 chặng nối tiếp nhau:
1. **CP1 & CP2 (S1 — 1 GPU):** Khai báo `submission/student.txt`, kiểm tra môi trường GPU & laptop, đo baseline và profile trên Tesla T4 (`data_wait = 6.27 ms`, `compute = 16.29 ms`). Thực hiện 4 lượt sửa `lab/s1/pipeline.py` (gồm 1 lượt `workers8_only` không hiệu quả do oversubscription 4 vCPU, sau đó `gpu_preprocess`, `batch128`, `amp_fp16`), đẩy infer từ `1,639 → 18,884 img/s` (**11.52×**) và train từ `841 → 3,169 img/s` (**3.77×**), export `results/s1.json`.
2. **CP3 & CP4 (S2 — Cụm trên laptop):** Viết và commit `submission/s2/predictions.yaml` trước khi đo (`3dac987`), sửa `demo_spawn.py` và `executors.py` cho `spawn` + `asyncio`, đo đủ 12/12 ô matrix và đường scaling Amdahl (1/2/4/8 process). Sửa `shard.py` bằng `blake2b` + full `parcel_id` (imbalance `1.03×`, 0 trùng/mất) và viết `policy_queue` trong `policy.py` (giảm p95 wait từ `217s` xuống `2s`, đạt `8/8` trên 6 seed).
3. **CP5 (S3 — Thiết kế scale 100×):** Thiết kế hệ thống **LogiX-VN Parcel Vision 100×** (`design.yaml`, `DESIGN.md`, 3 manifests K8s/KEDA) dẫn trực tiếp số đo từ S1 và S2, đạt `19/19` consistency checks.

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [s1.json](../../results/s1.json) (export từ tag `amp_fp16`)
- Raw benchmark & profile:
  - `results/s1/bench_baseline.json`, `results/s1/profile_baseline_summary.json`
  - `results/s1/bench_workers8_only.json` (thay đổi không giúp ích: train chỉ +9%, p95 latency tăng `4.59 → 5.77 ms`, cold start tăng gấp đôi `0.2s → 0.4s` do oversubscription 8 workers trên 4 vCPU)
  - `results/s1/bench_gpu_preprocess.json`, `results/s1/bench_batch128.json`, `results/s1/bench_amp_fp16.json`

### S2 — Cụm worker
- Dự đoán ban đầu (commit `3dac987` trước khi chạy matrix): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Kết quả export: [s2.json](../../results/s2.json)
- Raw results: `results/s2/matrix.json` (12/12 ô), `results/s2/scale_w1_processes.json`, `results/s2/shard.json` (imbalance `1.03×`), `results/s2/autoscale_cpu_sim.json` (`p95 wait = 217s`), `results/s2/autoscale_queue_sim.json` (`p95 wait = 2s`).

### S3 — Thiết kế scale
- Ứng dụng: **LogiX-VN Parcel Vision 100×** (5,000 RPS peak, SLO p95 < 100 ms)
- File thiết kế: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) (trả lời đủ 8 câu hỏi)
- Manifests:
  - [api-ingest-deployment.yaml](../../submission/s3/manifests/api-ingest-deployment.yaml)
  - [gpu-infer-deployment.yaml](../../submission/s3/manifests/gpu-infer-deployment.yaml)
  - [gpu-infer-scaledobject.yaml](../../submission/s3/manifests/gpu-infer-scaledobject.yaml)

## 4. Quyết định kỹ thuật

- **Chuyển tiền xử lý ảnh sang GPU + AMP FP16 (`pipeline.py`):** Giảm băng thông PCIe bằng `uint8` 32×32 và tận dụng Tensor Core FP16 trên T4 giúp infer tăng `11.52×` đồng thời giữ `p95 = 8.03 ms` ở batch 128.
- **Autoscale theo `queue_depth` thay vì CPU (`policy.py`, commit `47fd735`):** Tác vụ IO-bound giữ CPU ở ~15% nên `policy_cpu` không scale (`p95 wait = 217s`); `policy_queue` tính số worker cần thiết từ `waiting / (capacity * DECIDE_EVERY)` + `ready` kèm cooldown tỷ lệ với `cold_s`, đưa `p95 wait` về `2s` và đạt `8/8` điểm chi phí.
- **Con số bảo vệ trong vấn đáp:** `replicas_peak = 3` của tầng `gpu-infer` (đơn vị: pod/GPU Tesla T4). Tính bằng $\lceil \lambda / (X \cdot \rho) \rceil = \lceil 5000 / (3000 \times 0.7) \rceil = 3$, với $X = 3{,}000\text{ req/s}$ là mức sustained bảo thủ lấy từ benchmark S1 (`18,884 img/s`). Nếu tải peak tăng gấp đôi lên `10,000 RPS` hoặc giảm $\rho$ xuống `0.5`, số replica peak sẽ tăng tương ứng lên `5` hoặc `4` pods.

## 5. Khó khăn và cách xử lý

1. **Kaggle CLI chạy nền (`kaggle kernels push`) bị treo `QUEUED`:** Hàng đợi batch GPU T4 x2 bị tắc lâu. *Xử lý:* Push notebook với `--no-run` rồi chạy chế độ Interactive trên Kaggle (lên GPU trong ~15s).
2. **Lỗi `load_state_dict` ở S1 khi bọc `ParcelNet`:** `bench.py`'s `_reference_preds()` load trọng số trực tiếp vào `resnet18` nguyên bản nên không khớp key `backbone.*`. *Xử lý:* Giữ nguyên `build_model()` trả `resnet18(num_classes=10)` và đặt bước `_prep_batch` trong `train_one_epoch()` / `infer_step()`.
3. **Tinh chỉnh `policy_queue` đạt `8/8`:** Bản đầu chặn scale-up khi `drain_s <= cold_s` làm tăng wait time trên các seed có `cold_s` lớn (`3/8` điểm). *Xử lý:* Tính trực tiếp `active_workers + ceil(waiting / (capacity * DECIDE_EVERY))` kèm cooldown `max(15s, cold_s)` → đạt `8/8` trên cả 6 seed.

## 6. Tự đánh giá

- **Tiến độ checkpoint:** Hoàn thành đủ **CP1, CP2, CP3, CP4, CP5** (`14/14` trên `python3 run.py status`).
- **Điểm tự kiểm (`python3 run.py grade`):** **67/67 điểm script ước tính** (S1: `25/25`, S2: `30/30`, S3: `12/12` với `19/19` consistency checks). Phần **33 điểm TA** (đánh giá chiều sâu phân tích, thiết kế S3 và vấn đáp 2 phút) chưa chấm.
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity) để hỗ trợ debug lỗi môi trường/code (`pipeline.py`, `executors.py`, `shard.py`, `policy.py`), kiểm tra tính nhất quán số liệu `design.yaml` và hoàn thiện cấu trúc tài liệu theo thông báo cho phép dùng AI của ban tổ chức; toàn bộ phép đo GPU S1, benchmark S2 và kiểm tra `grade`/`s3 check` đều được chạy và xác thực trực tiếp từ dữ liệu thật của bài.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn trong repo đề bài (`docs/setup.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `RUBRIC.md`).
- PyTorch AMP & DataLoader documentation (https://pytorch.org/docs/stable/amp.html).
- KEDA ScaledObject specification (https://keda.sh/docs/concepts/scaling-deployments/).
