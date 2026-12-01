# S2 · Phân tích kết quả cụm worker và autoscaler

## 1. So sánh dự đoán ban đầu (`predictions.yaml`) với số đo thực tế (`matrix.json`, `n=8`)

File `submission/s2/predictions.yaml` được lưu và commit ở commit `3dac987` **trước khi** chạy `python3 run.py s2 matrix`.

| Workload | Bản chất | Mode | Dự đoán | Thực đo | Nhận xét / Giải thích chênh lệch |
|---|---|---|---:|---:|---|
| `w1_route_cost` | Thuần Python CPU-bound | `threads` | 0.9× | **1.04×** | Khớp dự đoán: GIL chặn các thread chạy song song bytecode Python. |
| `w1_route_cost` | Thuần Python CPU-bound | `processes` | 5.5× | **1.99×** | Thấp hơn dự đoán: overhead `spawn` + pickle/IPC lớn so với tổng thời gian ngắn (3.14s) và giới hạn nhân hiệu năng. |
| `w1_route_cost` | Thuần Python CPU-bound | `async` | 1.0× | **0.83×** | Khớp hướng: chạy 1 luồng + thêm overhead event loop nên chậm hơn tuần tự. |
| `w2_checksum` | Thư viện C (nhả GIL) | `threads` | 5.0× | **7.98×** | Vượt dự đoán: thư viện C nhả GIL hoàn toàn, threads không tốn chi phí `spawn`/IPC nên đạt gần tuyến tính 8×. |
| `w2_checksum` | Thư viện C (nhả GIL) | `processes` | 5.5× | **2.65×** | Thấp hơn nhiều so với threads do phải serialize/copy dữ liệu lớn qua IPC giữa các process `spawn`. |
| `w2_checksum` | Thư viện C (nhả GIL) | `async` | 1.0× | **1.23×** | Gần 1× vì CPU-bound không song song được trên 1 event loop. |
| `w3_remote_call` | IO-bound (HTTP local) | `threads` | 7.0× | **7.14×** | Rất sát dự đoán: chồng lấp thời gian chờ IO hiệu quả. |
| `w3_remote_call` | IO-bound (HTTP local) | `processes` | 6.5× | **3.18×** | Thấp hơn dự đoán do overhead khởi tạo 8 process `spawn` chiếm tỷ trọng lớn trên tác vụ ngắn (6.21s → 1.95s). |
| `w3_remote_call` | IO-bound (HTTP local) | `async` | 7.5× | **7.16×** | Rất sát dự đoán: `asyncio.Semaphore(8)` chồng lấp IO tốt với overhead thấp nhất. |

## 2. Đường scaling và định luật Amdahl (`scale_w1_processes.json`)

- `n = 1`: `S = 1.00×`, hiệu suất `100%` (6.07s)
- `n = 2`: `S = 2.17×`, hiệu suất `109%` (2.79s)
- `n = 4`: `S = 3.80×`, hiệu suất `95%` (1.60s)
- `n = 8`: `S = 3.88×`, hiệu suất `49%` (1.56s)

Theo định luật Amdahl $S(n) = \frac{1}{s + (1 - s)/n}$, tại $n = 8$ với $S(8) = 3.88$, phần tuần tự hiệu dụng $s \approx \frac{1/3.88 - 1/8}{1 - 1/8} \approx 0.15$ (~15% gồm khởi tạo `spawn`, phân phối task, gom kết quả và giới hạn số performance core của CPU laptop). Từ 4 lên 8 process gần như bão hòa (`3.80× → 3.88×`, efficiency tụt xuống `49%`).

## 3. Chia dữ liệu (`shard.json`)

- **2 lỗi trong code gốc:**
  1. `shard_key` lấy `parcel_id.split("-")[0]` (mã kho depot) → lệch tải nặng vì phần lớn kiện hàng tập trung ở vài kho lớn.
  2. `shard_of` dùng `hash(key) % n` → Python random hóa `PYTHONHASHSEED` theo từng process `spawn`, khiến mỗi worker tính ra một giá trị hash khác nhau → trùng kiện và mất kiện.
- **Cách sửa:** Dùng toàn bộ `parcel_id` làm khóa và dùng `hashlib.blake2b(..., digest_size=8)` ổn định giữa mọi process.
- **Kết quả:** `6000/6000` kiện xử lý đúng 1 lần, `0` trùng, `0` mất, **imbalance = 1.03×** (≤ 1.25).

## 4. So sánh hai policy autoscale (`autoscale_cpu_sim.json` vs `autoscale_queue_sim.json`)

| Policy | p95 Wait (s) | Nhận xét |
|---|---:|---|
| `policy_cpu` (baseline) | **217.0s** | Với tác vụ IO-bound, CPU của worker chỉ loanh quanh ~15% (thấp hơn ngưỡng 60%) dù hàng đợi phình lên >1,800 task → HPA theo CPU **không bao giờ scale up**. |
| `policy_queue` (tự viết) | **2.0s** | Scale trực tiếp theo `waiting` + `running` quy đổi theo năng lực `capacity * DECIDE_EVERY` của mỗi worker, kèm cửa sổ ổn định `cooldown = max(15s, cold_s)` khi scale down. Giảm p95 wait hơn **100×** và đạt chi phí `×0.70`–`×1.02` so với reference trên cả 6 seed công khai (**8/8 điểm**). |
