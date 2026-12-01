# LogiX-VN Parcel Vision 100×

> Thiết kế mở rộng dịch vụ phân loại ảnh kiện hàng từ 1 trạm phân loại lên **100 trung tâm phân loại vùng toàn quốc**. Toàn bộ con số khớp 100% với [design.yaml](design.yaml), [results/s1.json](../../results/s1.json) và [results/s2.json](../../results/s2.json).

## 1. Ứng dụng và tải
- **Ứng dụng:** Phân loại ảnh kiện hàng real-time tại băng chuyền tự động cho 100 trung tâm phân loại vùng của LogiX-VN.
- **Tải giả định:**
  - Peak $\lambda_{\text{peak}} = 5{,}000\text{ req/s}$ (100 trạm × 50 kiện/giây trong giờ cao điểm flash sale 11.11 / 12.12).
  - Tỷ lệ đỉnh/trung bình `peak_to_avg = 5` → tải trung bình $\lambda_{\text{avg}} \approx 1{,}000\text{ req/s}$ (~86.4 triệu request/ngày).
  - **SLO:** `p95 < 100 ms` (cửa phân luồng băng chuyền cần quyết định trong < 100 ms).

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào
- Từ **S1 (`results/s1.json`)**: trên 1 Tesla T4, ResNet-18 tối ưu AMP FP16 + GPU preprocess đạt **18,884 img/s** ở batch 128 (`p95 = 8.03 ms`, `T_cold = 0.243s`). Ở môi trường production với dynamic batching, network/serialization overhead và giới hạn SLO 100 ms, mỗi replica T4 duy trì an toàn $X_{\text{gpu}} = 3{,}000\text{ req/s}$ (`W = 12 ms`).
- Từ **S2 (`results/s2.json`)**: tầng nhận ảnh & gọi dịch vụ là **IO-bound** — dùng CPU utilization để autoscale thất bại nặng (`p95 wait = 217s`), trong khi scale theo `queue_depth` kéo `p95 wait` xuống **2s**. Vì vậy nút thắt tiềm ẩn khi tải đột biến là **hàng đợi trước GPU** nếu không tách tầng IO và scale theo độ sâu hàng đợi.

## 3. Sizing (theo Little's Law & mục tiêu utilization $\rho = 0.7$)
- **Tầng 1 — `api-ingest` (CPU/IO-bound):**
  - $X = 800\text{ req/s}$, $\rho = 0.7$, $W = 0.015\text{ s}$
  - $\text{replicas\_peak} = \lceil 5000 / (800 \times 0.7) \rceil = \lceil 8.93 \rceil = \mathbf{9}$ (tối thiểu `2` replica cho HA)
  - $L = \lambda W = 5000 \times 0.015 = \mathbf{75}$ requests in-flight
- **Tầng 2 — `gpu-infer` (GPU-bound, Tesla T4):**
  - $X = 3{,}000\text{ req/s}$, $\rho = 0.7$, $W = 0.012\text{ s}$, $T_{\text{cold}} = 0.243\text{ s}$
  - $\text{replicas\_peak} = \lceil 5000 / (3000 \times 0.7) \rceil = \lceil 2.38 \rceil = \mathbf{3}$ (tối thiểu `1` replica, `maxReplicaCount = 6` để có headroom cho burst & lỗi node)
  - $L = \lambda W = 5000 \times 0.012 = \mathbf{60}$ requests in-flight
  - Headroom trong thời gian cold start: $\lambda \cdot T_{\text{cold}} = 5000 \times 0.243 \approx 1{,}215$ requests (được đệm bởi hàng đợi và 30% headroom từ $\rho = 0.7$).

## 4. Kiến trúc
```mermaid
flowchart LR
  CAM[100 Trạm Camera<br/>5,000 RPS peak] --> LB[Ingress / Load Balancer]
  LB --> API[api-ingest Deployment<br/>2..9 pods · CPU/IO · concurrency]
  API --> Q[(Queue / Dynamic Batcher)]
  Q --> GPU[gpu-infer Deployment<br/>1..6 pods · Tesla T4 FP16]
  PROM[Prometheus] -.->|parcel_infer_queue_depth| KEDA[KEDA ScaledObject]
  KEDA -.->|scale 1..6| GPU
```

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
- **Loại GPU:** **NVIDIA Tesla T4** (16 GB VRAM, Tensor Core FP16 `sm_75`) — đã đo trực tiếp ở S1 đạt `18,884 img/s`, giá rẻ (~$0.526/GPU-giờ).
- **Số lượng & chia sẻ:** `1 GPU dedicated / replica` (`nvidia.com/gpu: 1`, `sharing: dedicated`), từ **1 replica** (off-peak) đến **3 replicas** (peak) và trần **6 replicas** (burst). Không dùng MIG (T4 không hỗ trợ MIG) và không dùng time-slicing để tránh nhiễu p95 latency.

## 6. Manifest (`submission/s3/manifests/`)
- [api-ingest-deployment.yaml](manifests/api-ingest-deployment.yaml): Deployment + Service cho tầng ingest kèm `readinessProbe /healthz`.
- [gpu-infer-deployment.yaml](manifests/gpu-infer-deployment.yaml): Deployment yêu cầu `nvidia.com/gpu: 1`, `nodeSelector: nvidia-tesla-t4`, `readinessProbe /ready`.
- [gpu-infer-scaledobject.yaml](manifests/gpu-infer-scaledobject.yaml): KEDA `ScaledObject` scale `gpu-infer` từ 1 đến 6 dựa trên `parcel_infer_queue_depth` (polling 5s, cooldown 30s).

## 7. Khi nó hỏng (3 failure modes)
1. **Burst flash sale vượt công suất GPU:** *Detect:* `parcel_infer_queue_depth > 150` hoặc p95 wait > 30 ms trong 10s → *Respond:* KEDA scale `gpu-infer` lên tối đa 6 pods; nếu vẫn bão hòa, hạ tải các lượt quét lại không thiết yếu sang làn quét mã vạch dự phòng.
2. **Chết 1 node GPU T4 / lỗi CUDA Xid hoặc OOM:** *Detect:* `readinessProbe /ready` fail 2 lần liên tiếp hoặc DCGM báo Xid error → *Respond:* Kubernetes loại pod khỏi Service ngay lập tức, reschedule lên node GPU khỏe; các replica còn lại gánh tải bằng phần headroom 30%.
3. **Ảnh camera hỏng hoặc quá kích thước (> 1 MB):** *Detect:* tỷ lệ lỗi 4xx/decode tại `api-ingest` > 1% hoặc p95 ingest > 40 ms → *Respond:* chặn ngay tại `api-ingest` (trả 400), đẩy kiện sang làn kiểm tra thủ công để không làm tắc batcher GPU.

## 8. Chi phí và một phương án rẻ hơn
- **Chi phí hiện tại (Tesla T4 on-demand ~$0.526/GPU-giờ):**
  - Tối thiểu (1 GPU × 24h): **24 GPU-giờ/ngày** (~$12.62/ngày).
  - Cao điểm (3 GPU × 24h): **72 GPU-giờ/ngày** (~$37.87/ngày).
  - Trung bình thực tế (~40 GPU-giờ/ngày cho 86.4M req/ngày): **~$0.00025 / 1,000 requests**.
- **Phương án rẻ hơn:** Chạy **1 replica On-Demand** làm nền (24/7) + các replica scale-out (replica 2..6) chạy trên **Spot/Preemptible T4 instances** (rẻ hơn ~60–70%, ~$0.16/GPU-giờ), kết hợp INT8 TensorRT để tăng throughput thêm ~1.5–2× → giảm tổng chi phí GPU xuống khoảng **40–50%** mà vẫn giữ được SLO nhờ `readinessProbe` + KEDA.
