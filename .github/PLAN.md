# Kế hoạch: Hardware-, Quantization- & Network-aware NAS cho phân đoạn ảnh y tế trên thiết bị biên

> Cập nhật: 2026-12-05. Code cũ (DARTS UNet++ + Swin/Deformable bridge) đã được gỡ khỏi `main`; lấy lại bằng
> `git checkout legacy-darts-v1 -- <path>`.

## 1. Bối cảnh & mục tiêu

Cơ sở y tế tuyến dưới (trạm y tế xã, phòng khám tư, xe y tế lưu động) thường chỉ có PC/laptop đời cũ không GPU,
Raspberry Pi hoặc điện thoại, đường mạng chập chờn, và không được phép/không muốn đẩy ảnh bệnh nhân lên cloud.

**Mục tiêu cuối:** một framework mà, cho trước *(dataset, thiết bị, điều kiện mạng, ngân sách latency/bộ nhớ)*,
tự tìm ra mạng phân đoạn có Dice tốt nhất **sau khi đã lượng tử hoá và triển khai thật** trên thiết bị đó, và quyết
định nên chạy local, offload hay split (một phần trên thiết bị, phần còn lại trên server).

Ta **không** cạnh tranh "Dice SOTA tuyệt đối": nnU-Net là trần tham chiếu. Ta cạnh tranh trên **đường Pareto
Dice-latency đo thật** trên thiết bị thật.

## 2. Câu hỏi nghiên cứu

| # | Câu hỏi | Đo bằng |
|---|---|---|
| RQ1 | FLOPs/params có dự đoán được latency thật trên CPU/Pi/điện thoại không? | tương quan hạng (Kendall τ) GMACs và p50 latency theo thiết bị |
| RQ2 | INT8 PTQ có luôn nhanh hơn và giữ Dice không? Phụ thuộc kiến trúc thế nào? | ΔDice, speed-up INT8/FP32 theo model × runtime × thiết bị |
| RQ3 | Search có tính đến latency đo thật và quantization có cho Pareto tốt hơn các mạng nhẹ thiết kế tay (UNeXt, EGE-UNet, MobileNet-UNet) không? | hypervolume của Pareto front, cùng recipe huấn luyện |
| RQ4 | Khi nào offload/split có lợi hơn chạy local? Kiến trúc thế nào thì "split-friendly"? | E2E latency theo hồ sơ mạng; số byte truyền ở mỗi điểm split |
| RQ5 | Kiến trúc tìm được có chuyển giao giữa dataset/thiết bị không, hay phải search lại? | ma trận transfer dataset × thiết bị |

## 3. Đóng góp dự kiến

1. **Benchmark mở** về phân đoạn y tế trên thiết bị biên: 8+ mạng × 3+ dataset × 7 biến thể triển khai (ORT/OpenVINO/
   LiteRT × FP32/FP16/INT8) × nhiều thiết bị thật, cùng một recipe huấn luyện và split cố định, không rò rỉ dữ liệu.
2. **Search space thân thiện với edge**: chỉ dùng op export/quantize sạch (conv, depthwise, linear attention dạng
   ReLU ở độ phân giải thấp, bỏ Swin/deformable). Có biến search cho số skip, độ rộng bottleneck và điểm split.
3. **Once-for-all supernet + NSGA-II** với objective là *Dice sau INT8* và *latency đo/predict theo từng thiết bị*,
   thay cho DARTS. Không retrain từng kiến trúc.
4. **Network-aware objective**: E2E latency = compute local + truyền + compute server, theo hồ sơ mạng.
   Search ra kiến trúc có bottleneck nén được để split.
5. (Mở rộng) **Distillation** từ teacher lớn (nnU-Net / MedSAM-family) vào student tìm được.

## 4. Đã làm (phase 0)

- [x] Gỡ code DARTS/Swin/Deformable, gắn tag `legacy-darts-v1`.
- [x] Phát hiện và sửa **rò rỉ dữ liệu** trong code cũ:
  - Kvasir: `kvasir-sessile` (196 ảnh) là tập con của `kvasir-seg`, nên trước đây ảnh test lọt vào train.
  - CVC-ClinicDB: chia ngẫu nhiên theo *frame* khiến các frame liền kề của cùng video nằm ở cả train và test.
    Giờ chia theo *sequence* (dùng `metadata.csv`).
  - Code cũ báo cáo *global Dice* (gộp pixel), trong khi paper báo cáo *mean per-image Dice*. Giờ báo cả hai.
- [x] Split cố định, commit trong `splits/*.json`: Kvasir 800/100/100, CVC 466/79/67 (theo sequence),
  ISIC2018 1815/260/519.
- [x] Pipeline: `edgeseg/` (train, export, quantize, TFLite, split) và `edge/` (tự chứa, chỉ cần numpy + runtime,
  copy lên thiết bị).
- [x] Baselines (cùng recipe: AdamW 1e-3, cosine, 200 epoch, BCE+Dice, 256²): UNet-32/16/8, UNeXt, EGE-UNet,
  U-Net MobileNetV2, U-Net MobileNetV4-S, U-Net ResNet34. nnU-Net 2d (250 epoch) làm trần.
- [x] Export và PTQ: ONNX FP32, ORT INT8 (QDQ, per-channel), OpenVINO FP32/FP16/INT8 (NNCF), LiteRT FP32/INT8 (PT2E).
- [x] Inference server/client, split computing với feature INT8 + zlib, projection theo 6 hồ sơ mạng, `tc netem`.

**Quan sát ban đầu (smoke test, chưa phải số cuối):**
- EGE-UNet (0.07 GMACs) sau ORT-INT8 **chậm gấp đôi** FP32 trên Ryzen: model quá nhỏ và nhiều op không quantize
  được, nên overhead Q/DQ lấn át. Đây là bằng chứng ban đầu cho RQ1/RQ2.
- Split U-Net "ngây thơ" phải gửi 0.6–1.5 MB feature (do skip connection), so với khoảng 12 KB nếu gửi ảnh JPEG.
  Vì vậy split chỉ có lợi nếu kiến trúc được thiết kế cho việc đó (RQ4).

## 5. Lộ trình

### Phase 1: Chiến dịch đo trên thiết bị (1–2 tuần, cần mượn thiết bị ở lab)
Chi tiết thao tác xem `.github/DEVICES.md`.
- Thiết bị mục tiêu, ưu tiên theo thứ tự: Raspberry Pi 5 (và Pi 4 nếu có), laptop CPU Intel đời cũ (i5 gen 8–10),
  PC này (Ryzen 9 9900X, làm cận trên của CPU), 1–2 điện thoại Android (tầm trung + cao cấp), Jetson (nếu có).
- Đo: p50/p90 latency (1 thread / tất cả nhân), E2E kể cả pre/post, RSS, Dice *trên chính thiết bị*,
  sustained 120 s (throttling nhiệt), offload/split qua WiFi thật và `netem`.
- Sản phẩm: `results/REPORT.md` với bảng và Pareto plots. Đủ để viết phần benchmark/motivation của paper.

### Phase 2: Search space và supernet (3–4 tuần)
- Không gian tìm kiếm theo từng stage: số block, độ rộng, kernel 3/5/7 depthwise, expand ratio, và attention có/không
  (chỉ ở stride ≥ 16, dạng linear-attention ReLU kiểu EfficientViT). Thêm skip có/không, kiểu fuse (add/concat),
  độ rộng bottleneck.
- Huấn luyện supernet kiểu once-for-all (progressive shrinking, sandwich rule, in-place distillation).
  Tái dùng `calibrate_bn`/NSGA-II từ tag legacy (`utils/nsga2.py`).
- Latency predictor cho từng thiết bị: lookup table theo block, đo bằng `edge/bench.py`, kiểm định trên 100 subnet
  ngẫu nhiên (mục tiêu RMSE < 10 %).

### Phase 3: Search có tính đến quantization (2 tuần)
- Đánh giá ứng viên bằng Dice sau fake-quant INT8 (QAT ngắn hoặc PTQ + BN calibration).
- Mixed precision theo stage (INT8 / FP16) nếu runtime hỗ trợ.
- Ràng buộc "chỉ chọn op quantize được trên runtime X" để INT8 thật sự nhanh hơn.

### Phase 4: Network-aware (2 tuần)
- Objective E2E theo hồ sơ mạng (`edge/client.py:NETWORKS`). Biến search: điểm split, bỏ skip ở phía server,
  bottleneck nén (1×1 conv + INT8 + entropy coding).
- So sánh local / offload ảnh JPEG / split. Đo thật trên WiFi lab và 4G qua hotspot điện thoại.

### Phase 5: Mở rộng và viết bài (3–4 tuần)
- Distillation từ nnU-Net/MedSAM-family vào student.
- Thêm dataset khác modality (siêu âm BUSI, chụp X-quang) và 1 domain ngoài y tế (xem mục 8) để chứng minh framework
  tổng quát.
- Ablation: bỏ từng objective (latency thật thay bằng FLOPs, PTQ, network) để đo mức đóng góp.

## 6. Ma trận thực nghiệm

| Trục | Giá trị |
|---|---|
| Dataset | Kvasir-SEG, CVC-ClinicDB, ISIC2018 (giai đoạn sau: BUSI, ACDC 2D, 1 domain ngoài y tế) |
| Model | UNet-32/16/8, UNeXt, EGE-UNet, U-Net-MBv2, U-Net-MNv4S, U-Net-R34, nnU-Net (trần), **mạng search ra** |
| Biến thể | ORT FP32/INT8, OpenVINO FP32/FP16/INT8, LiteRT FP32/INT8 (sau này: QAT INT8, mixed precision) |
| Thiết bị | Ryzen 9 9900X, laptop Intel cũ, Pi 5, Pi 4, Android ×2, (Jetson) |
| Threads | 1, tất cả nhân (điện thoại: 4 big cores) |
| Mạng | offline, lan_1g, wifi_good, wifi_busy, 4g, 3g, rural_poor |
| Kết quả đo | Dice/IoU, p50/p90 latency, E2E, RSS, kích thước model, nhiệt/throttling, payload |

## 7. Giao thức đánh giá (để tránh bị reviewer bác)

- Cùng split cố định, cùng recipe, cùng độ phân giải 256² cho mọi model. Seed 0 cho bảng chính; 3 seed cho
  các model nằm trên Pareto front.
- Báo **mean per-image Dice** (như các paper polyp/skin), có kèm global Dice.
- Latency đo batch 1, có warmup, báo p50 và p90, ghi lại runtime version và governor. Số liệu trên thiết bị phải
  do chính thiết bị đo, không suy ra từ FLOPs.
- Dice của bản INT8 phải **đo trên thiết bị** (`edge/evaluate.py`), vì kernel INT8 khác nhau giữa x86 và ARM.
- Báo chi phí search (GPU-giờ) và số lần đo trên thiết bị.

## 8. Ứng dụng thực tế và mở rộng

**Trong y tế** (nên giữ làm câu chuyện chính, vì có động lực rõ ràng nhất):
- Hỗ trợ nội soi: khoanh vùng polyp realtime trên PC cũ cắm vào máy nội soi, không cần GPU, không cần mạng.
- Sàng lọc da liễu bằng điện thoại ở trạm y tế xã: ảnh không rời khỏi máy, giải quyết vấn đề privacy.
- Siêu âm cầm tay (máy siêu âm USB + điện thoại/tablet): phân đoạn tổn thương vú/tuyến giáp.
- Chế độ lai: thiết bị tự xử lý khi mất mạng, offload lên server bệnh viện tuyến trên khi có mạng tốt.
  Framework quyết định điều này dựa trên hồ sơ mạng.

**Ngoài y tế**: framework độc lập với task (chỉ cần ảnh và mask). Nên thêm **một** domain để chứng minh tính tổng quát,
không cần đổi hẳn bài toán:
- Nông nghiệp: phân đoạn lá bệnh / sâu hại bằng điện thoại của nông dân (mạng yếu, máy rẻ, rất hợp với network-aware).
- Hạ tầng: vết nứt mặt đường/bê tông bằng camera trên xe hoặc drone (Pi/Jetson).
- Công nghiệp: lỗi bề mặt sản phẩm trên dây chuyền (PC công nghiệp không GPU).

Khuyến nghị: y tế làm trục chính (3–4 dataset), cộng thêm 1 dataset crack hoặc nông nghiệp ở phase 5.

**Người dùng cuối**: sau phase 5 có thể làm demo app Android (LiteRT + GPU delegate) và web app chạy trên PC phòng khám
(OpenVINO). Kèm một "model card" ghi rõ thiết bị, latency, Dice và giới hạn sử dụng (không thay thế chẩn đoán).

## 9. Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| Mạng search ra không vượt được mạng nhẹ thiết kế tay | Đóng góp chính là benchmark và các phát hiện RQ1/2/4, mạng search là phần cộng thêm. Thêm KD. |
| Không mượn được đủ thiết bị | Latency predictor học từ những thiết bị có được. Dùng ARM cloud (Graviton) làm proxy. |
| Kernel INT8 kém trên ARM cũ (Pi 4) | Báo cáo đúng như đo được. Đó cũng là một phát hiện. |
| Dataset nhỏ khiến kết quả nhiễu | 3 seed, báo khoảng tin cậy, kiểm định Wilcoxon theo từng ảnh. |

## 10. Lệnh thường dùng

```bash
PY=/mnt/data/Application/miniconda3/envs/edgeseg/bin/python          # train/export/OpenVINO
PYT=/mnt/data/Application/miniconda3/envs/edgeseg-tflite/bin/python  # LiteRT/TFLite
$PY -m edgeseg.data kvasir cvc isic2018                 # cache 256px và split cố định
bash scripts/run_baselines.sh                           # train tất cả baseline
bash scripts/deploy_all.sh                              # export, quantize, split cho mọi run
bash scripts/nnunet.sh kvasir 501                       # trần nnU-Net (env riêng)
$PY -m edge.bench --models deploy/kvasir/*/model_*.onnx deploy/kvasir/*/ov_*.xml --device-name ryzen9900x
$PY -m edge.server --deploy deploy/kvasir/unet16 &      # server offload
$PY -m edge.client --deploy deploy/kvasir/unet16 --data cache/kvasir_256_test.npz --modes local full split:1
bash scripts/make_bundle.sh kvasir                      # gói cho thiết bị
$PY -m edgeseg.report                                   # results/REPORT.md và Pareto plots
```
