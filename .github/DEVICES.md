# Hướng dẫn đo trên thiết bị (ngày lên lab)

## Chuẩn bị ở máy trạm (trước khi đi)

```bash
bash scripts/deploy_all.sh             # nếu chưa chạy
bash scripts/make_bundle.sh kvasir     # -> deploy/bundle_kvasir.tar.gz (model + test set + code edge/)
bash scripts/make_bundle.sh isic2018   # tuỳ chọn, bundle lớn hơn (~70 MB test set)
```

Mang theo: USB/ổ cứng chứa bundle, cáp LAN, sạc, **quạt/tản nhiệt cho Pi** (và ghi rõ có hay không, vì nó ảnh hưởng
đến throttling), điện thoại có thể bật hotspot 4G.

Ghi lại cho **mỗi** thiết bị: model chính xác, RAM, OS, nhiệt độ phòng, nguồn điện (Pi: adapter 5V/5A chính hãng?),
có tản nhiệt không, chế độ nguồn (laptop: cắm sạc + chế độ Performance).

## Raspberry Pi 4/5 (Raspberry Pi OS 64-bit) và laptop/PC Linux

```bash
scp deploy/bundle_kvasir.tar.gz pi@<ip>:~ && ssh pi@<ip>
tar xzf bundle_kvasir.tar.gz && cd bundle
bash setup_device.sh                   # onnxruntime + ai-edge-litert (+ openvino nếu x86)
sudo cpupower frequency-set -g performance 2>/dev/null || echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
bash run_device.sh pi5                 # bench + accuracy + sustained 120 s, khoảng 20–40 phút
vcgencmd get_throttled                 # Pi: 0x0 nghĩa là không bị throttle hoặc thiếu áp
```

Sau đó copy `results/` về máy trạm, vào `results/` của repo.

## Laptop Windows (máy cũ ở phòng khám)

Cài Python 3.11 rồi chạy `pip install numpy pillow onnxruntime openvino`, sau đó:

```bat
python -m edge.bench --models deploy\kvasir\unext\model_int8.onnx deploy\kvasir\unext\ov_int8.xml ... --device-name laptop-i5-8250u
```

(`edge/` không phụ thuộc Linux. Nhiệt độ/governor sẽ để trống.)

## Android

**Cách A, nhanh (Termux, chỉ CPU):** cài Termux từ F-Droid, rồi:

```bash
pkg install python python-numpy python-pillow
pip install onnxruntime || pkg install python-onnxruntime   # tuỳ bản Termux
pip install ai-edge-litert                                    # nếu có wheel cho aarch64/android
```

Sau đó chạy như trên Pi (`bash run_device.sh phone-<chip>`).

**Cách B, chuẩn để báo cáo (LiteRT `benchmark_model`, có GPU/NNAPI delegate):** tải binary `benchmark_model`
(android_aarch64) từ trang release của LiteRT/TensorFlow Lite, rồi:

```bash
adb push deploy/kvasir/unext/tfl_int8.tflite /data/local/tmp/
adb push benchmark_model /data/local/tmp/ && adb shell chmod +x /data/local/tmp/benchmark_model
adb shell /data/local/tmp/benchmark_model --graph=/data/local/tmp/tfl_int8.tflite --num_threads=4 --num_runs=100
adb shell /data/local/tmp/benchmark_model --graph=/data/local/tmp/tfl_fp32.tflite --use_gpu=true --num_runs=100
```

Chép output vào `results/phone_<model>.txt`. Phase sau sẽ viết parser.

## Thí nghiệm offload/split (cần 1 server và 1 thiết bị cùng mạng)

Trên server (PC này hoặc máy lab):

```bash
$PY -m edge.server --deploy deploy/kvasir/unet16 --port 8800
```

Trên thiết bị:

```bash
python3 -m edge.client --deploy deploy/kvasir/unet16 --data kvasir_256_test.npz \
   --server http://<ip-server>:8800 --modes local full split:0 split:1 split:2 --link wifi-lab --device-name pi5
```

Lặp lại với mạng được shape (`sudo IFACE=<if> bash scripts/netem.sh 4g` trên **cả hai** đầu) và qua hotspot 4G thật,
đổi `--link` cho đúng. Kết quả nằm ở `results/offload_<device>.jsonl`.
