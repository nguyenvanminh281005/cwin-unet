#!/usr/bin/env bash
# Full device session: accuracy of every deployed variant + latency (1 thread and all cores) +
# a 120 s sustained run of the most relevant models (thermal throttling).
#   bash run_device.sh pi5 [threads...]
set -u
NAME=${1:?device name, e.g. pi5 / pi4 / laptop-i5 / phone-sd8g2}; shift || true
THREADS=${@:-1 $(nproc)}
. .venv/bin/activate 2>/dev/null || true
DS=$(ls *_256_test.npz | head -1); DS=${DS%_256_test.npz}
MODELS=$(ls deploy/$DS/*/model_*.onnx deploy/$DS/*/ov_*.xml deploy/$DS/*/tfl_*.tflite 2>/dev/null)
mkdir -p results
cat /proc/device-tree/model 2>/dev/null; echo
python3 -m edge.bench --models $MODELS --threads $THREADS --device-name $NAME
for m in $(echo $MODELS | tr " " "\n" | grep -v nnunet_2d); do  # nnU-Net graph lacks its z-score norm
  python3 -m edge.evaluate --model $m --data ${DS}_256_test.npz --limit 100 >> results/accuracy_$NAME.jsonl 2>/dev/null || true; done
python3 -m edge.bench --models deploy/$DS/unext/model_int8.onnx deploy/$DS/smp_mbv2/model_int8.onnx deploy/$DS/smp_mbv2/tfl_int8.tflite \
  --threads $(nproc) --runs 20 --sustain 120 --device-name ${NAME}_sustain || true
echo "done -> results/  (copy this folder back to the workstation)"
