#!/usr/bin/env bash
# Latency of every deployed variant on this workstation's CPU (1 / 4 / all threads) -> results/bench_<name>.jsonl
#   bash scripts/bench_local.sh [device-name=ryzen9900x]      (run with the GPU jobs idle: they steal CPU)
cd "$(dirname "$0")/.."
NAME=${1:-ryzen9900x}; E=/mnt/data/Application/miniconda3/envs
for d in kvasir cvc isic2018; do
  $E/edgeseg/bin/python -W ignore -m edge.bench --models $(ls deploy/$d/*/model_*.onnx deploy/$d/*/ov_*.xml) --threads 1 4 $(nproc) --device-name $NAME
  $E/edgeseg-tflite/bin/python -W ignore -m edge.bench --models $(ls deploy/$d/*/tfl_*.tflite) --threads 1 4 $(nproc) --device-name $NAME
  $E/edgeseg-tflite/bin/python -W ignore -m edge.evaluate --model $(ls deploy/$d/*/tfl_*.tflite) --data cache/${d}_256_test.npz \
    --threads 8 >> results/accuracy_$NAME.jsonl   # TFLite Dice (deploy.py does not evaluate it)
done
