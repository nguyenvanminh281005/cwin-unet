#!/usr/bin/env bash
# After training: export + quantise every run (ONNX, ORT-INT8, OpenVINO fp32/fp16/int8, TFLite fp32/int8),
# export split heads/tails for the U-Net family, then benchmark everything on THIS machine's CPU.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/data/Application/miniconda3/envs/edgeseg/bin/python}
PYT=${PYT:-/mnt/data/Application/miniconda3/envs/edgeseg-tflite/bin/python}
mkdir -p logs
for r in runs/*/*/; do
  r=${r%/}; [ -f $r/best.pt ] || continue
  d=deploy/${r#runs/}
  [ -f $d/deploy.json ] || $PY -W ignore -m edgeseg.deploy --run $r >> logs/deploy.log 2>&1
  [ -f $d/tflite.json ] || $PYT -m edgeseg.to_tflite --run $r >> logs/deploy.log 2>&1
  case $(basename $r) in unet*) [ -f $d/split/split.json ] || $PY -W ignore -m edgeseg.split --run $r >> logs/deploy.log 2>&1 ;; esac
  echo "deployed $r"
done
