#!/usr/bin/env bash
# Train every baseline on every dataset with the shared recipe. Two queues share the GPU.
# Usage: bash scripts/run_baselines.sh [datasets...]   (default: kvasir cvc isic2018)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/data/Application/miniconda3/envs/edgeseg/bin/python}
DATASETS=${@:-kvasir cvc isic2018}
Q1="smp_r34 unet16 unext egeunet"
Q2="unet32 smp_mbv2 smp_mnv4s unet8"
run_queue() {
  for ds in $DATASETS; do for m in $1; do
    [ -f runs/$ds/$m/result.json ] && continue
    $PY -m edgeseg.train --model $m --dataset $ds > logs/train_${ds}_${m}.log 2>&1
  done; done
}
run_queue "$Q1" & run_queue "$Q2" & wait
echo ALL DONE
