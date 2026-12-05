#!/usr/bin/env bash
# Chain: wait for baseline training -> (GPU) nnU-Net ceiling on 3 datasets  ||  (CPU) deploy + quantise all runs.
cd "$(dirname "$0")/.."
until grep -q "ALL DONE" logs/run_baselines.log 2>/dev/null; do sleep 60; done
bash scripts/run_baselines.sh >> logs/run_baselines.log 2>&1      # re-run anything that failed
( bash scripts/deploy_all.sh > logs/deploy_all.log 2>&1 ) &
( bash scripts/nnunet.sh kvasir 501 > logs/nnunet_kvasir.log 2>&1
  bash scripts/nnunet.sh cvc 502 > logs/nnunet_cvc.log 2>&1
  bash scripts/nnunet.sh isic2018 503 > logs/nnunet_isic2018.log 2>&1 ) &
wait; echo CHAIN DONE
