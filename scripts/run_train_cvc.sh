#!/bin/bash

echo "=========================================="
echo "SUPERNET TRAINING + NSGA-II SEARCH (CVC, SWIN)"
echo "=========================================="

# ==========================================
# Default values
# ==========================================
DATASET_ROOT="./data/cvc"
EPOCHS=30
TRAIN_BATCH=2
VAL_BATCH=2

# ==========================================
# Parse flags
# ==========================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset_root)
            DATASET_ROOT="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --train_batch)
            TRAIN_BATCH="$2"
            shift 2
            ;;
        --val_batch)
            VAL_BATCH="$2"
            shift 2
            ;;
        *)
            echo "Unknown flag: $1"
            echo "Usage: $0 [--dataset_root DATASET_ROOT] [--epochs EPOCHS] [--train_batch TRAIN_BATCH] [--val_batch VAL_BATCH]"
            exit 1
            ;;
    esac
done

echo "  dataset_root: ${DATASET_ROOT}"
echo "  epochs:       ${EPOCHS}"
echo "  train_batch:  ${TRAIN_BATCH}"
echo "  val_batch:    ${VAL_BATCH}"
echo "------------------------------------------"


# CVC-ClinicDB native resolution is 384x288 (non-square, 4:3 ratio).
# datasets/cvc.py now applies PadToSquare first (pads 288-height → 384x384)
# THEN resizes to crop_size x crop_size — no more horizontal 33% squeeze.
#   base_size = 384  →  max(384, 288) = padded square side length
#   crop_size = 256  →  final model input size (divisible by 32)
python cwin/train.py \
    --note "nsga2" \
    --dataset cvc \
    --dataset_root "${DATASET_ROOT}" \
    --layers 7 \
    --input_c 3 \
    --in_channels 3 \
    --loss bcedice \
    --epochs "${EPOCHS}" \
    --train_batch "${TRAIN_BATCH}" \
    --val_batch "${VAL_BATCH}" \
    --train_portion 0.8 \
    --val_portion 0.1 \
    --base_size 384 \
    --crop_size 256 \
    --infer_epoch 4 \
    --gpus 1 \
    --grad_clip 5 \
    --lr 0.025 \
    --lr_min 1e-6 \
    --weight_decay 5e-4 \
    --dropout_prob 0.1 \
    --phase all \
    --nsga_pop_size 40 \
    --nsga_generations 20 \
    --bn_cal_batches 4 \
    --nsga_max_flops 12.0

echo ""
echo "✅ CVC Training completed!"
