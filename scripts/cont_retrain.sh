#!/bin/bash

echo "=========================================="
echo "RETRAINING STAGE - CWIN-UNET on CVC"
echo "=========================================="
echo ""

# ==========================================
# Default values
# ==========================================
DATASET="cvc"
GENOTYPE_NAME="cvc"
DATASET_ROOT="./data/cvc"
EPOCH=400
TRAIN_BATCH=2
VAL_BATCH=2
LOSS="bcedice"
IN_CHANNELS=3

# ==========================================
# Parse flags
# ==========================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --genotype)
            GENOTYPE_NAME="$2"
            shift 2
            ;;
        --dataset_root)
            DATASET_ROOT="$2"
            shift 2
            ;;
        --epoch)
            EPOCH="$2"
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
        --loss)
            LOSS="$2"
            shift 2
            ;;
        --in_channel)
            IN_CHANNELS="$2"
            shift 2
            ;;
        *)
            echo "Unknown flag: $1"
            echo "Usage: $0 [--dataset DATASET] [--genotype GENOTYPE] [--dataset_root DATASET_ROOT] [--epoch EPOCH] [--train_batch TRAIN_BATCH] [--val_batch VAL_BATCH] [--loss LOSS] [--in_channel IN_CHANNELS]"
            exit 1
            ;;
    esac
done

echo "Starting retraining on ${DATASET} dataset..."
echo "------------------------------------------"
echo "  dataset:      ${DATASET}"
echo "  genotype:     ${GENOTYPE_NAME}"
echo "  dataset_root: ${DATASET_ROOT}"
echo "  epoch:        ${EPOCH}"
echo "  train_batch:  ${TRAIN_BATCH}"
echo "  val_batch:    ${VAL_BATCH}"
echo "  loss:         ${LOSS}"
echo "  in_channels:  ${IN_CHANNELS}"
echo "------------------------------------------"

# CVC-ClinicDB native resolution is 384x288 (non-square, 4:3 ratio).
# datasets/cvc.py now applies PadToSquare first (pads the 288-height side
# to make a 384x384 square) THEN resizes to crop_size x crop_size.
# This avoids the 33% horizontal squeeze that previously degraded Dice/Jaccard.
#   base_size = 384  →  max(384, 288) = padded square side length
#   crop_size = 256  →  final model input size (divisible by 32)
python ./cwin/retrain.py \
    --dataset "${DATASET}" \
    --dataset_root "${DATASET_ROOT}" \
    --model layer7_double_deep \
    --genotype_name "${GENOTYPE_NAME}" \
    --note "" \
    --epoch "${EPOCH}" \
    --train_batch "${TRAIN_BATCH}" \
    --val_batch "${VAL_BATCH}" \
    --train_portion 0.7 \
    --val_portion 0.2 \
    --lr 0.00003 \
    --momentum 0.9 \
    --weight_decay 2e-7 \
    --dropout_prob 0.2 \
    --loss "${LOSS}" \
    --base_size 384 \
    --crop_size 256 \
    --layers 7 \
    --init_channels 16 \
    --middle_nodes 4 \
    --in_channels "${IN_CHANNELS}" \
    --nclass 1 \
    --num_workers 2 \
    --gpus 1 \
    --manualSeed 945 \
    --double_down_channel True \
    --enable_pred_visualize \
    --visualize_every 50 \
    --visualize_num_samples 4 \
    --visualize_threshold 0.5 \
    --early_stopping_patience 300 \
    --resume /mnt/data/KHTN2023/Research/cwin-unet/logs/cvc/layer7_double_deep__20261003-203618/model_best.pth.tar

echo "=========================================="
echo "CVC RETRAINING COMPLETED!"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  - Dataset:      ${DATASET}"
echo "  - Dataset Root: ${DATASET_ROOT}"
echo "  - Genotype:     ${GENOTYPE_NAME}"
echo "  - Epochs:       ${EPOCH} (early stopping patience: 300)"
echo "  - Train Batch:  ${TRAIN_BATCH}, Val Batch: ${VAL_BATCH}"
echo "  - Loss:         ${LOSS}"
echo "  - In Channels:  ${IN_CHANNELS}"
echo "  - LR: 0.001, Weight Decay: 2e-4"
echo "  - Dropout: 0.2"
echo ""
echo "Check results in ./logs/${DATASET}/ directory"
