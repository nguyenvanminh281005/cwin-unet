#!/bin/bash

# ==============================================================================
# Example Usage Examples (Copy & Paste to Run):
# ==============================================================================
#
# 1. ISIC2018 Dataset:
#    ./scripts/test.sh --datasets isic2018 --num_samples 20 --cwin_genotype isic2018_new --in_channels 3 --cwin_checkpoint ./logs/isic2018/layer7_double_deep__20260422-015659/model_best.pth.tar
#
# 2. ACDC Dataset:
#    ./scripts/test.sh --datasets acdc --num_samples 20 --cwin_genotype acdc_genotypes_swin --in_channels 3 --cwin_checkpoint ./logs/acdc/layer7_double_deep_optimized_swin1_20260327-231928/model_best.pth.tar
#
# 3. CHAOS Dataset:
#    ./scripts/test.sh --datasets chaos --num_samples 20 --cwin_genotype chaos_new --in_channels 1 --cwin_checkpoint ./logs/chaos/layer7_double_deep__20260618-203843/model_best.pth.tar
#
# 4. CVC Dataset:
#    ./scripts/test.sh --datasets cvc --num_samples 20 --cwin_genotype cvc_deformable --in_channels 3 --cwin_checkpoint ./logs/cvc/layer7_double_deep__20260612-151637/model_best.pth.tar
#
# 5. COVID Dataset:
#    ./scripts/test.sh --datasets covid --num_samples 20 --cwin_genotype covid19_swin --in_channels 3 --cwin_checkpoint ./logs/covid/layer7_double_deep__20260422-022722/model_best.pth.tar
# ==============================================================================

# ==========================================
# Default values
# ==========================================
DATASETS="chaos"
NUM_SAMPLES=20
CWIN_CHECKPOINT="./logs/chaos/layer7_double_deep__20260618-203843/model_best.pth.tar"
CWIN_GENOTYPE="chaos_new"
IN_CHANNELS=1
SPLIT="valid"
BASE_SIZE=256
CROP_SIZE=256
IMAGE_PATH=""

# ==========================================
# Parse flags
# ==========================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --datasets)
            DATASETS="$2"
            shift 2
            ;;
        --num_samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --cwin_checkpoint)
            CWIN_CHECKPOINT="$2"
            shift 2
            ;;
        --cwin_genotype)
            CWIN_GENOTYPE="$2"
            shift 2
            ;;
        --in_channels)
            IN_CHANNELS="$2"
            shift 2
            ;;
        --image_path)
            IMAGE_PATH="$2"
            shift 2
            ;;
        *)
            echo "Unknown flag: $1"
            echo "Usage: $0 [--datasets DATASETS] [--num_samples NUM_SAMPLES] [--cwin_checkpoint CWIN_CHECKPOINT] [--cwin_genotype CWIN_GENOTYPE] [--in_channels IN_CHANNELS]"
            exit 1
            ;;
    esac
done

# Dynamically set base_size, val_portion, and split_seed based on dataset.
# These MUST match the values used during retrain for the correct split boundary.
OUTPUT_DIR="./results"
VAL_PORTION=0.1   # default: CHAOS, ACDC
SPLIT_SEED=946     # used only by CVC (shuffled split)

CWIN_NCLASS=1
SWIN_NUM_CLASSES=2

if [ "${DATASETS}" = "acdc" ]; then
    BASE_SIZE=256
    VAL_PORTION=0.1
    CWIN_NCLASS=1
    SWIN_NUM_CLASSES=4
elif [ "${DATASETS}" = "cvc" ]; then
    # CVC-ClinicDB: native 384x288 → PadToSquare → 384x384 → resize 256x256
    BASE_SIZE=384
    VAL_PORTION=0.3   # matches run_retrain_cvc.sh
elif [ "${DATASETS}" = "isic2018" ]; then
    # ISIC2018: RandomScaleCrop uses base_size — MUST be 256
    BASE_SIZE=256
    VAL_PORTION=0.2   # matches run_retrain_isic2018.sh
elif [ "${DATASETS}" = "covid" ]; then
    BASE_SIZE=256
    VAL_PORTION=0.1
else
    # CHAOS, and others: square images, fixed resize
    BASE_SIZE=256
    VAL_PORTION=0.1
fi

echo "=========================================="
echo "RUNNING INFERENCE & VISUALIZATION COMPARISON"
echo "=========================================="
echo "  datasets:        ${DATASETS}"
echo "  split:           ${SPLIT}"
echo "  num_samples:     ${NUM_SAMPLES}"
echo "  output_dir:      ${OUTPUT_DIR}"
echo "  cwin_checkpoint: ${CWIN_CHECKPOINT}"
echo "  cwin_genotype:   ${CWIN_GENOTYPE}"
echo "  cwin_nclass:     ${CWIN_NCLASS}"
echo "  swin_num_classes:${SWIN_NUM_CLASSES}"
echo "  in_channels:     ${IN_CHANNELS}"
echo "  base_size:       ${BASE_SIZE}"
echo "  crop_size:       ${CROP_SIZE}"
echo "  val_portion:     ${VAL_PORTION}"
echo "------------------------------------------"

python ./cwin/visualize.py \
    --datasets "${DATASETS}" \
    --split "${SPLIT}" \
    --num_samples "${NUM_SAMPLES}" \
    --output_dir "${OUTPUT_DIR}" \
    --cwin_checkpoint "${CWIN_CHECKPOINT}" \
    --cwin_genotype "${CWIN_GENOTYPE}" \
    --cwin_nclass "${CWIN_NCLASS}" \
    --swin_num_classes "${SWIN_NUM_CLASSES}" \
    --base_size "${BASE_SIZE}" \
    --crop_size "${CROP_SIZE}" \
    --in_channels "${IN_CHANNELS}" \
    --val_portion "${VAL_PORTION}" \
    --split_seed "${SPLIT_SEED}" \
    ${IMAGE_PATH:+--image_path "$IMAGE_PATH"}

echo ""
echo "✅ Inference and comparison visualization completed!"