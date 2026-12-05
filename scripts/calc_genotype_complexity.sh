#!/bin/bash

set -e

GENOTYPE_NAME="${1:-chaos_new}"
IN_CHANNELS="${2:-1}"
CROP_SIZE="${3:-256}"
DEVICE="${4:-cuda}"

python utils/calc_genotype_complexity.py \
    --genotype_name "$GENOTYPE_NAME" \
    --model layer7_double_deep \
    --layers 7 \
    --in_channels "$IN_CHANNELS" \
    --init_channels 16 \
    --nclass 3 \
    --middle_nodes 4 \
    --dropout_prob 0.2 \
    --crop_size "$CROP_SIZE" \
    --use_sharing true \
    --double_down_channel true \
    --aux false \
    --device "$DEVICE"
