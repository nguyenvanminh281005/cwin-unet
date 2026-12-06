#!/usr/bin/env bash
# nnU-Net v2 (2d) accuracy ceiling on exactly our cached 256px images and our fixed split.
#   bash scripts/nnunet.sh kvasir 501 [epochs]     (dataset, nnU-Net dataset id)
# Runs in its own env (nnunetv2 excludes torch 2.9.*). Result: nnunet_data/results_<ds>.json
set -eu
cd "$(dirname "$0")/.."
DS=$1; ID=$2; EP=${3:-250}
PY=/mnt/data/Application/miniconda3/envs/nnunet/bin/python
BIN=/mnt/data/Application/miniconda3/envs/nnunet/bin
export nnUNet_raw=$PWD/nnunet_data/raw nnUNet_preprocessed=$PWD/nnunet_data/preprocessed nnUNet_results=$PWD/nnunet_data/results
NAME=Dataset${ID}_$DS
$PY - <<EOF
import json, os, numpy as np
from PIL import Image
from edgeseg.data import load_split
root = os.path.join(os.environ['nnUNet_raw'], '$NAME')
for d in ('imagesTr', 'labelsTr', 'imagesTs', 'labelsTs'):
    os.makedirs(os.path.join(root, d), exist_ok=True)
n_tr = 0
for split, sub in (('train', 'Tr'), ('val', 'Tr'), ('test', 'Ts')):
    imgs, masks, ids = load_split('$DS', split)
    for im, m, i in zip(imgs, masks, ids):
        Image.fromarray(im).save(f'{root}/images{sub}/{i}_0000.png')
        Image.fromarray(m).save(f'{root}/labels{sub}/{i}.png')
    n_tr += len(ids) if sub == 'Tr' else 0
json.dump({'channel_names': {'0': 'R', '1': 'G', '2': 'B'}, 'labels': {'background': 0, 'target': 1},
           'numTraining': n_tr, 'file_ending': '.png'}, open(f'{root}/dataset.json', 'w'), indent=1)
EOF
$BIN/nnUNetv2_plan_and_preprocess -d $ID -c 2d --verify_dataset_integrity -np 8
$PY - <<EOF
import json, os
from edgeseg.data import load_split
sp = [{'train': list(load_split('$DS', 'train')[2]), 'val': list(load_split('$DS', 'val')[2])}]
json.dump(sp, open(os.path.join(os.environ['nnUNet_preprocessed'], '$NAME', 'splits_final.json'), 'w'))
EOF
$BIN/nnUNetv2_train $ID 2d 0 -tr nnUNetTrainer_$( [ "$EP" = 1 ] && echo 1epoch || echo ${EP}epochs )
OUT=nnunet_data/pred_$DS
$BIN/nnUNetv2_predict -i $nnUNet_raw/$NAME/imagesTs -o $OUT -d $ID -c 2d -f 0 -tr nnUNetTrainer_$( [ "$EP" = 1 ] && echo 1epoch || echo ${EP}epochs ) -chk checkpoint_best.pth
$PY - <<EOF
import json, numpy as np
from PIL import Image
from edge.metrics import SegMeter
from edgeseg.data import load_split
imgs, masks, ids = load_split('$DS', 'test')
m = SegMeter()
for gt, i in zip(masks, ids):
    m.update((np.asarray(Image.open(f'$OUT/{i}.png')) > 0)[None], gt[None])
r = {'model': 'nnunet_2d', 'dataset': '$DS', 'epochs': $EP, 'test': m.result()}
json.dump(r, open('nnunet_data/results_$DS.json', 'w'), indent=1); print(r)
EOF
$PY scripts/nnunet_onnx.py $DS $ID $EP
