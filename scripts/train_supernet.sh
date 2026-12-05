python cwin/train.py \
    --dataset cvc \
    --dataset_root ./data/cvc \
    --epochs 30 \
    --train_batch 4 \
    --val_batch 4 \
    --phase train_supernet \
    --nsga_pop_size 40 \
    --nsga_generations 20 \
    --bn_cal_batches 4