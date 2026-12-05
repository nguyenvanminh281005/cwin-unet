python cwin/train.py \
    --phase search_nsga \
    --resume /mnt/data/KHTN2023/Research/cwin-unet/search_exp/cwin7layers/cvc/nsga2_20261006-084236/supernet_final.pth \
    --dataset cvc \
    --dataset_root ./data/cvc \
    --train_batch 4 \
    --val_batch 4 \
    --nsga_max_flops 20.0 \
    --nsga_pop_size 50 \
    --nsga_generations 30