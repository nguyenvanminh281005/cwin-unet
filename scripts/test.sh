# python ./cwin/test.py --checkpoint ./models/model_best_acdc.pth --genotype_name acdc --dataset acdc --split test --train_portion 0.7 --val_portion 0.2 --manualSeed 945 --in_channels 3

# python ./cwin/test.py --checkpoint ./models/model_best_chaos.pth --genotype_name chaos_new --dataset chaos --split test --train_portion 0.7 --val_portion 0.2 --manualSeed 945 --in_channels 1

# python ./cwin/test.py --checkpoint ./models/model_best_isic2018.pth --genotype_name isic --dataset isic2018 --split test --train_portion 0.7 --val_portion 0.2 --manualSeed 945 --in_channels 3

python ./cwin/test.py --checkpoint ./models/model_best_covid.pth --genotype_name covid --dataset covid --split test --train_portion 0.7 --val_portion 0.2 --manualSeed 945 --in_channels 3

# python ./cwin/test.py --checkpoint /mnt/data/KHTN2023/Research/trans-hctnet/logs/cvc/layer7_double_deep__20260821-073040/model_best.pth.tar --genotype_name cvc --dataset cvc --split test --train_portion 0.7 --val_portion 0.2 --manualSeed 945 --in_channels 3