import os
import json
import time
import argparse
from tqdm import tqdm
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import sys
import wandb

# Add current directory and project root to sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_current_dir)
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

try:
    from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7
    from cwin import genotypes
except ImportError:
    from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7
    import genotypes

sys.path.append('../')
from datasets import get_dataloder, datasets_dict
from datasets.isic2018 import ISIC2018Segmentation
from datasets.paths import Path as DatasetPath
from utils import save_checkpoint, calc_parameters_count, get_logger, get_gpus_memory_info, print_parameters_summary
from utils import BinaryIndicatorsMetric, AverageMeter
from utils import BCEDiceLoss, SoftDiceLoss, DiceLoss, WeightedBCEDiceLoss
from utils.losses import DiceLossOnly, FocalDiceLoss
from utils.count_flops import get_model_complexity_info
from tools.pred_gt_visualizer import save_pred_gt_visualization



def build_retrain_dataloaders(args, logger):
    if args.dataset.lower() == 'isic2018':
        root = getattr(args, 'dataset_root', None) or DatasetPath.db_root_dir('isic2018')
        logger.info(f"Using ISIC2018Segmentation loader from datasets/isic2018.py")
        logger.info(f"ISIC2018 dataset root: {root}")

        train_dataset = ISIC2018Segmentation(
            args=args,
            base_dir=root,
            split='train',
            data_limit=args.data_limit,
        )
        val_dataset = ISIC2018Segmentation(
            args=args,
            base_dir=root,
            split='valid',
            data_limit=args.data_limit,
        )

        test_dataset = ISIC2018Segmentation(
            args=args,
            base_dir=root,
            split='test',
            data_limit=args.data_limit,
        )

        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=args.train_batch,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=args.val_batch,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=args.val_batch,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        logger.info(f"ISIC2018 train samples: {len(train_dataset)} | valid samples: {len(val_dataset)} | test samples: {len(test_dataset)}")
        return train_loader, val_loader, test_loader

    train_loader = get_dataloder(args, split_flag="train")
    val_loader = get_dataloder(args, split_flag="valid")
    test_loader = get_dataloder(args, split_flag="test")
    return train_loader, val_loader, test_loader


def summarize_loss_stats(loss_values):
    if not loss_values:
        return {
            'avg': 0.0,
            'min': 0.0,
            'max': 0.0,
            'std': 0.0,
            'first': 0.0,
            'last': 0.0,
        }

    values = np.asarray(loss_values, dtype=np.float32)
    return {
        'avg': float(values.mean()),
        'min': float(values.min()),
        'max': float(values.max()),
        'std': float(values.std()),
        'first': float(values[0]),
        'last': float(values[-1]),
    }


def load_transformer_config_map(config_path, logger):
    if not config_path:
        return {}
    if not os.path.isfile(config_path):
        logger.warning(f"Transformer config file not found: {config_path}")
        return {}

    try:
        with open(config_path, 'r') as f:
            payload = json.load(f)
    except Exception as exc:
        logger.warning(f"Failed to read transformer config file: {exc}")
        return {}

    connections = payload.get("connections", [])
    config_map = {}
    for entry in connections:
        try:
            idx = int(entry.get("connection_idx"))
        except Exception:
            continue
        config_map[idx] = entry

    if config_map:
        logger.info(f"Loaded transformer config for {len(config_map)} connections from {config_path}")
    return config_map


def save_val_prediction_visualization(args, model, val_loader, epoch, logger):
    if not args.enable_pred_visualize:
        return
    if args.visualize_every <= 0:
        return
    if epoch % args.visualize_every != 0:
        return

    model_was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            fallback_batch = None
            for input, target, _ in val_loader:
                if fallback_batch is None:
                    fallback_batch = (input, target)
                # Prefer a batch containing foreground pixels for meaningful preview.
                if torch.sum(target) <= 0:
                    continue

                input = input.to(args.device)
                target = target.to(args.device)
                outputs = model(input)
                pred = outputs[-1] if isinstance(outputs, list) else outputs

                save_dir = os.path.join(args.save_path, args.visualize_dir)
                save_path = os.path.join(save_dir, f"epoch_{epoch:03d}.png")
                saved_path = save_pred_gt_visualization(
                    images=input.detach().cpu(),
                    targets=target.detach().cpu(),
                    preds=pred.detach().cpu(),
                    save_path=save_path,
                    max_samples=args.visualize_num_samples,
                    threshold=args.visualize_threshold,
                    suptitle=f"Validation Prediction vs Ground Truth | Epoch {epoch}",
                )
                if saved_path:
                    logger.info(f"Saved prediction visualization: {saved_path}")
                    if wandb.run and args.log_visualize_to_wandb:
                        wandb.log({
                            'val/pred_vs_gt': wandb.Image(saved_path),
                            'epoch': epoch,
                        })
                return

            if fallback_batch is not None:
                input, target = fallback_batch
                input = input.to(args.device)
                target = target.to(args.device)
                outputs = model(input)
                pred = outputs[-1] if isinstance(outputs, list) else outputs

                save_dir = os.path.join(args.save_path, args.visualize_dir)
                save_path = os.path.join(save_dir, f"epoch_{epoch:03d}.png")
                saved_path = save_pred_gt_visualization(
                    images=input.detach().cpu(),
                    targets=target.detach().cpu(),
                    preds=pred.detach().cpu(),
                    save_path=save_path,
                    max_samples=args.visualize_num_samples,
                    threshold=args.visualize_threshold,
                    suptitle=f"Validation Prediction vs Ground Truth | Epoch {epoch}",
                )
                if saved_path:
                    logger.info(f"Saved prediction visualization (fallback batch): {saved_path}")
                    if wandb.run and args.log_visualize_to_wandb:
                        wandb.log({
                            'val/pred_vs_gt': wandb.Image(saved_path),
                            'epoch': epoch,
                        })
                return
        logger.warning("Visualization skipped: validation loader is empty.")
    except Exception as vis_e:
        logger.warning(f"Could not save validation visualization at epoch {epoch}: {vis_e}")
    finally:
        if model_was_training:
            model.train()

def main(args):
    #################### init logger ###################################
    log_dir = './logs/' + '{}'.format(args.dataset) + '/{}_{}_{}'.format(args.model, args.note,
                                                                         time.strftime('%Y%m%d-%H%M%S'))

    logger = get_logger(log_dir)
    print('RUNDIR: {}'.format(log_dir))
    logger.info('{}-Train'.format(args.model))
    # setting
    args.save_path = log_dir
    args.save_tbx_log = args.save_path + '/tbx_log'
    writer = SummaryWriter(args.save_tbx_log)
    
    # Initialize Weights & Biases
    wandb.init(
        project="cwin-retrain",
        name=f"{args.model}_{args.dataset}_{args.note}_{args.genotype_name}_{time.strftime('%Y%m%d-%H%M%S')}",
        config=vars(args),
        dir=log_dir,
        tags=["retrain", "final_model", args.dataset]
    )
    
    # Store run info for potential deletion on error
    run_path = wandb.run.path if wandb.run else None
    run_id = wandb.run.id if wandb.run else None
    
    try:
        _run_training(args, logger, writer, run_path)
        # Success - finish normally
        wandb.finish()
        writer.close()
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user (Ctrl+C). Keeping wandb run.")
        wandb.finish(exit_code=1)
        writer.close()
        raise
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        logger.info("Deleting wandb run due to error...")
        # First finish the run
        wandb.finish(exit_code=1)
        # Then delete it from wandb servers
        try:
            api = wandb.Api()
            if run_path:
                api.run(run_path).delete()
                logger.info(f"Deleted wandb run: {run_path}")
        except Exception as del_e:
            logger.warning(f"Could not delete wandb run: {del_e}")
        writer.close()
        raise


def _run_training(args, logger, writer, run_path):
    """Main training logic, separated for error handling."""
    # Retrain uses final output only to reduce overfitting/oscillation.
    args.deepsupervision = False
    ##################### init device #################################
    if args.manualSeed is None:
        args.manualSeed = random.randint(1, 10000)
    np.random.seed(args.manualSeed)
    torch.manual_seed(args.manualSeed)
    args.use_cuda = args.gpus > 0 and torch.cuda.is_available()
    args.device = torch.device('cuda' if args.use_cuda else 'cpu')
    if args.use_cuda:
        torch.cuda.manual_seed(args.manualSeed)
        cudnn.benchmark = True
    
    # Log device information
    logger.info("="*60)
    logger.info("DEVICE INFORMATION")
    logger.info("="*60)
    if args.use_cuda:
        logger.info(f"Using device: {args.device}")
        logger.info(f"Number of GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            logger.info(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"cuDNN version: {torch.backends.cudnn.version()}")
    else:
        logger.info("Using device: CPU")
    logger.info("="*60 + "\n")

    ####################### init dataset ###########################################
    train_loader, val_loader, test_loader = build_retrain_dataloaders(args, logger)

    ############init model ###########################
    # Note: Model name is just an identifier for the architecture type
    # The actual cell operations come from the genotype (e.g., discovered_20260104_exp6)
    
    # Load genotype from command line argument
    genotype = eval('genotypes.%s' % args.genotype_name)

    # Optional: load transformer config map (n_head, d_ff) from JSON export
    transformer_config_map = load_transformer_config_map(args.transformer_config_path, logger)
    if not transformer_config_map:
        genotype_configs = getattr(genotype, 'transformer_configs', None)
        if isinstance(genotype_configs, dict):
            transformer_config_map = {
                int(k): v for k, v in genotype_configs.items()
                if isinstance(v, dict)
            }
        elif isinstance(genotype_configs, list):
            transformer_config_map = {}
            for entry in genotype_configs:
                if not isinstance(entry, dict):
                    continue
                if 'connection_idx' not in entry:
                    continue
                try:
                    idx = int(entry.get('connection_idx'))
                except Exception:
                    continue
                transformer_config_map[idx] = entry
        if transformer_config_map:
            logger.info("Using transformer configs from genotype (%d connections)", len(transformer_config_map))
    
    # Transformer settings come from the genotype exported by the search
    transformer_type = getattr(genotype, 'transformer_type', 'swin')
    window_size = getattr(genotype, 'window_size', 7)
    num_encoder_layers = getattr(genotype, 'num_encoder_layers', 4)
    
    # Log transformer configuration
    logger.info("="*60)
    logger.info("TRANSFORMER CONFIGURATION")
    logger.info("="*60)
    logger.info(f"Transformer type: {transformer_type}")
    if transformer_type == 'swin' or transformer_type == 'both':
        logger.info(f"Window size: {window_size}")
    logger.info(f"Encoder layers: {num_encoder_layers}")
    transformer_connections = getattr(genotype, 'transformer_connections', [])
    logger.info(f"Transformer connections: {transformer_connections}")
    if transformer_config_map:
        for conn_idx, cfg in sorted(transformer_config_map.items()):
            prob = cfg.get("prob")
            if prob is None:
                logger.info(
                    "Transformer config conn=%d: d_model=%s, n_head=%s, d_ff=%s, expansion=%s",
                    conn_idx,
                    cfg.get("d_model"),
                    cfg.get("n_head"),
                    cfg.get("d_ff"),
                    cfg.get("expansion"),
                )
            else:
                logger.info(
                    "Transformer config conn=%d: d_model=%s, n_head=%s, d_ff=%s, expansion=%s, prob=%s",
                    conn_idx,
                    cfg.get("d_model"),
                    cfg.get("n_head"),
                    cfg.get("d_ff"),
                    cfg.get("expansion"),
                    prob,
                )
    if hasattr(genotype, 'get_transformer_info'):
        logger.info(f"Genotype info: {genotype.get_transformer_info()}")
    logger.info("="*60)
    
    # Determine layers based on model name
    if 'layer7' in args.model:
        layers = 7
    elif 'layer9' in args.model:
        layers = 9
    else:
        layers = args.layers
    
    # Build model
    model = BuildSinglePthPrune_l7(
        genotype=genotype,
        input_c=args.in_channels,
        c=args.init_channels,
        num_classes=args.nclass,
        meta_node_num=args.middle_nodes,
        layers=layers,
        dp=args.dropout_prob,
        use_sharing=args.use_sharing,
        double_down_channel=args.double_down_channel,
        aux=args.aux,
        transformer_type=transformer_type,
        window_size=window_size,
        num_encoder_layers=num_encoder_layers,
        transformer_configs=transformer_config_map
    )

    if torch.cuda.device_count() > 1 and args.use_cuda:
        logger.info('use: %d gpus', torch.cuda.device_count())
        model = nn.DataParallel(model)

    setting = {k: v for k, v in args._get_kwargs()}
    logger.info(setting)
    logger.info(genotype)
    
    # Log transformer config to wandb
    if wandb.run:
        wandb.config.update({
            'transformer_type': transformer_type,
            'window_size': window_size,
            'num_encoder_layers': num_encoder_layers,
            'transformer_connections': transformer_connections,
            'transformer_config_path': args.transformer_config_path,
        }, allow_val_change=True)
    
    # Print detailed parameter summary
    total_mb, trainable_mb, non_trainable_mb = print_parameters_summary(model, logger)
    logger.info('Total param size = %.6f MB (%.0f parameters)', total_mb, total_mb*1e6)
    logger.info('Trainable param size = %.6f MB (%.0f parameters)', trainable_mb, trainable_mb*1e6)
    # init loss
    if args.loss == 'bce':
        criterion = nn.BCELoss()
    elif args.loss == 'bcelog':
        criterion = nn.BCEWithLogitsLoss()
    elif args.loss == "dice":
        criterion = DiceLoss()
    elif args.loss == "softdice":
        criterion = SoftDiceLoss()
    elif args.loss == 'bcedice':
        criterion = BCEDiceLoss()
    elif args.loss == 'weighted_bcedice':
        criterion = WeightedBCEDiceLoss(
            bce_weight=args.weighted_bce_weight,
            dice_weight=args.weighted_dice_weight,
            auto_weight=(not args.disable_auto_pos_weight),
            fixed_pos_weight=args.fixed_pos_weight,
        )
        logger.info(
            "Using WeightedBCEDiceLoss (bce_weight=%.3f, dice_weight=%.3f, auto_weight=%s, fixed_pos_weight=%s)",
            args.weighted_bce_weight,
            args.weighted_dice_weight,
            str(not args.disable_auto_pos_weight),
            str(args.fixed_pos_weight),
        )
    elif args.loss == 'diceonly':
        criterion = DiceLossOnly()
        logger.info("Using DiceLossOnly (no BCE component)")
    elif args.loss == 'focaldice':
        criterion = FocalDiceLoss(alpha=0.25, gamma=2.0)
        logger.info("Using FocalDiceLoss for handling severe class imbalance")
    else:
        criterion = nn.CrossEntropyLoss()
    if args.use_cuda:
        logger.info("load model and criterion to gpu !")
    model = model.to(args.device)

    # Calculate FLOPs and log it
    try:
        model_to_profile = model.module if isinstance(model, nn.DataParallel) else model
        flops, params = get_model_complexity_info(
            model_to_profile,
            (args.in_channels, args.crop_size, args.crop_size),
            as_strings=False,
            print_per_layer_stat=False
        )
        logger.info('FLOPs: %.2f G', flops / 1e9)
        logger.info('Params: %.2f M', params / 1e6)
        if wandb.run:
            wandb.log({'flops_g': flops / 1e9, 'params_m': params / 1e6})
    except Exception as e:
        logger.error(f"Could not calculate FLOPs: {e}")
        
    criterion = criterion.to(args.device)
    # init optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=args.momentum)
    # init schedulers  Steplr
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epoch)
    # scheduler=torch.optim.lr_scheduler.StepLR(optimizer=optimizer,step_size=30,gamma=0.1,last_epoch=-1)

    ############################### check resume #########################
    start_epoch = 0
    if args.resume is not None:
        if os.path.isfile(args.resume):
            logger.info("Loading model and optimizer from checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume, map_location=args.device)
            start_epoch = checkpoint['epoch']
            optimizer.load_state_dict(checkpoint['optimizer'])
            model.load_state_dict(checkpoint['state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler'])
        else:
            raise FileNotFoundError("No checkpoint found at '{}'".format(args.resume))

    #################################### train and val ########################
    max_value = 0
    best_epoch = 0
    patience_counter = 0
    for epoch in range(start_epoch, args.epoch):
        if args.use_cuda:
            # Track per-epoch memory peaks instead of cumulative run peaks.
            torch.cuda.reset_peak_memory_stats(device=args.device)
        # lr=adjust_learning_rate(args,optimizer,epoch)
        logger.info('Epoch: %d lr %e', epoch, scheduler.get_last_lr()[0])
        # train
        if args.deepsupervision:
            mean_loss, value1, value2, train_loss_stats = train(args, model, criterion, train_loader, optimizer, logger, epoch)
            mr, ms, mp, mf, mjc, md, macc = value1
            mmr, mms, mmp, mmf, mmjc, mmd, mmacc = value2
            logger.info(
                "Epoch:{} Train_Loss:{:.3f} Acc:{:.3f} Dice:{:.3f} Jc:{:.3f}".format(epoch, mean_loss, macc, md, mjc))
            logger.info("                        dmAcc:{:.3f} dmDice:{:.3f} dmJc:{:.3f}".format(mmacc, mmd, mmjc))
            writer.add_scalar('Train/dmAcc', mmacc, epoch)
            writer.add_scalar('Train/dRecall', mmr, epoch)
            writer.add_scalar('Train/dSpecifi', mms, epoch)
            writer.add_scalar('Train/dPrecision', mmp, epoch)
            writer.add_scalar('Train/dF1', mmf, epoch)
            writer.add_scalar('Train/dJc', mmjc, epoch)
            writer.add_scalar('Train/dDice', mmd, epoch)
        else:
            mean_loss, value1, train_loss_stats = train(args, model, criterion, train_loader,
                                      optimizer, logger, epoch)
            mr, ms, mp, mf, mjc, md, macc = value1
            logger.info(
                "Epoch:{} Train_Loss:{:.3f} Acc:{:.3f} Dice:{:.3f} Jc:{:.3f}".format(epoch, mean_loss, macc, md, mjc))
        logger.info(
            "Epoch:{} Train_Loss_Detail avg:{:.6f} min:{:.6f} max:{:.6f} std:{:.6f} first:{:.6f} last:{:.6f}".format(
                epoch,
                train_loss_stats['avg'],
                train_loss_stats['min'],
                train_loss_stats['max'],
                train_loss_stats['std'],
                train_loss_stats['first'],
                train_loss_stats['last'],
            )
        )
        # write
        writer.add_scalar('Train/Loss', mean_loss, epoch)
        writer.add_scalar('Train/Loss_Min', train_loss_stats['min'], epoch)
        writer.add_scalar('Train/Loss_Max', train_loss_stats['max'], epoch)
        writer.add_scalar('Train/Loss_Std', train_loss_stats['std'], epoch)
        writer.add_scalar('Train/mAcc', macc, epoch)
        writer.add_scalar('Train/Recall', mr, epoch)
        writer.add_scalar('Train/Specifi', ms, epoch)
        writer.add_scalar('Train/Precision', mp, epoch)
        writer.add_scalar('Train/F1', mf, epoch)
        writer.add_scalar('Train/Jc', mjc, epoch)
        writer.add_scalar('Train/Dice', md, epoch)
        
        # Log to wandb
        wandb.log({
            'epoch': epoch,
            'train/loss': mean_loss,
            'train/accuracy': macc,
            'train/dice': md,
            'train/jaccard': mjc,
            'train/recall': mr,
            'train/specificity': ms,
            'train/precision': mp,
            'train/f1': mf,
            'train/loss_min': train_loss_stats['min'],
            'train/loss_max': train_loss_stats['max'],
            'train/loss_std': train_loss_stats['std'],
            'train/loss_first': train_loss_stats['first'],
            'train/loss_last': train_loss_stats['last'],
            'learning_rate': scheduler.get_last_lr()[0]
        })
        if args.deepsupervision:
            wandb.log({
                'train/dm_accuracy': mmacc,
                'train/dm_dice': mmd,
                'train/dm_jaccard': mmjc
            })

        # val
        if args.deepsupervision:
            vmean_loss, valuev1, valuev2, val_loss_stats = infer(args, model, criterion, val_loader, logger, epoch)
            vmr, vms, vmp, vmf, vmjc, vmd, vmacc = valuev1
            mvmr, mvms, mvmp, mvmf, mvmjc, mvmd, mvmacc = valuev2
            logger.info(
                "Epoch:{} Val_Loss:{:.3f} Acc:{:.3f} Dice:{:.3f} Jc:{:.3f}".format(epoch, vmean_loss, vmacc, vmd, vmjc))
            logger.info("                        dmAcc:{:.3f} dmDice:{:.3f} dmJc:{:.3f}".format(mvmacc, mvmd, mvmjc))
            writer.add_scalar('Val/mAcc', mvmacc, epoch)
            writer.add_scalar('Val/Recall', mvmr, epoch)
            writer.add_scalar('Val/Specifi', mvms, epoch)
            writer.add_scalar('Val/Precision', mvmp, epoch)
            writer.add_scalar('Val/F1', mvmf, epoch)
            writer.add_scalar('Val/Jc', mvmjc, epoch)
            writer.add_scalar('Val/Dice', mvmd, epoch)
        else:
            vmean_loss, valuev1, val_loss_stats = infer(args, model, criterion, val_loader, logger, epoch)
            vmr, vms, vmp, vmf, vmjc, vmd, vmacc = valuev1
            logger.info(
                "Epoch:{} Val_Loss:{:.3f} Acc:{:.3f} Dice:{:.3f} Jc:{:.3f}".format(epoch, vmean_loss, vmacc, vmd, vmjc))
        logger.info(
            "Epoch:{} Val_Loss_Detail avg:{:.6f} min:{:.6f} max:{:.6f} std:{:.6f} first:{:.6f} last:{:.6f}".format(
                epoch,
                val_loss_stats['avg'],
                val_loss_stats['min'],
                val_loss_stats['max'],
                val_loss_stats['std'],
                val_loss_stats['first'],
                val_loss_stats['last'],
            )
        )

        is_best = True if (vmjc >= max_value) else False
        if is_best:
            max_value = vmjc
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            
        writer.add_scalar('Val/Loss', vmean_loss, epoch)
        writer.add_scalar('Val/Loss_Min', val_loss_stats['min'], epoch)
        writer.add_scalar('Val/Loss_Max', val_loss_stats['max'], epoch)
        writer.add_scalar('Val/Loss_Std', val_loss_stats['std'], epoch)
        writer.add_scalar('Val/mAcc', vmacc, epoch)
        writer.add_scalar('Val/Recall', vmr, epoch)
        writer.add_scalar('Val/Specifi', vms, epoch)
        writer.add_scalar('Val/Precision', vmp, epoch)
        writer.add_scalar('Val/F1', vmf, epoch)
        writer.add_scalar('Val/Jc', vmjc, epoch)
        writer.add_scalar('Val/Dice', vmd, epoch)
        
        # Log validation to wandb
        wandb.log({
            'val/loss': vmean_loss,
            'val/accuracy': vmacc,
            'val/dice': vmd,
            'val/jaccard': vmjc,
            'val/recall': vmr,
            'val/specificity': vms,
            'val/precision': vmp,
            'val/f1': vmf,
            'val/loss_min': val_loss_stats['min'],
            'val/loss_max': val_loss_stats['max'],
            'val/loss_std': val_loss_stats['std'],
            'val/loss_first': val_loss_stats['first'],
            'val/loss_last': val_loss_stats['last'],
            'val/max_jaccard': max_value,
            'val/is_best': 1 if is_best else 0,
            'val/patience_counter': patience_counter
        })
        if args.deepsupervision:
            wandb.log({
                'val/dm_accuracy': mvmacc,
                'val/dm_dice': mvmd,
                'val/dm_jaccard': mvmjc
            })

        state = {
            'epoch': epoch,
            'optimizer': optimizer.state_dict(),
            'state_dict': model.state_dict(),
            'scheduler': scheduler.state_dict(),
            # Save transformer configuration for inference
            'transformer_config': {
                'genotype_name': args.genotype_name,
                'transformer_type': transformer_type,
                'window_size': window_size,
                'num_encoder_layers': num_encoder_layers,
                'transformer_connections': transformer_connections,
            }
        }
        logger.info("epoch:{} best:{} max_value:{} patience:{}/{}".format(
            epoch, is_best, max_value, patience_counter, args.early_stopping_patience))

        if args.use_cuda:
            max_allocated_gb = torch.cuda.max_memory_allocated(device=args.device) / (1024 ** 3)
            max_reserved_gb = torch.cuda.max_memory_reserved(device=args.device) / (1024 ** 3)
            logger.info(
                "Epoch:{} GPU_Memory max_allocated:{:.3f}GB max_reserved:{:.3f}GB".format(
                    epoch, max_allocated_gb, max_reserved_gb
                )
            )
            writer.add_scalar('GPU/MaxMemoryAllocatedGB', max_allocated_gb, epoch)
            writer.add_scalar('GPU/MaxMemoryReservedGB', max_reserved_gb, epoch)
            if wandb.run:
                wandb.log({
                    'epoch': epoch,
                    'gpu/max_memory_allocated_gb': max_allocated_gb,
                    'gpu/max_memory_reserved_gb': max_reserved_gb,
                })

        save_val_prediction_visualization(args, model, val_loader, epoch, logger)
        
        # Save checkpoint
        if is_best:
            torch.save(state, os.path.join(args.save_path, "model_best.pth.tar"))
            logger.info("Saved best model at epoch {}".format(epoch))
        
        # Step scheduler after epoch completes
        scheduler.step()
        
        # Early stopping check
        if args.early_stopping_patience > 0 and patience_counter >= args.early_stopping_patience:
            logger.info("Early stopping triggered! No improvement for {} epochs".format(args.early_stopping_patience))
            logger.info("Best epoch: {} with Jaccard: {:.4f}".format(best_epoch, max_value))
            break
    
    logger.info("Training completed!")
    logger.info(f"Best Jaccard: {max_value:.4f}")
    
    # Load best model for test evaluation
    best_model_path = os.path.join(args.save_path, "model_best.pth.tar")
    if os.path.exists(best_model_path):
        logger.info("Loading best model for testing...")
        checkpoint = torch.load(best_model_path, map_location=args.device)
        model.load_state_dict(checkpoint['state_dict'])
        
        logger.info("Starting evaluation on test set...")
        if args.deepsupervision:
            tmean_loss, value_test1, value_test2, test_loss_stats = infer(args, model, criterion, test_loader, logger, "test")
            tmr, tms, tmp, tmf, tmjc, tmd, tmacc = value_test1
            mtmr, mtms, mtmp, mtmf, mtmjc, mtmd, mtmacc = value_test2
            logger.info(
                "Test_Loss:{:.3f} Acc:{:.3f} Dice:{:.3f} Jc:{:.3f}".format(tmean_loss, tmacc, tmd, tmjc))
            logger.info("                        dmAcc:{:.3f} dmDice:{:.3f} dmJc:{:.3f}".format(mtmacc, mtmd, mtmjc))
        else:
            tmean_loss, value_test1, test_loss_stats = infer(args, model, criterion, test_loader, logger, "test")
            tmr, tms, tmp, tmf, tmjc, tmd, tmacc = value_test1
            logger.info(
                "Test_Loss:{:.3f} Acc:{:.3f} Dice:{:.3f} Jc:{:.3f}".format(tmean_loss, tmacc, tmd, tmjc))
        
        logger.info(
            "Test_Loss_Detail avg:{:.6f} min:{:.6f} max:{:.6f} std:{:.6f} first:{:.6f} last:{:.6f}".format(
                test_loss_stats['avg'],
                test_loss_stats['min'],
                test_loss_stats['max'],
                test_loss_stats['std'],
                test_loss_stats['first'],
                test_loss_stats['last'],
            )
        )
        
        if wandb.run:
            wandb_test_logs = {
                'test/loss': tmean_loss,
                'test/accuracy': tmacc,
                'test/dice': tmd,
                'test/jaccard': tmjc,
                'test/recall': tmr,
                'test/specificity': tms,
                'test/precision': tmp,
                'test/f1': tmf,
                'test/loss_min': test_loss_stats['min'],
                'test/loss_max': test_loss_stats['max'],
                'test/loss_std': test_loss_stats['std'],
            }
            if args.deepsupervision:
                wandb_test_logs.update({
                    'test/dm_accuracy': mtmacc,
                    'test/dm_dice': mtmd,
                    'test/dm_jaccard': mtmjc
                })
            wandb.log(wandb_test_logs)
            
    # Note: wandb.finish() and writer.close() are handled in main()


def train(args, model, criterion, train_loader, optimizer, logger, epoch):
    Train_recoder = BinaryIndicatorsMetric()
    Deep_Train_recoder = BinaryIndicatorsMetric()
    loss_recoder = AverageMeter()
    step_losses = []
    model.train()
    for step, (input, target, _) in tqdm(enumerate(train_loader)):
        input = input.to(args.device)
        target = target.to(args.device)
        # input is B C H W   target is B,1,H,W  preds: B,1,H,W
        optimizer.zero_grad()
        # [output1,...]
        preds_list = model(input)
        preds_list = [pred.view(pred.size(0), -1) for pred in preds_list]
        target = target.view(target.size(0), -1)
        if args.deepsupervision:
            w_loss = sum(criterion(pred, target) for pred in preds_list)
            w_loss = w_loss / max(len(preds_list), 1)
        else:
            w_loss = criterion(preds_list[-1], target)
        w_loss.backward()
        optimizer.step()
        step_loss_value = w_loss.item()
        step_losses.append(step_loss_value)
        loss_recoder.update(step_loss_value, 1)
        if args.loss_log_interval > 0 and step % args.loss_log_interval == 0:
            logger.info(
                "Epoch:{} Train_Step:{} Loss:{:.6f}".format(epoch, step, step_loss_value)
            )
        # NOTE: Train metrics are computed in model.train() mode (Dropout ON,
        # BN uses batch stats). This makes train Dice/Jc slightly optimistic
        # compared to val (model.eval()). The gap between train and val is
        # therefore partly structural — not purely overfitting.
        # We use .detach() to ensure metric computation does not affect gradients.
        if args.deepsupervision:
            avg_pred = sum(pred.detach() for pred in preds_list) / len(preds_list)
            Deep_Train_recoder.update(labels=target, preds=avg_pred, n=1)
        Train_recoder.update(labels=target, preds=preds_list[-1].detach(), n=1)
    loss_stats = summarize_loss_stats(step_losses)
    if args.deepsupervision:
        return loss_recoder.avg, Train_recoder.get_avg, Deep_Train_recoder.get_avg, loss_stats
    else:
        return loss_recoder.avg, Train_recoder.get_avg, loss_stats


def infer(args, model, criterion, val_loader, logger, epoch):
    OtherVal = BinaryIndicatorsMetric()
    DeepOtherVal = BinaryIndicatorsMetric()
    val_loss = AverageMeter()
    step_losses = []
    model.eval()
    with torch.no_grad():
        for step, (input, target, _) in tqdm(enumerate(val_loader)):
            input = input.to(args.device)
            target = target.to(args.device)
            preds_list = model(input)
            preds_list = [pred.view(pred.size(0), -1) for pred in preds_list]
            target = target.view(target.size(0), -1)
            if args.deepsupervision:
                v_loss = sum(criterion(pred, target) for pred in preds_list)
                v_loss = v_loss / max(len(preds_list), 1)
            else:
                v_loss = criterion(preds_list[-1], target)
            step_loss_value = v_loss.item()
            step_losses.append(step_loss_value)
            val_loss.update(step_loss_value, 1)
            if args.loss_log_interval > 0 and step % args.loss_log_interval == 0:
                logger.info(
                    "Epoch:{} Val_Step:{} Loss:{:.6f}".format(epoch, step, step_loss_value)
                )
            # get the deepsupervision
            if args.deepsupervision:
                avg_pred = 0
                for pred in preds_list:
                    avg_pred += pred
                avg_pred /= len(preds_list)
                DeepOtherVal.update(labels=target, preds=avg_pred, n=1)
            OtherVal.update(labels=target, preds=preds_list[-1], n=1)
        loss_stats = summarize_loss_stats(step_losses)
        if args.deepsupervision:
            return val_loss.avg, OtherVal.get_avg, DeepOtherVal.get_avg, loss_stats
        else:
            return val_loss.avg, OtherVal.get_avg, loss_stats

if __name__ == '__main__':
    datasets_name = datasets_dict.keys()
    parser = argparse.ArgumentParser(description='Unet Nas baseline')
    # Add default argument
    parser.add_argument('--model', type=str,
                        choices=['layer7_double_deep', 'layer9_double_deep', 'stage1_double_deep',
                                 'stage1_nodouble_deep', 'transformer_net0106',
                                 ], default='layer9_double_deep',
                        help='Model to train and evaluation')
    parser.add_argument('--dataset', type=str, default='cvc', choices=sorted(datasets_name),
                        help='Model to train and evaluation')
    parser.add_argument('--dataset_root', type=str, default=None,
                        help='Override dataset root path. If set, takes priority over paths.py defaults.')
    parser.add_argument('--note', type=str, default='_', help='train note')
    parser.add_argument('--base_size', type=int, default=256, help="resize base size")
    parser.add_argument('--crop_size', type=int, default=256, help="crop  size")
    parser.add_argument('--in_channels', type=int, default=3, help="input image channel ")
    parser.add_argument('--init_channels', type=int, default=16, help="cell init change channel ")
    parser.add_argument('--nclass', type=int, default=1, help="output feature channel")
    parser.add_argument('--epoch', type=int, default=3, help="epochs")
    parser.add_argument('--train_batch', type=int, default=2, help="train_batch")
    parser.add_argument('--val_batch', type=int, default=2, help="val_batch ")
    parser.add_argument('--num_workers', type=int, default=2, help="dataloader numworkers")
    parser.add_argument('--layers', type=int, default=7, help='the layer of the nas search unet')
    parser.add_argument('--middle_nodes', type=int, default=4, help="middle_nodes ")
    parser.add_argument('--dropout_prob', type=float, default=0.2, help="dropout_prob")
    parser.add_argument('--gpus', type=int, default=1, help=" use cuda or not ")
    parser.add_argument('--manualSeed', type=int, default=100, help=" manualSeed ")
    parser.add_argument('--use_sharing', action='store_false', help='normal weight sharing')
    parser.add_argument('--double_down_channel', type=bool, default=True, help=" double_down_channel")
    parser.add_argument('--deepsupervision', type=bool, default=False, help=" like unet++")
    # model special
    parser.add_argument('--aux', action='store_true', help=" deepsupervision of aux layer for  une")
    parser.add_argument('--genotype_name', type=str, default="transformer_312_final", help="cell genotype")
    parser.add_argument('--transformer_config_path', type=str, default=None,
                        help="Path to transformer config JSON exported during search (for n_head/d_ff).")
    parser.add_argument('--loss', type=str,
                        choices=['bce', 'bcelog', 'dice', 'softdice', 'bcedice',
                                 'weighted_bcedice', 'diceonly', 'focaldice'],
                        default="bcedice", help="loss name ")
    parser.add_argument('--weighted_bce_weight', type=float, default=0.5,
                        help="BCE weight when using weighted_bcedice.")
    parser.add_argument('--weighted_dice_weight', type=float, default=1.0,
                        help="Dice weight when using weighted_bcedice.")
    parser.add_argument('--disable_auto_pos_weight', action='store_true',
                        help="Disable automatic positive class weighting for weighted_bcedice.")
    parser.add_argument('--fixed_pos_weight', type=float, default=None,
                        help="Fixed positive class weight for weighted_bcedice when auto weighting is disabled.")
    parser.add_argument('--lr', type=float, default=5e-3, help=" learning rate we use  ")
    parser.add_argument('--weight_decay', type=float, default=1e-5, help=" learning rate we use  ")
    parser.add_argument('--momentum', type=float, default=0.9, help=" learning rate we use  ")
    # resume
    parser.add_argument('--resume', type=str,
                        default=None,
                        help=" resume file path")
    parser.add_argument('--early_stopping_patience', type=int, default=100,
                        help="Early stopping patience. Set to 0 to disable early stopping")
    parser.add_argument('--train_portion', type=float, default=0.8,
                        help="train portion ratio for dataset split (e.g. 0.7 for 70%% train)")
    parser.add_argument('--val_portion', type=float, default=0.1,
                        help="val portion ratio for dataset split (e.g. 0.2 for 20%% val, rest is test)")
    parser.add_argument('--data_limit', type=int, default=None,
                        help="Limit the number of data samples for training and validation. None means no limit.")
    parser.add_argument('--loss_log_interval', type=int, default=50,
                        help="Log step-level train/val loss every N iterations. Set 0 to disable.")
    parser.add_argument('--enable_pred_visualize', action='store_true',
                        help="Enable saving prediction vs ground truth images during retraining.")
    parser.add_argument('--visualize_every', type=int, default=5,
                        help="Save prediction visualization every N epochs (when enabled).")
    parser.add_argument('--visualize_num_samples', type=int, default=4,
                        help="Number of samples per visualization image.")
    parser.add_argument('--visualize_threshold', type=float, default=0.5,
                        help="Threshold for converting prediction map to binary mask in visualization.")
    parser.add_argument('--visualize_dir', type=str, default='visualizations',
                        help="Sub-directory under save_path for visualization images.")
    parser.add_argument('--log_visualize_to_wandb', action='store_true',
                        help="Log saved prediction visualization images to Weights & Biases.")
    args = parser.parse_args()
    main(args)