"""
Two-stage NAS for CWin-UNet.

Stage 1 (--phase train_supernet): train supernet weights with Single-Path
    Uniform Sampling (SPOS): every step a random discrete architecture is
    sampled and only that path is trained.
Stage 2 (--phase search_nsga): NSGA-II over (1 - Dice, FLOPs, Params) using the
    trained supernet + BatchNorm calibration to rank candidate architectures.
"""
import os
import json
import time
import argparse
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from tensorboardX import SummaryWriter
import torch.utils.data as data
import torch.nn.functional as F
import wandb
import warnings

# Add current directory and project root to sys.path
_current_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_current_dir)
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

# Suppress pydantic warnings from wandb
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic._internal._generate_schema")

try:
    from cwin.genotypes import CellLinkDownPos, CellLinkUpPos, CellPos
    from cwin.nas_model import get_models, TRANSFORMER_CONFIG_CHOICES
    from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7
except ImportError:
    from genotypes import CellLinkDownPos, CellLinkUpPos, CellPos
    from nas_model import get_models, TRANSFORMER_CONFIG_CHOICES
    from nas_hybrid_cnn_trans import BuildSinglePthPrune_l7
from datasets import datasets_dict
from utils import calc_parameters_count, get_logger
from utils import BinaryIndicatorsMetric, AverageMeter
from utils import BCEDiceLoss, SoftDiceLoss
from utils.losses import WeightedBCEDiceLoss, DiceLossOnly, FocalDiceLoss, DiceLoss
from utils.count_flops import get_model_complexity_info

from utils.pareto_optimization import get_architecture_lut
from utils.nsga2 import (
    NSGA2Optimizer,
    SearchSpace,
    export_pareto_front_reports,
    select_pareto_representative_models,
    apply_individual_to_model,
)

# Fixed architecture settings (no longer CLI options)
TRANSFORMER_TYPE = 'swin'
WINDOW_SIZE = 7
NUM_ENCODER_LAYERS = 4
CNN_ONLY = False
DISABLE_CONN0_TRANS = False  # conn 0 (128x128 skip) stays pure CNN to save VRAM/latency


# MAIN TRAINING FUNCTION

def main(args):
    ############    init config ################
    args.model = "cwin{}layers".format(args.layers)

    # Fixed transformer settings consumed by model builder / LUT / NSGA-II
    args.transformer_type = TRANSFORMER_TYPE
    args.window_size = WINDOW_SIZE
    args.num_encoder_layers = NUM_ENCODER_LAYERS
    args.cnn_only = CNN_ONLY
    args.disable_conn0_trans = DISABLE_CONN0_TRANS
    args.init_channels = args.init_channel

    # Handle in_channels alias expected by some datasets (e.g., CHAOS uses grayscale data)
    if args.in_channels is None:
        args.in_channels = args.input_c
    args.input_c = args.in_channels

    #################### init logger ###################################
    log_dir = 'search_exp/{}/{}/{}_{}'.format(args.model, args.dataset, args.note, time.strftime("%Y%m%d-%H%M%S"))

    logger = get_logger(log_dir)
    print('RUNDIR: {}'.format(log_dir))
    logger.info('{}-Search-NSGA2'.format(args.model))
    args.save_path = log_dir
    args.save_tbx_log = args.save_path + '/tbx_log'
    writer = SummaryWriter(args.save_tbx_log)

    # Initialize Weights & Biases
    wandb.init(
        project="cwin-search",
        name=f"{args.model}_{args.dataset}_{args.note}_{time.strftime('%Y%m%d-%H%M%S')}",
        config=vars(args),
        dir=log_dir,
        tags=["nsga2", "transformer_nas", "3_objectives"]
    )

    # Store run info for potential deletion on error
    run_path = wandb.run.path if wandb.run else None

    try:
        _run_search(args, logger, writer, run_path)
        wandb.finish()
        writer.close()
    except KeyboardInterrupt:
        logger.info("\nSearch interrupted by user (Ctrl+C). Keeping wandb run.")
        wandb.finish(exit_code=1)
        writer.close()
        raise
    except Exception as e:
        logger.error(f"Search failed with error: {e}")
        logger.info("Deleting wandb run due to error...")
        wandb.finish(exit_code=1)
        try:
            api = wandb.Api()
            if run_path:
                api.run(run_path).delete()
                logger.info(f"Deleted wandb run: {run_path}")
        except Exception as del_e:
            logger.warning(f"Could not delete wandb run: {del_e}")
        writer.close()
        raise


def _build_criterion(args, logger):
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
    return criterion.to(args.device)


def _run_search(args, logger, writer, run_path):
    """Main search logic, separated for error handling."""
    ##################### init device #################################
    if args.manualSeed is None:
        args.manualSeed = random.randint(1, 10000)
    random.seed(args.manualSeed)
    np.random.seed(args.manualSeed)
    torch.manual_seed(args.manualSeed)
    args.use_cuda = args.gpus > 0 and torch.cuda.is_available()
    args.multi_gpu = args.gpus > 1 and torch.cuda.is_available()
    args.device = torch.device('cuda:0' if args.use_cuda else 'cpu')
    if args.use_cuda:
        torch.cuda.manual_seed(args.manualSeed)
        cudnn.enabled = True
        cudnn.benchmark = True

    logger.info("Using device: %s", args.device)
    logger.info({k: v for k, v in args._get_kwargs()})

    ####################### init dataset ###########################################
    train_dataset = datasets_dict[args.dataset](args, args.dataset_root, split='train', data_limit=args.data_limit)
    val_dataset = datasets_dict[args.dataset](args, args.dataset_root, split='valid', data_limit=args.data_limit)
    logger.info("Samples: train=%d (supernet weights) val=%d (NSGA-II ranking)", len(train_dataset), len(val_dataset))

    criterion = _build_criterion(args, logger)

    train_queue = data.DataLoader(train_dataset,
                                  batch_size=args.train_batch,
                                  shuffle=True,
                                  pin_memory=True,
                                  num_workers=args.num_workers)
    # Not shuffled: every NSGA-II candidate must be scored on the same samples,
    # otherwise --nsga_val_batches would compare candidates on different subsets.
    val_queue = data.DataLoader(val_dataset,
                                batch_size=args.val_batch,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=args.num_workers)

    ######################## init model ############################################
    nums_mixop = sum([2 + i for i in range(args.meta_node_num)])
    switches_normal = [[True] * len(CellPos) for _ in range(nums_mixop)]
    switches_down = [[True] * len(CellLinkDownPos) for _ in range(nums_mixop)]
    switches_up = [[True] * len(CellLinkUpPos) for _ in range(nums_mixop)]

    logger.info("Building supernet: layers=%d, transformer=%s (window=%d, encoder_layers=%d), conn0_trans_disabled=%s",
                args.layers, args.transformer_type, args.window_size, args.num_encoder_layers,
                args.disable_conn0_trans)

    model = get_models(args, switches_normal, switches_down, switches_up)

    # Weight parameters only (architecture alphas are set discretely by SPOS / NSGA-II)
    wo_wd_param_names = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            for key, _ in mod.named_parameters():
                wo_wd_param_names.add(name + '.' + key)

    network_params, wo_wd_params = [], []
    for key, value in model.named_parameters():
        if "alphas" in key or not value.requires_grad:
            continue
        (wo_wd_params if key in wo_wd_param_names else network_params).append(value)

    weight_parameters = [
        {'params': network_params, 'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': wo_wd_params, 'lr': args.lr, 'weight_decay': 0.},
    ]

    for p in model.arch_parameters():
        p.requires_grad_(False)

    if args.multi_gpu:
        logger.info('use: %d gpus', args.gpus)
        model = nn.DataParallel(model)
    model = model.to(args.device)
    logger.info('supernet param size = %fMB', calc_parameters_count(model))

    optimizer_weight = torch.optim.SGD(weight_parameters, momentum=args.momentum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_weight, args.epochs, eta_min=args.lr_min)

    # Complexity LUT (used by NSGA-II for FLOPs/Params objectives)
    lut = get_architecture_lut(args)
    logger.info("\n%s", lut.summary())

    #################################### resume ########################################
    start_epoch = 0
    if args.resume is not None and args.resume != 'None':
        if not os.path.isfile(args.resume):
            raise FileNotFoundError("No checkpoint found at '{}'".format(args.resume))
        logger.info("Loading checkpoint '{}'".format(args.resume))
        checkpoint = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(checkpoint['state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        # supernet_final.pth stores no optimizer/scheduler, supernet_last.pth does
        if 'optimizer_weight' in checkpoint:
            optimizer_weight.load_state_dict(checkpoint['optimizer_weight'])
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])

    phase = args.phase

    # =========================================================================
    # STAGE 1: SUPERNET WEIGHT TRAINING (single-path uniform sampling)
    # =========================================================================
    if phase in ('all', 'train_supernet'):
        logger.info("\n" + "=" * 80)
        logger.info("STAGE 1: SUPERNET WEIGHT TRAINING (SPOS) for %d epochs (start_epoch=%d)", args.epochs, start_epoch)
        logger.info("=" * 80)

        search_space = SearchSpace(
            meta_node_num=args.meta_node_num,
            layers=args.layers,
            transformer_type=args.transformer_type,
            cnn_only=args.cnn_only,
            disable_conn0_trans=args.disable_conn0_trans,
        )

        for epoch in range(start_epoch, args.epochs):
            logger.info('################ Epoch: %d lr %e ######################', epoch, scheduler.get_last_lr()[0])

            weight_loss_avg, mjc, md, macc = train(args, train_queue, model, criterion,
                                                   optimizer_weight, search_space)
            logger.info("Epoch:{} WeightLoss:{:.3f} Acc:{:.3f} Dice:{:.3f} Jc:{:.3f}".format(
                epoch, weight_loss_avg, macc, md, mjc))
            scheduler.step()

            writer.add_scalar('Train/W_loss', weight_loss_avg, epoch)
            writer.add_scalar('Train/Dice', md, epoch)
            if wandb.run:
                wandb.log({'epoch': epoch, 'train/weight_loss': weight_loss_avg,
                           'train/dice': md, 'train/jaccard': mjc, 'train/accuracy': macc,
                           'lr': scheduler.get_last_lr()[0]})

            # Periodic checkpoint. (No per-epoch validation: the supernet is only meaningful
            # after BN calibration for a *given* subnet, which NSGA-II does in Stage 2.)
            if (epoch + 1) % args.infer_epoch == 0:
                torch.save({
                    'epoch': epoch + 1,
                    'optimizer_weight': optimizer_weight.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'state_dict': model.state_dict(),
                }, os.path.join(args.save_path, 'supernet_last.pth'))

        supernet_final_path = os.path.join(args.save_path, 'supernet_final.pth')
        torch.save({'epoch': args.epochs, 'state_dict': model.state_dict()}, supernet_final_path)
        logger.info(f"Supernet training completed. Checkpoint saved to: {supernet_final_path}")

        if phase == 'train_supernet':
            logger.info("Finished requested phase 'train_supernet'. Exiting.")
            return

    # =========================================================================
    # STAGE 2: NSGA-II MULTI-OBJECTIVE ARCHITECTURE SEARCH (with BN Calibration)
    # =========================================================================
    if phase in ('all', 'search_nsga'):
        if phase == 'search_nsga' and start_epoch == 0:
            logger.warning("phase=search_nsga without --resume: searching on a randomly initialised supernet!")

        logger.info("\n" + "=" * 80)
        logger.info("STAGE 2: NSGA-II MULTI-OBJECTIVE ARCHITECTURE SEARCH")
        logger.info("=" * 80)

        optimizer_nsga = NSGA2Optimizer(
            model=model,
            train_queue=train_queue,
            val_queue=val_queue,
            lut=lut,
            criterion=criterion,
            args=args,
            logger=logger,
            writer=writer,
        )

        pareto_front = optimizer_nsga.search()
        export_pareto_front_reports(pareto_front, model, args.save_path, args, logger)

        # Representative models (Knee point, Best Dice, Best Efficiency)
        reps = select_pareto_representative_models(pareto_front)
        knee_point = reps.get('knee_point')
        if knee_point is not None:
            logger.info("\n[NSGA-II] Best Compromise (Knee Point) Model:")
            logger.info(f"  Val Dice : {knee_point.val_dice*100:.2f}%")
            logger.info(f"  FLOPs    : {knee_point.flops_g:.3f} GMac")
            logger.info(f"  Params   : {knee_point.params_m:.3f} M")

            # Apply Knee Point to model to export discovered_genotype.txt for retrain.py
            apply_individual_to_model(knee_point, model)
            model_inner_final = model.module if hasattr(model, 'module') else model
            _export_genotype(model_inner_final, logger, args.save_path, args)

        if wandb.run and pareto_front:
            try:
                pareto_table = wandb.Table(columns=["ID", "Tag", "Val_Dice", "Val_Jaccard", "FLOPs_G", "Params_M", "Peak_VRAM_MB", "Active_Trans"])
                for idx, ind in enumerate(pareto_front):
                    tag = ""
                    if ind == reps.get('knee_point'):
                        tag = "Knee Point"
                    elif ind == reps.get('best_dice'):
                        tag = "Best Dice"
                    elif ind == reps.get('best_efficiency'):
                        tag = "Best Efficiency"
                    pareto_table.add_data(
                        idx, tag, float(ind.val_dice), float(ind.val_jaccard),
                        float(ind.flops_g), float(ind.params_m), float(getattr(ind, 'vram_mb', 0.0)),
                        sum(ind.trans_conns)
                    )
                wandb.log({"pareto/front_table": pareto_table})
            except Exception as w_err:
                logger.warning(f"Could not log Pareto front to wandb: {w_err}")

    # Note: wandb.finish() and writer.close() are handled in main()


def train(args, train_queue, model, criterion, optimizer_weight, search_space):
    """
    One epoch of supernet weight training with single-path uniform sampling:
    each step a random discrete architecture is sampled and only its path is trained.
    """
    Train_recoder = BinaryIndicatorsMetric()
    w_loss_recoder = AverageMeter()

    model.train()

    for input, target, _ in train_queue:
        input = input.to(args.device)
        target = target.to(args.device)

        # Sample + activate a random single-path subnet (one-hot alphas, argmax routing)
        apply_individual_to_model(search_space.sample_individual(), model)

        optimizer_weight.zero_grad()
        preds = model(input, target, criterion)
        assert isinstance(preds, list)
        preds = [pred.view(pred.size(0), -1) for pred in preds]
        target_flat = target.view(target.size(0), -1)

        if args.deepsupervision:
            w_loss = sum(criterion(pred, target_flat) for pred in preds)
        else:
            w_loss = criterion(preds[-1], target_flat)

        w_loss.backward()

        if args.grad_clip:
            nn.utils.clip_grad_norm_((model.module if hasattr(model, 'module') else model).weight_parameters(), args.grad_clip)

        optimizer_weight.step()
        w_loss_recoder.update(w_loss.item(), 1)
        Train_recoder.update(labels=target_flat, preds=preds[-1], n=1)

    mr, ms, mp, mf, mjc, md, macc = Train_recoder.get_avg
    return w_loss_recoder.avg, mjc, md, macc


def _compute_and_log_complexity(genotype, transformer_configs, args, logger):
    """Build the final single-path model from the discovered genotype and measure
    its FLOPs + Params.  This matches exactly what retrain.py profiles.

    Includes robust CPU fallback to handle potential CUDA launch errors.
    Returns (flops_g, params_m, flops_str, params_str) or (None, None, 'N/A', 'N/A').
    """
    try:
        # Resolve architecture dimensions the same way retrain.py does
        if 'layer7' in getattr(args, 'model', ''):
            layers = 7
        elif 'layer9' in getattr(args, 'model', ''):
            layers = 9
        else:
            layers = getattr(args, 'layers', 7)

        transformer_type   = getattr(args, 'transformer_type',   'deformable')
        window_size        = getattr(args, 'window_size',        7)
        num_encoder_layers = getattr(args, 'num_encoder_layers', 6)
        in_c  = getattr(args, 'input_c', getattr(args, 'in_channels', 3))
        crop  = getattr(args, 'crop_size', 256)

        # Build the pruned single-path model exactly like retrain.py
        single_model = BuildSinglePthPrune_l7(
            genotype=genotype,
            input_c=in_c,
            c=getattr(args, 'init_channel', getattr(args, 'init_channels', 16)),
            num_classes=getattr(args, 'num_classes', getattr(args, 'nclass', 1)),
            meta_node_num=getattr(args, 'meta_node_num', 4),
            layers=layers,
            dp=getattr(args, 'dropout_prob', 0.0),
            use_sharing=getattr(args, 'use_sharing', True),
            double_down_channel=getattr(args, 'double_down_channel', True),
            aux=getattr(args, 'aux', False),
            transformer_type=transformer_type,
            window_size=window_size,
            num_encoder_layers=num_encoder_layers,
            transformer_configs=transformer_configs,
        )

        # Profile FLOPs with CPU fallback
        flops_count = None
        params_count = None
        if torch.cuda.is_available():
            try:
                single_model = single_model.to('cuda')
                single_model.eval()
                with torch.no_grad():
                    flops_count, params_count = get_model_complexity_info(
                        single_model,
                        (in_c, crop, crop),
                        print_per_layer_stat=False,
                        as_strings=False,
                    )
            except Exception as cuda_err:
                logger.warning(f"CUDA complexity profiling encountered {cuda_err}; falling back to CPU profiling...")
                single_model = single_model.to('cpu')
                flops_count = None

        if flops_count is None:
            single_model = single_model.to('cpu')
            single_model.eval()
            with torch.no_grad():
                flops_count, params_count = get_model_complexity_info(
                    single_model,
                    (in_c, crop, crop),
                    print_per_layer_stat=False,
                    as_strings=False,
                )

        del single_model  # free memory immediately
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        flops_g    = flops_count  / 1e9
        params_m   = params_count / 1e6
        flops_str  = f"{flops_g:.4f} G"
        params_str = f"{params_m:.4f} M"

        logger.info("="*60)
        logger.info("MODEL COMPLEXITY (discovered single-path architecture)")
        logger.info("="*60)
        logger.info(f"  FLOPs  : {flops_str}  ({flops_count:,} MACs)")
        logger.info(f"  Params : {params_str}  ({params_count:,} parameters)")
        logger.info(f"  Input  : {in_c} x {crop} x {crop}")
        logger.info("  NOTE   : measured on the pruned model, not the supernet")
        logger.info("="*60)
        return flops_g, params_m, flops_str, params_str

    except Exception as exc:
        logger.warning(f"Could not compute FLOPs/Params for final architecture: {exc}")
        return None, None, "N/A", "N/A"


def _export_genotype(model, logger, save_path, args):
    """Export discovered architecture as genotype code to copy to genotypes.py"""
    logger.info("\n" + "="*80)
    logger.info("GENOTYPE EXPORT (Copy to genotypes.py)")
    logger.info("="*80)

    # Get the final genotype from the model
    genotype = model.genotype()

    # Get transformer configurations for export
    transformer_configs = {}
    transformer_config_stats = {}
    if hasattr(model, 'alphas_transformer_configs'):
        config_weights = F.softmax(model.alphas_transformer_configs, dim=-1).data.cpu().numpy()
        for conn_idx, probs in enumerate(config_weights):
            top_idx = np.argmax(probs)
            config = TRANSFORMER_CONFIG_CHOICES[top_idx]
            transformer_configs[conn_idx] = {
                'd_model': int(config['d_model']),
                'n_head': int(config['n_head']),
                'd_ff': int(config['d_ff']),
                'expansion': int(config['expansion']),
            }
            transformer_config_stats[conn_idx] = {
                'config_idx': int(top_idx),
                'prob': float(probs[top_idx]),
            }

    genotype_name = f"discovered_{time.strftime('%Y%m%d_%H%M%S')}"
    
    # Get transformer type settings from args
    transformer_type = getattr(args, 'transformer_type', 'deformable')
    window_size = getattr(args, 'window_size', 7)
    num_encoder_layers = getattr(args, 'num_encoder_layers', 6)

    def _format_transformer_configs(configs, indent="    "):
        if not configs:
            return [f"{indent}transformer_configs={{}},"]
        lines = [f"{indent}transformer_configs={{"]
        for conn_idx in sorted(configs):
            cfg = configs[conn_idx]
            lines.append(
                f"{indent}    {conn_idx}: {{'d_model': {cfg['d_model']}, 'n_head': {cfg['n_head']}, "
                f"'d_ff': {cfg['d_ff']}, 'expansion': {cfg['expansion']}}},"
            )
        lines.append(f"{indent}}},")
        return lines

    logger.info(f"\n# Add this to genotypes.py:")
    logger.info(f"\n{genotype_name} = Genotype(")
    logger.info(f"    normal_down={genotype.normal_down},")
    logger.info(f"    normal_down_concat={genotype.normal_down_concat},")
    logger.info(f"    normal_up={genotype.normal_up},")
    logger.info(f"    normal_up_concat={genotype.normal_up_concat},")
    logger.info(f"    normal_normal={genotype.normal_normal},")
    logger.info(f"    normal_normal_concat={genotype.normal_normal_concat},")
    logger.info(f"    transformer_connections={genotype.transformer_connections},  # {len(genotype.transformer_connections)} connections enabled")
    for line in _format_transformer_configs(transformer_configs):
        logger.info(line)
    logger.info(f"    transformer_type='{transformer_type}',  # 'deformable' (KSTM), 'swin', or 'both'")
    logger.info(f"    window_size={window_size},  # Swin Transformer window size")
    logger.info(f"    num_encoder_layers={num_encoder_layers}  # Number of transformer encoder layers")
    logger.info(f")")

    # ── Compute FLOPs & Params on the pruned single-path model (not the supernet)
    flops_g, params_m, flops_str, params_str = _compute_and_log_complexity(
        genotype, transformer_configs, args, logger
    )

    # Save to file
    genotype_file = os.path.join(save_path, 'discovered_genotype.txt')
    in_c  = getattr(args, 'input_c', getattr(args, 'in_channels', 3))
    crop  = getattr(args, 'crop_size', 256)
    with open(genotype_file, 'w') as f:
        f.write(f"# Discovered Architecture - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Transformer Type: {transformer_type}\n")
        if transformer_type == 'swin' or transformer_type == 'both':
            f.write(f"# Window Size: {window_size}\n")
        f.write(f"# Encoder Layers: {num_encoder_layers}\n")
        f.write(f"#\n")
        f.write(f"# ── Model Complexity ─────────────────────────────────────────\n")
        f.write(f"#   FLOPs  : {flops_str}\n")
        f.write(f"#   Params : {params_str}\n")
        f.write(f"#   Input  : {in_c} x {crop} x {crop}\n")
        f.write(f"# ─────────────────────────────────────────────────────────────\n")
        f.write(f"\n")
        f.write(f"{genotype_name} = Genotype(\n")
        f.write(f"    normal_down={genotype.normal_down},\n")
        f.write(f"    normal_down_concat={genotype.normal_down_concat},\n")
        f.write(f"    normal_up={genotype.normal_up},\n")
        f.write(f"    normal_up_concat={genotype.normal_up_concat},\n")
        f.write(f"    normal_normal={genotype.normal_normal},\n")
        f.write(f"    normal_normal_concat={genotype.normal_normal_concat},\n")
        f.write(f"    transformer_connections={genotype.transformer_connections},\n")
        for line in _format_transformer_configs(transformer_configs, indent="    "):
            f.write(f"{line}\n")
        f.write(f"    transformer_type='{transformer_type}',\n")
        f.write(f"    window_size={window_size},\n")
        f.write(f"    num_encoder_layers={num_encoder_layers}\n")
        f.write(f")\n")

    # Save transformer configs as JSON for retraining
    if transformer_configs:
        transformer_config_file = os.path.join(save_path, f"{genotype_name}_transformer_configs.json")
        config_payload = {
            "genotype_name": genotype_name,
            "transformer_type": transformer_type,
            "window_size": window_size,
            "num_encoder_layers": num_encoder_layers,
            "connections": [
                {
                    "connection_idx": int(conn_idx),
                    "enabled": bool(conn_idx in genotype.transformer_connections),
                    "config_idx": int(transformer_config_stats.get(conn_idx, {}).get("config_idx", -1)),
                    "d_model": int(transformer_configs[conn_idx]["d_model"]),
                    "n_head": int(transformer_configs[conn_idx]["n_head"]),
                    "d_ff": int(transformer_configs[conn_idx]["d_ff"]),
                    "expansion": int(transformer_configs[conn_idx]["expansion"]),
                    "prob": float(transformer_config_stats.get(conn_idx, {}).get("prob", 0.0)),
                }
                for conn_idx, config in transformer_configs.items()
            ],
        }
        with open(transformer_config_file, 'w') as f:
            json.dump(config_payload, f, indent=2)
        logger.info(f"Transformer configs saved to: {transformer_config_file}")

    logger.info(f"\nGenotype saved to: {genotype_file}")
    logger.info("="*80 + "\n")



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CWin-UNet two-stage NAS (SPOS supernet + NSGA-II)')

    # Data
    parser.add_argument('--note', type=str, default='', help="folder name note")
    parser.add_argument('--dataset', type=str, default='endoscapes',
                        choices=sorted(datasets_dict.keys()), help='Dataset name')
    parser.add_argument('--dataset_root', type=str, default='./data/cvc', help='Dataset root path')
    parser.add_argument('--base_size', type=int, default=256, help="resize base size")
    parser.add_argument('--crop_size', type=int, default=256, help="crop size")
    parser.add_argument('--train_batch', type=int, default=4, help="train batch size")
    parser.add_argument('--val_batch', type=int, default=4, help="val batch size")
    parser.add_argument('--num_workers', type=int, default=4, help="dataloader num workers")
    parser.add_argument('--train_portion', type=float, default=0.8, help="train portion ratio")
    parser.add_argument('--val_portion', type=float, default=0.1, help="val portion ratio (rest is test)")
    parser.add_argument('--data_limit', type=int, default=None, help="limit number of samples per split")

    # Network
    parser.add_argument('--num_classes', type=int, default=1, help="output feature channel")
    parser.add_argument('--input_c', type=int, default=3, help="input img channel")
    parser.add_argument('--in_channels', type=int, default=None,
                        help="Alias for input_c (older dataset loaders)")
    parser.add_argument('--init_channel', type=int, default=16, help="init channel for first level")
    parser.add_argument('--meta_node_num', type=int, default=4, help="meta nodes")
    parser.add_argument('--layers', type=int, default=7, help="number of layers")
    parser.add_argument('--use_sharing', type=bool, default=True, help="share operations")
    parser.add_argument('--double_down_channel', action='store_true', default=True)
    parser.add_argument('--dropout_prob', type=float, default=0, help="dropout prob")
    parser.add_argument('--use_softmax_head', type=bool, default=False)
    parser.add_argument('--init_weight_type', type=str, default="kaiming", help="weight init")

    # Stage 1: supernet training
    parser.add_argument('--epochs', type=int, default=60, help="supernet training epochs")
    parser.add_argument('--infer_epoch', type=int, default=4, help="checkpoint frequency (epochs)")
    parser.add_argument('--gpus', type=int, default=1, help="number of GPUs")
    parser.add_argument('--grad_clip', type=int, default=1, help="gradient clipping")
    parser.add_argument('--manualSeed', type=int, default=None, help="manual seed")
    parser.add_argument('--loss', type=str,
                        choices=['bcedice', 'bce', 'bcelog', 'dice', 'softdice',
                                 'weighted_bcedice', 'diceonly', 'focaldice'],
                        default="weighted_bcedice", help="loss function")
    parser.add_argument('--deepsupervision', action='store_true', default=True)
    parser.add_argument('--lr', type=float, default=0.025, help="learning rate")
    parser.add_argument('--lr_min', type=float, default=1e-5, help="min learning rate")
    parser.add_argument('--weight_decay', type=float, default=3e-4, help="weight decay")
    parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum")
    parser.add_argument('--weighted_bce_weight', type=float, default=0.5,
                        help="BCE weight when using weighted_bcedice.")
    parser.add_argument('--weighted_dice_weight', type=float, default=1.0,
                        help="Dice weight when using weighted_bcedice.")
    parser.add_argument('--disable_auto_pos_weight', action='store_true',
                        help="Disable automatic positive class weighting for weighted_bcedice.")
    parser.add_argument('--fixed_pos_weight', type=float, default=None,
                        help="Fixed positive class weight for weighted_bcedice when auto weighting is disabled.")
    parser.add_argument('--resume', type=str, default='None',
                        help="checkpoint to load (supernet_last.pth to continue training, "
                             "supernet_final.pth for --phase search_nsga)")

    # Stage 2: NSGA-II
    parser.add_argument('--phase', type=str, default='all',
                        choices=['all', 'train_supernet', 'search_nsga'],
                        help="'all' (train supernet then NSGA-II), 'train_supernet' (only weights), "
                             "'search_nsga' (load --resume checkpoint and run NSGA-II)")
    parser.add_argument('--nsga_pop_size', type=int, default=40, help='Population size P')
    parser.add_argument('--nsga_generations', type=int, default=20, help='Number of generations G')
    parser.add_argument('--nsga_crossover_prob', type=float, default=0.8, help='Crossover probability pc')
    parser.add_argument('--nsga_mutation_prob', type=float, default=0.2, help='Mutation probability pm')
    parser.add_argument('--nsga_mutation_gene_rate', type=float, default=0.15,
                        help='Per-gene mutation rate when mutation triggers')
    parser.add_argument('--bn_cal_batches', type=int, default=4,
                        help='Train mini-batches used for BatchNorm calibration of each candidate')
    parser.add_argument('--nsga_val_batches', type=int, default=None,
                        help='Validation batches per candidate (None = full val set)')
    parser.add_argument('--nsga_stagnation_limit', type=int, default=5,
                        help='Stop early if the Pareto front is unchanged for T generations')
    parser.add_argument('--nsga_max_flops', type=float, default=12.0,
                        help='Hard FLOPs (GMac) budget for candidate architectures')

    args = parser.parse_args()
    main(args)
