#!/usr/bin/env python3
"""
Script để load model, chạy inference và visualize kết quả segmentation
Mỗi lần chạy sẽ random sample các ảnh khác nhau
"""
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from tqdm import tqdm
import random
import time
import psutil

# Add paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, CURRENT_DIR)

import genotypes
from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7
from datasets import get_dataloder, datasets_dict
from utils import BinaryIndicatorsMetric
from utils.count_flops import get_model_complexity_info


def normalize_inference_args(args):
    """Align aliases and defaults with train.py/retrain.py expectations."""
    if not hasattr(args, 'init_channels') or args.init_channels is None:
        args.init_channels = getattr(args, 'init_channel', 16)
    if not hasattr(args, 'init_channel') or args.init_channel is None:
        args.init_channel = args.init_channels

    if not hasattr(args, 'in_channels') or args.in_channels is None:
        args.in_channels = getattr(args, 'input_c', 3)
    if not hasattr(args, 'input_c') or args.input_c is None:
        args.input_c = args.in_channels

    if not hasattr(args, 'train_batch'):
        args.train_batch = getattr(args, 'val_batch', 4)

    if not hasattr(args, 'transformer_type'):
        args.transformer_type = None
    if not hasattr(args, 'window_size'):
        args.window_size = None
    if not hasattr(args, 'num_encoder_layers'):
        args.num_encoder_layers = None


def strip_module_prefix(state_dict):
    """Remove 'module.' prefix from state dict if it exists (from DataParallel)."""
    if not state_dict:
        return state_dict
    first_key = next(iter(state_dict.keys()))
    if first_key.startswith("module."):
        return {k[7:]: v for k, v in state_dict.items()}
    return state_dict


def get_state_dict_from_checkpoint(checkpoint):
    """Extract state dict from checkpoint dictionary or return as is."""
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def get_transformer_config_map(genotype):
    """Extract transformer_configs from genotype if they exist."""
    genotype_configs = getattr(genotype, "transformer_configs", None)
    if isinstance(genotype_configs, dict):
        return {int(k): v for k, v in genotype_configs.items() if isinstance(v, dict)}
    if isinstance(genotype_configs, list):
        config_map = {}
        for entry in genotype_configs:
            if not isinstance(entry, dict) or "connection_idx" not in entry:
                continue
            config_map[int(entry["connection_idx"])] = entry
        return config_map
    return {}


def get_checkpoint_transformer_config(checkpoint):
    """Extract transformer_config metadata from checkpoint."""
    if isinstance(checkpoint, dict):
        return checkpoint.get("transformer_config") or {}
    return {}


def validate_checkpoint_config(args, checkpoint_config, genotype):
    """Warn about mismatches between checkpoint metadata and provided genotype/args."""
    checkpoint_genotype = checkpoint_config.get("genotype_name")
    current_genotype_name = getattr(args, 'genotype_name', 'unknown')
    
    if checkpoint_genotype and checkpoint_genotype != current_genotype_name:
        print(f"WARNING: Checkpoint genotype mismatch: checkpoint='{checkpoint_genotype}', "
              f"but args.genotype_name='{current_genotype_name}'.")

    for attr in ("transformer_type", "window_size", "num_encoder_layers"):
        checkpoint_value = checkpoint_config.get(attr)
        genotype_value = getattr(genotype, attr, None)
        if checkpoint_value is not None and genotype_value is not None and checkpoint_value != genotype_value:
            print(f"WARNING: Checkpoint {attr} mismatch: checkpoint={checkpoint_value}, "
                  f"genotype {current_genotype_name}={genotype_value}.")


def load_model(checkpoint_path, genotype_name, args):
    """Load model from checkpoint with robust metadata and mismatch handling."""

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    checkpoint_config = get_checkpoint_transformer_config(checkpoint)

    # 1. Resolve Genotype
    # Priority: Metadata > Args > Default
    checkpoint_genotype_name = checkpoint_config.get("genotype_name")
    
    if 'genotype' in checkpoint:
        genotype = checkpoint['genotype']
    elif checkpoint_genotype_name and hasattr(genotypes, checkpoint_genotype_name):
        genotype = getattr(genotypes, checkpoint_genotype_name)
    else:
        try:
            genotype = getattr(genotypes, genotype_name)
        except AttributeError:
            print(f"ERROR: Genotype '{genotype_name}' not found in genotypes.py!")
            sys.exit(1)

    # Validate and issue warnings
    validate_checkpoint_config(args, checkpoint_config, genotype)

    # 2. Resolve Model Structure
    if 'layer7' in args.model:
        layers = 7
    elif 'layer9' in args.model:
        layers = 9
    else:
        layers = args.layers

    # 3. Resolve Transformer Settings
    # HEURISTIC: If checkpoint metadata exists, it's the most reliable.
    # If args.transformer_type is provided, it OVERRIDES (user knows best).
    
    transformer_type = args.transformer_type
    if transformer_type is None:
        transformer_type = checkpoint_config.get("transformer_type", getattr(genotype, 'transformer_type', 'deformable'))
    
    window_size = args.window_size
    if window_size is None:
        window_size = checkpoint_config.get("window_size", getattr(genotype, 'window_size', 7))
    
    num_encoder_layers = args.num_encoder_layers
    if num_encoder_layers is None:
        num_encoder_layers = checkpoint_config.get("num_encoder_layers", getattr(genotype, 'num_encoder_layers', 6))

    transformer_configs = get_transformer_config_map(genotype)

    # 4. Build Model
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
        transformer_configs=transformer_configs,
    )

    # 5. Load State Dict
    state_dict = get_state_dict_from_checkpoint(checkpoint)
    state_dict = strip_module_prefix(state_dict)

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        # Check if the mismatch is likely due to genotype/checkpoint incompatibility
        if checkpoint_genotype_name and checkpoint_genotype_name != genotype_name:
            # Auto-correction attempt if the target genotype exists
            if hasattr(genotypes, checkpoint_genotype_name):
                try:
                    genotype_fb = getattr(genotypes, checkpoint_genotype_name)
                    model = BuildSinglePthPrune_l7(
                        genotype=genotype_fb,
                        input_c=args.in_channels,
                        c=args.init_channels,
                        num_classes=args.nclass,
                        meta_node_num=args.middle_nodes,
                        layers=layers,
                        dp=args.dropout_prob,
                        use_sharing=args.use_sharing,
                        double_down_channel=args.double_down_channel,
                        aux=args.aux,
                        transformer_type=checkpoint_config.get("transformer_type", getattr(genotype_fb, 'transformer_type', transformer_type)),
                        window_size=checkpoint_config.get("window_size", getattr(genotype_fb, 'window_size', window_size)),
                        num_encoder_layers=checkpoint_config.get("num_encoder_layers", getattr(genotype_fb, 'num_encoder_layers', num_encoder_layers)),
                        transformer_configs=get_transformer_config_map(genotype_fb),
                    )
                    model.load_state_dict(state_dict)
                    model.eval()
                    return model
                except Exception:
                    pass

        # Heuristic-based fallback for CHAOS if everything else fails
        if 'transformer' in checkpoint_path and args.dataset == 'chaos':
            try:
                genotype_name_fb = 'chaos_transformer_20260123'
                genotype_fb = getattr(genotypes, genotype_name_fb)
                model = BuildSinglePthPrune_l7(
                    genotype=genotype_fb,
                    input_c=args.in_channels,
                    c=args.init_channels,
                    num_classes=args.nclass,
                    meta_node_num=args.middle_nodes,
                    layers=layers,
                    dp=args.dropout_prob,
                    use_sharing=args.use_sharing,
                    double_down_channel=args.double_down_channel,
                    aux=args.aux,
                    transformer_type=getattr(genotype_fb, 'transformer_type', transformer_type),
                    window_size=getattr(genotype_fb, 'window_size', window_size),
                    num_encoder_layers=getattr(genotype_fb, 'num_encoder_layers', num_encoder_layers),
                    transformer_configs=get_transformer_config_map(genotype_fb),
                )
                model.load_state_dict(state_dict)
                model.eval()
                return model
            except Exception:
                pass

        raise e

    model.eval()
    return model


def calculate_flops(model, input_size, in_channels, device):
    """Calculate FLOPs and parameters of the model"""
    model.eval()
    input_res = (in_channels, input_size, input_size)
    try:
        flops_str, params_str = get_model_complexity_info(
            model,
            input_res,
            print_per_layer_stat=False,
            as_strings=True
        )
        flops, params = get_model_complexity_info(
            model,
            input_res,
            print_per_layer_stat=False,
            as_strings=False
        )
        return flops, params, flops_str, params_str
    except Exception:
        return None, None, None, None


def predict_single_image(model, image, device):
    """Predict single image - returns logits (without sigmoid)"""
    with torch.no_grad():
        image = image.to(device)
        if len(image.shape) == 3:
            image = image.unsqueeze(0)  # Add batch dimension
        
        outputs = model(image)
        
        # Get final output (last in list for deep supervision)
        if isinstance(outputs, list):
            output = outputs[-1]
        else:
            output = outputs
        
        # Return logits (no sigmoid) - will be applied by metric or visualization
        
    return output


def visualize_results(images, masks, predictions, save_dir=None, num_samples=8):
    """Visualize segmentation results"""
    num_samples = min(num_samples, len(images))
    
    # Random sample indices
    indices = random.sample(range(len(images)), num_samples)
    print(f"\nRandomly selected sample indices: {indices}")
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4*num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for plot_idx, img_idx in enumerate(indices):
        # Convert to numpy
        img = images[img_idx].cpu().numpy()
        mask = masks[img_idx].cpu().numpy()
        pred_logits = predictions[img_idx].cpu().numpy()
        
        # Apply sigmoid to logits for visualization
        pred = 1.0 / (1.0 + np.exp(-pred_logits))
        
        # Denormalize image.
        # CVC (and all datasets here) are normalized with mean=(0.5,0.5,0.5)
        # std=(0.5,0.5,0.5) — NOT ImageNet stats. See cvc.py Totensor_Normalize.
        mean = np.array([0.5, 0.5, 0.5]).reshape(3, 1, 1)
        std = np.array([0.5, 0.5, 0.5]).reshape(3, 1, 1)
        img = img * std + mean
        img = np.clip(img, 0, 1)
        img = np.transpose(img, (1, 2, 0))
        
        # Squeeze mask and prediction
        if mask.shape[0] == 1:
            mask = mask[0]
        if pred.shape[0] == 1:
            pred = pred[0]
        
        # Plot
        axes[plot_idx, 0].imshow(img)
        axes[plot_idx, 0].set_title(f'Input Image #{img_idx}', fontsize=12, fontweight='bold')
        axes[plot_idx, 0].axis('off')
        
        axes[plot_idx, 1].imshow(mask, cmap='gray')
        axes[plot_idx, 1].set_title('Ground Truth', fontsize=12, fontweight='bold')
        axes[plot_idx, 1].axis('off')
        
        axes[plot_idx, 2].imshow(pred, cmap='gray')
        axes[plot_idx, 2].set_title('Prediction', fontsize=12, fontweight='bold')
        axes[plot_idx, 2].axis('off')
    
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'visualization.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Visualization saved to: {save_path}")
    
    # plt.show()


def visualize_overlay(images, masks, predictions, save_dir=None, num_samples=8):
    """Visualize with overlay comparison"""
    num_samples = min(num_samples, len(images))
    
    # Random sample indices
    indices = random.sample(range(len(images)), num_samples)
    print(f"\nRandomly selected sample indices for overlay: {indices}")
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for plot_idx, img_idx in enumerate(indices):
        # Convert to numpy
        img = images[img_idx].cpu().numpy()
        mask = masks[img_idx].cpu().numpy()
        pred_logits = predictions[img_idx].cpu().numpy()
        
        # Apply sigmoid to logits for visualization
        pred = 1.0 / (1.0 + np.exp(-pred_logits))
        
        # Denormalize image.
        # CVC (and all datasets here) are normalized with mean=(0.5,0.5,0.5)
        # std=(0.5,0.5,0.5) — NOT ImageNet stats. See cvc.py Totensor_Normalize.
        mean = np.array([0.5, 0.5, 0.5]).reshape(3, 1, 1)
        std = np.array([0.5, 0.5, 0.5]).reshape(3, 1, 1)
        img = img * std + mean
        img = np.clip(img, 0, 1)
        img = np.transpose(img, (1, 2, 0))
        
        # Squeeze mask and prediction
        if mask.shape[0] == 1:
            mask = mask[0]
        if pred.shape[0] == 1:
            pred = pred[0]
        
        # Binarize prediction
        pred_binary = (pred > 0.5).astype(np.float32)
        
        # Plot original image
        axes[plot_idx, 0].imshow(img)
        axes[plot_idx, 0].set_title(f'Input #{img_idx}', fontsize=12, fontweight='bold')
        axes[plot_idx, 0].axis('off')
        
        # Plot ground truth overlay
        axes[plot_idx, 1].imshow(img)
        axes[plot_idx, 1].imshow(mask, cmap='Reds', alpha=0.5)
        axes[plot_idx, 1].set_title('GT Overlay', fontsize=12, fontweight='bold')
        axes[plot_idx, 1].axis('off')
        
        # Plot prediction overlay
        axes[plot_idx, 2].imshow(img)
        axes[plot_idx, 2].imshow(pred_binary, cmap='Greens', alpha=0.5)
        axes[plot_idx, 2].set_title('Pred Overlay', fontsize=12, fontweight='bold')
        axes[plot_idx, 2].axis('off')
        
        # Plot difference (error map)
        error = np.abs(mask - pred_binary)
        axes[plot_idx, 3].imshow(error, cmap='hot')
        axes[plot_idx, 3].set_title('Error Map', fontsize=12, fontweight='bold')
        axes[plot_idx, 3].axis('off')
    
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'visualization_overlay.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Overlay visualization saved to: {save_path}")
    
    # plt.show()


def evaluate_model(model, dataloader, device):
    """Evaluate model on dataset with timing and VRAM tracking"""
    metric = BinaryIndicatorsMetric()
    model.eval()

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    pure_inf_time = 0.0
    num_images = 0

    with torch.no_grad():
        for images, masks, _ in tqdm(dataloader, desc="Inference", disable=True):
            images = images.to(device)
            masks = masks.to(device)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t_inf_start = time.time()

            preds = predict_single_image(model, images, device)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            pure_inf_time += time.time() - t_inf_start
            num_images += images.size(0)

            preds_flat = preds.view(preds.size(0), -1)
            masks_flat = masks.view(masks.size(0), -1)
            metric.update(labels=masks_flat, preds=preds_flat, n=images.size(0))

    vram_peak_allocated = 0.0
    if device.type == 'cuda':
        vram_peak_allocated = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    avg_inf_time_per_img = (pure_inf_time / num_images) * 1000 if num_images > 0 else 0.0
    inference_fps = num_images / pure_inf_time if pure_inf_time > 0 else 0.0

    recall, specificity, precision, f1, jc, dice, acc = metric.get_avg

    return {
        'dice': dice,
        'jaccard': jc,
        'avg_inference_time_per_img': avg_inf_time_per_img,
        'inference_fps': inference_fps,
        'vram_peak_allocated_mb': vram_peak_allocated,
    }


def main(args):
    normalize_inference_args(args)

    # Seed resolution: --manualSeed takes priority over --seed
    effective_seed = args.manualSeed if args.manualSeed is not None else args.seed
    if effective_seed is not None:
        random.seed(effective_seed)
        np.random.seed(effective_seed)
        torch.manual_seed(effective_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(effective_seed)
    else:
        effective_seed = random.randint(0, 999999)
        random.seed(effective_seed)
        np.random.seed(effective_seed)
        torch.manual_seed(effective_seed)

    # Setup device
    force_cpu = getattr(args, 'cpu', False) or args.gpus <= 0
    device = torch.device('cuda' if torch.cuda.is_available() and not force_cpu else 'cpu')

    # Load model
    model = load_model(args.checkpoint, args.genotype_name, args)
    model = model.to(device)

    # Calculate FLOPs & Params
    flops, params, flops_str, params_str = calculate_flops(model, args.crop_size, args.in_channels, device)

    # Load data
    if args.split == 'test':
        try:
            dataloader = get_dataloder(args, split_flag="test")
        except Exception:
            dataloader = get_dataloder(args, split_flag="valid")
    else:
        dataloader = get_dataloder(args, split_flag=args.split)

    # Evaluate
    metrics = evaluate_model(model, dataloader, device)

    # ── Final Results ──────────────────────────────────────────────
    print(f"{'='*50}")
    print(f"  Dice:       {metrics['dice']:.3f}")
    print(f"  Jaccard:    {metrics['jaccard']:.3f}")
    if params_str:
        print(f"  Params:     {params_str}")
    if flops:
        print(f"  FLOPs:      {flops / 1e9:.2f} GFLOPs")
    print(f"  FPS:        {metrics['inference_fps']:.1f}")
    if device.type == 'cuda':
        print(f"  Peak VRAM:  {metrics['vram_peak_allocated_mb']:.2f} MB")
    print(f"{'='*50}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference and Visualization')
    
    # Model args
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pth.tar)')
    parser.add_argument('--genotype_name', type=str, default='cvc_genotypes',
                       help='Genotype name')
    parser.add_argument('--model', type=str, default='layer7_double_deep',
                       help='Model architecture name')
    
    # Dataset args
    parser.add_argument('--dataset', type=str, default='cvc',
                       choices=sorted(datasets_dict.keys()),
                       help='Dataset name')
    parser.add_argument('--dataset_root', type=str, default=None,
                       help='Dataset root path')
    parser.add_argument('--split', type=str, default='valid',
                       choices=['train', 'valid', 'test'],
                       help='Dataset split to use')
    # base_size / crop_size: use 256 for square datasets (CHAOS, ACDC, ISIC2018).
    # For CVC-ClinicDB (384x288), pass --base_size 384 --crop_size 256 explicitly.
    parser.add_argument('--base_size', type=int, default=256)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--split_seed', type=int, default=42,
                       help='Seed for the reproducible random shuffle split in CVC. '
                            'MUST match the value used during retrain (default 42).')
    parser.add_argument('--train_batch', type=int, default=4)
    parser.add_argument('--val_batch', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--data_limit', type=int, default=None)
    parser.add_argument('--train_portion', type=float, default=0.7,
                       help='Train portion ratio — MUST match the value used during retrain '
                            '(retrain.py default: 0.7). Controls which samples are in val split.')
    parser.add_argument('--val_portion', type=float, default=0.3,
                       help='Val portion ratio — MUST match the value used during retrain '
                            '(retrain.py default: 0.3). Controls which samples are in val split.')
    
    # Model config (should match training config)
    parser.add_argument('--in_channels', type=int, default=3)
    parser.add_argument('--init_channels', type=int, default=16)
    parser.add_argument('--nclass', type=int, default=1)
    parser.add_argument('--middle_nodes', type=int, default=4)
    parser.add_argument('--layers', type=int, default=7)
    parser.add_argument('--dropout_prob', type=float, default=0.2)
    parser.add_argument('--use_sharing', type=bool, default=True)
    parser.add_argument('--double_down_channel', type=bool, default=True)
    parser.add_argument('--aux', type=bool, default=False)
    parser.add_argument('--transformer_type', type=str, default=None,
                       choices=['deformable', 'swin', 'both'],
                       help="Override transformer type. If None, use genotype setting")
    parser.add_argument('--window_size', type=int, default=None,
                       help='Override Swin window size. If None, use genotype setting')
    parser.add_argument('--num_encoder_layers', type=int, default=None,
                       help='Override transformer encoder layers. If None, use genotype setting')
    
    # Visualization args
    parser.add_argument('--num_samples', type=int, default=4,
                       help='Number of samples to visualize')
    parser.add_argument('--save_dir', type=str, default=None,
                       help='Directory to save visualizations')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducible sampling. '
                            'Use the same value as --manualSeed in retrain.')
    parser.add_argument('--manualSeed', type=int, default=None,
                       help='Alias for --seed, matches retrain.py naming. '
                            'Priority over --seed if both are set. '
                            'retrain.py default is 100 unless you changed it.')
    parser.add_argument('--gpus', type=int, default=1,
                       help='Number of GPUs to use. Set to 0 to use CPU (backward-compatible). '
                            'Default: 1 (GPU).')
    parser.add_argument('--cpu', action='store_true', default=False,
                       help='Force CPU inference even if a GPU is available. '
                            'Equivalent to --gpus 0 but more explicit.')
    
    args = parser.parse_args()
    
    main(args)
