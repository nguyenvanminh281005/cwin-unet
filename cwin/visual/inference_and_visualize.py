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
from PIL import Image
import argparse
from tqdm import tqdm
import random

# Add paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, CURRENT_DIR)

from cwin import genotypes
from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7
from datasets import get_dataloder, datasets_dict
from utils import BinaryIndicatorsMetric
from utils.count_flops import get_model_complexity_info


def load_model(checkpoint_path, genotype_name, args):
    """Load model from checkpoint"""
    print(f"\n{'='*80}")
    print(f"Loading model from: {checkpoint_path}")
    print(f"{'='*80}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Prioritize genotype from checkpoint if it exists
    if 'genotype' in checkpoint:
        genotype = checkpoint['genotype']
        genotype_name = "loaded_from_checkpoint"
        print(f"Genotype: Loaded from checkpoint!")
    else:
        # Fallback to provided genotype name
        print(f"Genotype: {genotype_name} (from args)")
        try:
            genotype = eval(f'genotypes.{genotype_name}')
        except AttributeError:
            print(f"ERROR: Genotype '{genotype_name}' not found in genotypes.py!")
            sys.exit(1)

    # Determine layers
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
        aux=args.aux
    )

    # Handle DataParallel state dict
    state_dict = checkpoint['state_dict']
    if list(state_dict.keys())[0].startswith('module.'):
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k[7:]] = v  # remove 'module.' prefix
        state_dict = new_state_dict

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print("\n--- Initial model load failed ---")
        # Heuristic-based fallback for common mismatches
        if 'Missing key(s)' in str(e) and 'transformer' in checkpoint_path and args.dataset == 'chaos':
            print("WARNING: State dict mismatch. Checkpoint appears to be a CHAOS transformer model.")
            print("Attempting to load with fallback genotype: 'chaos_transformer_20260123'")
            
            try:
                genotype_name = 'chaos_transformer_20260123'
                genotype = eval(f'genotypes.{genotype_name}')
                print(f"Re-building model with new genotype: {genotype_name}")

                # Rebuild model with the fallback genotype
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
                    aux=args.aux
                )
                model.load_state_dict(state_dict) # Retry loading state dict

            except Exception as fallback_e:
                print(f"--- Fallback attempt FAILED ---")
                print(f"Error during fallback: {fallback_e}")
                print("Re-raising original error...")
                raise e
        else:
            # If not the specific chaos-transformer case, just re-raise the original error
            raise e

    model.eval()
    print(f"✓ Model loaded successfully!")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")

    return model


def calculate_flops(model, input_size, in_channels, device):
    """Calculate FLOPs and parameters of the model"""
    print(f"\n{'='*80}")
    print(f"Calculating FLOPs and Parameters...")
    print(f"{'='*80}")
    
    model.eval()
    
    # Input resolution: (channels, height, width)
    input_res = (in_channels, input_size, input_size)
    
    try:
        flops_str, params_str = get_model_complexity_info(
            model, 
            input_res,
            print_per_layer_stat=False,
            as_strings=True
        )
        
        # Also get raw numbers
        flops, params = get_model_complexity_info(
            model, 
            input_res,
            print_per_layer_stat=False,
            as_strings=False
        )
        
        print(f"  Input size:  {input_res}")
        print(f"  FLOPs:       {flops_str}")
        print(f"  Parameters:  {params_str}")
        print(f"  FLOPs (raw): {flops:,.0f}")
        print(f"  Params (raw): {params:,}")
        print(f"{'='*80}")
        
        return flops, params, flops_str, params_str
        
    except Exception as e:
        print(f"Warning: Could not calculate FLOPs: {e}")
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


def export_sample_visualizations(images, masks, predictions, save_dir, num_samples=8):
    """Export each sampled result as one image file."""
    total_images = len(images)
    if total_images == 0:
        print("Warning: No images available for visualization export.")
        return []

    num_samples = min(num_samples, total_images)
    indices = random.sample(range(total_images), num_samples)
    print(f"\nRandomly selected sample indices: {indices}")

    os.makedirs(save_dir, exist_ok=True)
    saved_paths = []

    for sample_idx, img_idx in enumerate(indices, start=1):
        # Convert tensors to numpy arrays
        img = images[img_idx].cpu().numpy()
        mask = masks[img_idx].cpu().numpy()
        pred_logits = predictions[img_idx].cpu().numpy()

        # Convert logits to probability for plotting
        pred = 1.0 / (1.0 + np.exp(-pred_logits))

        # Denormalize image (assuming ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        img = img * std + mean
        img = np.clip(img, 0, 1)
        img = np.transpose(img, (1, 2, 0))

        # Squeeze channel dimension where needed
        if mask.shape[0] == 1:
            mask = mask[0]
        if pred.shape[0] == 1:
            pred = pred[0]

        pred_binary = (pred > 0.5).astype(np.float32)
        error = np.abs(mask - pred_binary)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        axes[0].imshow(img)
        axes[0].set_title(f'Input #{img_idx}', fontsize=11, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Ground Truth', fontsize=11, fontweight='bold')
        axes[1].axis('off')

        axes[2].imshow(pred_binary, cmap='gray')
        axes[2].set_title('Prediction (binary)', fontsize=11, fontweight='bold')
        axes[2].axis('off')

        axes[3].imshow(error, cmap='hot')
        axes[3].set_title('Error Map', fontsize=11, fontweight='bold')
        axes[3].axis('off')

        plt.tight_layout()

        save_path = os.path.join(save_dir, f'sample_{sample_idx:02d}_idx_{img_idx}.png')
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        saved_paths.append(save_path)

    print(f"✓ Exported {len(saved_paths)} sample images to: {save_dir}")
    return saved_paths


def evaluate_model(model, dataloader, device):
    """Evaluate model on dataset"""
    print(f"\n{'='*80}")
    print(f"Evaluating model...")
    print(f"{'='*80}")
    
    metric = BinaryIndicatorsMetric()
    model.eval()
    
    all_images = []
    all_masks = []
    all_predictions = []
    
    with torch.no_grad():
        for images, masks, _ in tqdm(dataloader, desc="Inference"):
            images = images.to(device)
            masks = masks.to(device)
            
            # Predict
            preds = predict_single_image(model, images, device)
            
            # Store for visualization
            all_images.extend(images.cpu())
            all_masks.extend(masks.cpu())
            all_predictions.extend(preds.cpu())
            
            # Update metrics
            preds_flat = preds.view(preds.size(0), -1)
            masks_flat = masks.view(masks.size(0), -1)
            metric.update(labels=masks_flat, preds=preds_flat, n=images.size(0))
    
    # Get metrics
    recall, specificity, precision, f1, jc, dice, acc = metric.get_avg
    
    print(f"\n{'='*80}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*80}")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Dice:        {dice:.4f}")
    print(f"Jaccard:     {jc:.4f}")
    print(f"F1 Score:    {f1:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"{'='*80}")
    
    return all_images, all_masks, all_predictions, {
        'accuracy': acc,
        'dice': dice,
        'jaccard': jc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'specificity': specificity
    }


def main(args):
    # Set random seed for reproducibility if specified, otherwise use random seed
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        print(f"Using fixed random seed: {args.seed}")
    else:
        seed = random.randint(0, 999999)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"Using random seed: {seed} (different samples each run)")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() and args.gpus > 0 else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(args.checkpoint, args.genotype_name, args)
    model = model.to(device)
    
    # Calculate FLOPs
    flops, params, flops_str, params_str = calculate_flops(model, args.crop_size, args.in_channels, device)
    
    # Load data
    print(f"\n{'='*80}")
    print(f"Loading dataset: {args.dataset}")
    print(f"{'='*80}")
    
    if args.split == 'test':
        # Try test split first
        try:
            dataloader = get_dataloder(args, split_flag="test")
        except:
            print("Warning: No test split found, using validation split")
            dataloader = get_dataloder(args, split_flag="valid")
    else:
        dataloader = get_dataloder(args, split_flag=args.split)
    
    print(f"✓ Loaded {len(dataloader.dataset)} images")
    
    # Evaluate
    images, masks, predictions, metrics = evaluate_model(model, dataloader, device)
    
    # Print summary with FLOPs
    print(f"\n{'='*80}")
    print(f"MODEL SUMMARY")
    print(f"{'='*80}")
    if flops_str and params_str:
        print(f"  FLOPs:      {flops_str}")
        print(f"  Parameters: {params_str}")
    print(f"  Dice:       {metrics['dice']:.4f}")
    print(f"  Jaccard:    {metrics['jaccard']:.4f}")
    print(f"{'='*80}")
    
    # Visualize
    print(f"\n{'='*80}")
    print(f"Creating visualizations...")
    print(f"{'='*80}")
    
    base_save_dir = args.save_dir if args.save_dir else os.path.dirname(args.checkpoint)
    save_dir = os.path.join(base_save_dir, args.dataset)
    export_sample_visualizations(
        images,
        masks,
        predictions,
        save_dir=save_dir,
        num_samples=args.num_samples
    )
    
    print(f"\n{'='*80}")
    print(f"Done!")
    print(f"{'='*80}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference and Visualization')
    
    # Model args
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pth.tar)')
    parser.add_argument('--genotype_name', type=str, default='baseline_cvc_layer7',
                       help='Genotype name')
    parser.add_argument('--model', type=str, default='layer7_cwin-unet',
                       help='Model architecture name')
    
    # Dataset args
    parser.add_argument('--dataset', type=str, default='cvc',
                       choices=sorted(datasets_dict.keys()),
                       help='Dataset name')
    parser.add_argument('--split', type=str, default='valid',
                       choices=['train', 'valid', 'test'],
                       help='Dataset split to use')
    parser.add_argument('--base_size', type=int, default=256)
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--val_batch', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    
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
    
    # Visualization args
    parser.add_argument('--num_samples', type=int, default=4,
                       help='Number of samples to visualize')
    parser.add_argument('--save_dir', type=str, default=None,
                       help='Directory to save visualizations')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducible sampling. If None, uses different random samples each run.')
    parser.add_argument('--gpus', type=int, default=1)
    
    args = parser.parse_args()
    
    main(args)
