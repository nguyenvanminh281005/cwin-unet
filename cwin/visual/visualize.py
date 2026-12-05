#!/usr/bin/env python3
"""
Save Cwin-UNet error maps, optionally comparing against Swin-UNet.

For each dataset, this script:
1. Loads sample indices.
2. Runs inference with Cwin-UNet, and Swin-UNet if Swin args are provided.
3. Saves one image per sample containing:
   - Ground truth mask
   - Cwin-UNet segmentation error map
   - Swin-UNet segmentation error map, when enabled
"""

import argparse
import copy
import hashlib
import os
import random
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)   # repo root (parent of cwin/)
CWIN_ROOT = CURRENT_DIR                    # cwin/
RESEARCH_ROOT = os.path.dirname(PROJECT_ROOT)
SWIN_ROOT = os.path.join(RESEARCH_ROOT, "rel", "swin-unet")

# Ensure local modules resolve first (PROJECT_ROOT so `datasets/` is found before pip's `datasets`).
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, CWIN_ROOT)

from datasets import datasets_dict
import genotypes
from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7


def parse_args():
    def str2bool(v):
        if isinstance(v, bool):
            return v
        v = v.lower()
        if v in ("yes", "true", "t", "1", "y"):
            return True
        if v in ("no", "false", "f", "0", "n"):
            return False
        raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(
        description="Save Cwin-UNet GT/error maps, optionally comparing with Swin-UNet"
    )

    # Global
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cvc", "covid", "chaos", "isic2018", "acdc"],
        help="Datasets to evaluate. Must exist in trans-cwin datasets_dict.",
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "valid", "val", "test"])
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    # Dataset-related defaults used by trans-cwin datasets.
    # These are dataset-neutral safe defaults.
    # Per-dataset overrides:
    #   CVC-ClinicDB : --base_size 384 --val_portion 0.3
    #   CHAOS/ACDC   : --base_size 256 --val_portion 0.1  (or match your retrain script)
    #   ISIC2018     : --base_size 256 --val_portion 0.2
    #   NOTE: ISIC2018 uses base_size in RandomScaleCrop — wrong value changes augmentation!
    parser.add_argument("--base_size", type=int, default=256)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--train_portion", type=float, default=0.7)
    # val_portion default 0.1: safe neutral. Override per dataset to match retrain:
    #   CVC=0.3, ISIC2018=0.2, CHAOS/ACDC=0.1 (or check your run_retrain_*.sh scripts).
    parser.add_argument("--val_portion", type=float, default=0.1)
    parser.add_argument("--data_limit", type=int, default=None)
    # Seed for the reproducible random shuffle split (cvc.py). MUST match retrain (default 42).
    parser.add_argument("--split_seed", type=int, default=42,
                        help="Seed for CVC random shuffle split. Must match retrain value (default 42).")
    parser.add_argument("--image_path", type=str, default=None,
                        help="Path to a specific image to visualize alongside random samples.")

    # Cwin-UNet
    parser.add_argument("--cwin_checkpoint", type=str, required=True, help="Path to CWIN checkpoint")
    parser.add_argument(
        "--cwin_genotype",
        type=str,
        required=True,
        help="Genotype name in cwin/genotypes.py (e.g., cvc_genotypes)",
    )
    parser.add_argument("--cwin_model", type=str, default="layer7_double_deep")
    parser.add_argument("--cwin_init_channels", type=int, default=16)
    parser.add_argument("--cwin_nclass", type=int, default=1)
    parser.add_argument("--cwin_middle_nodes", type=int, default=4)
    parser.add_argument("--cwin_layers", type=int, default=7)
    parser.add_argument("--cwin_dropout_prob", type=float, default=0.2)
    parser.add_argument("--cwin_use_sharing", type=str2bool, default=True)
    parser.add_argument("--cwin_double_down_channel", type=str2bool, default=True)
    parser.add_argument("--cwin_aux", type=str2bool, default=False)

    # Swin-UNet (load style follows rel/swin-unet/test.py)
    parser.add_argument("--swin_cfg", type=str, default=None, help="Path to Swin config yaml")
    parser.add_argument("--swin_checkpoint", type=str, default=None, help="Path to Swin checkpoint")
    parser.add_argument("--swin_num_classes", type=int, default=2)
    parser.add_argument("--swin_img_size", type=int, default=224)

    # Options required by get_config(args) in rel/swin-unet/config.py
    parser.add_argument("--swin_opts", nargs="+", default=None)
    parser.add_argument("--swin_batch_size", type=int, default=24)
    parser.add_argument("--swin_zip", action="store_true")
    parser.add_argument("--swin_cache_mode", type=str, default="part", choices=["no", "full", "part"])
    parser.add_argument("--swin_resume", type=str, default="")
    parser.add_argument("--swin_accumulation_steps", type=int, default=None)
    parser.add_argument("--swin_use_checkpoint", action="store_true")
    parser.add_argument("--swin_amp_opt_level", type=str, default="O1", choices=["O0", "O1", "O2"])
    parser.add_argument("--swin_tag", type=str, default="compare")
    parser.add_argument("--swin_eval", action="store_true")
    parser.add_argument("--swin_throughput", action="store_true")

    return parser.parse_args()


def get_device(device_arg):
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def strip_module_prefix(state_dict):
    if not state_dict:
        return state_dict
    first_key = next(iter(state_dict.keys()))
    if first_key.startswith("module."):
        return {k[7:]: v for k, v in state_dict.items()}
    return state_dict


def get_state_dict_from_checkpoint(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def get_transformer_config_map(genotype):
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
    if isinstance(checkpoint, dict):
        return checkpoint.get("transformer_config") or {}
    return {}


def validate_checkpoint_config(args, checkpoint_config, genotype):
    checkpoint_genotype = checkpoint_config.get("genotype_name")
    if checkpoint_genotype and checkpoint_genotype != args.cwin_genotype:
        raise ValueError(
            "CWIN checkpoint genotype mismatch: "
            f"checkpoint was saved with '{checkpoint_genotype}', but --cwin_genotype is '{args.cwin_genotype}'."
        )

    for attr in ("transformer_type", "window_size", "num_encoder_layers"):
        checkpoint_value = checkpoint_config.get(attr)
        genotype_value = getattr(genotype, attr, None)
        if checkpoint_value is not None and genotype_value is not None and checkpoint_value != genotype_value:
            raise ValueError(
                f"CWIN checkpoint {attr} mismatch: checkpoint={checkpoint_value}, "
                f"genotype {args.cwin_genotype}={genotype_value}."
            )


def load_cwin_model(args, device):
    if not hasattr(genotypes, args.cwin_genotype):
        raise ValueError(f"Genotype '{args.cwin_genotype}' not found in cwin/genotypes.py")

    genotype = getattr(genotypes, args.cwin_genotype)
    checkpoint = torch.load(args.cwin_checkpoint, map_location=device)
    checkpoint_config = get_checkpoint_transformer_config(checkpoint)
    validate_checkpoint_config(args, checkpoint_config, genotype)
    transformer_config_map = get_transformer_config_map(genotype)

    transformer_type = checkpoint_config.get("transformer_type", getattr(genotype, "transformer_type", "deformable"))
    window_size = checkpoint_config.get("window_size", getattr(genotype, "window_size", 7))
    num_encoder_layers = checkpoint_config.get(
        "num_encoder_layers",
        getattr(genotype, "num_encoder_layers", 6),
    )

    if "layer7" in args.cwin_model:
        layers = 7
    elif "layer9" in args.cwin_model:
        layers = 9
    else:
        layers = args.cwin_layers

    model = BuildSinglePthPrune_l7(
        genotype=genotype,
        input_c=args.in_channels,
        c=args.cwin_init_channels,
        num_classes=args.cwin_nclass,
        meta_node_num=args.cwin_middle_nodes,
        layers=layers,
        dp=args.cwin_dropout_prob,
        use_sharing=args.cwin_use_sharing,
        double_down_channel=args.cwin_double_down_channel,
        aux=args.cwin_aux,
        transformer_type=transformer_type,
        window_size=window_size,
        num_encoder_layers=num_encoder_layers,
        transformer_configs=transformer_config_map,
    ).to(device)

    state_dict = get_state_dict_from_checkpoint(checkpoint)
    state_dict = strip_module_prefix(state_dict)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def build_swin_config_args(args):
    return SimpleNamespace(
        cfg=args.swin_cfg,
        opts=args.swin_opts,
        batch_size=args.swin_batch_size,
        zip=args.swin_zip,
        cache_mode=args.swin_cache_mode,
        resume=args.swin_resume,
        accumulation_steps=args.swin_accumulation_steps,
        use_checkpoint=args.swin_use_checkpoint,
        amp_opt_level=args.swin_amp_opt_level,
        tag=args.swin_tag,
        eval=args.swin_eval,
        throughput=args.swin_throughput,
    )


def load_swin_model(args, device):
    if SWIN_ROOT not in sys.path:
        sys.path.insert(0, SWIN_ROOT)

    # Import after path injection to follow rel/swin-unet/test.py style.
    from config import get_config as get_swin_config
    from networks.vision_transformer import SwinUnet as SwinUNet

    swin_cfg_args = build_swin_config_args(args)
    config = get_swin_config(swin_cfg_args)

    model = SwinUNet(config, img_size=args.swin_img_size, num_classes=args.swin_num_classes).to(device)

    checkpoint = torch.load(args.swin_checkpoint, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    state_dict = strip_module_prefix(state_dict)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def normalize_case_name(case_name):
    if isinstance(case_name, (list, tuple)):
        return "_".join(str(x) for x in case_name)
    return str(case_name)


def ensure_mask_2d(mask_tensor):
    mask_np = mask_tensor.detach().cpu().numpy()
    if mask_np.ndim == 3 and mask_np.shape[0] == 1:
        mask_np = mask_np[0]
    elif mask_np.ndim == 3 and mask_np.shape[-1] == 1:
        mask_np = mask_np[..., 0]
    return mask_np


def gt_to_binary(mask_tensor):
    mask_np = ensure_mask_2d(mask_tensor)
    if mask_np.max() > 1.0:
        return (mask_np > 0).astype(np.float32)
    return (mask_np > 0.5).astype(np.float32)


def logits_to_binary(logits):
    # logits: [B, C, H, W]
    if logits.ndim != 4:
        raise ValueError(f"Expected logits with 4 dims, got shape={tuple(logits.shape)}")

    channels = logits.shape[1]
    if channels == 1:
        probs = torch.sigmoid(logits)
        pred = (probs > 0.5).float()
        return pred[:, 0]

    # Multi-class: foreground is any non-background class.
    cls = torch.argmax(logits, dim=1)
    return (cls > 0).float()


def forward_model(model, image_tensor, device):
    with torch.no_grad():
        x = image_tensor.unsqueeze(0).to(device)
        out = model(x)
        if isinstance(out, list):
            out = out[-1]
        return out


def forward_swin_with_resize(swin_model, image_tensor, device, swin_size):
    with torch.no_grad():
        x = image_tensor.unsqueeze(0).to(device)
        h, w = x.shape[-2], x.shape[-1]
        if h != swin_size or w != swin_size:
            x = F.interpolate(x, size=(swin_size, swin_size), mode="bilinear", align_corners=False)

        out = swin_model(x)
        if isinstance(out, list):
            out = out[-1]

        if out.shape[-2:] != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)

        return out


def build_dataset_args(args, dataset_name):
    ds_args = copy.deepcopy(args)
    ds_args.dataset = dataset_name
    return ds_args


def sample_indices(total, k, seed):
    k = min(k, total)
    rng = random.Random(seed)
    return sorted(rng.sample(range(total), k))


def stable_dataset_offset(name):
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10000


def tensor_to_display_image(image_tensor):
    img = image_tensor.detach().cpu().numpy()
    if img.ndim != 3:
        raise ValueError(f"Expected CHW image tensor, got shape {img.shape}")

    if img.shape[0] == 1:
        img = img[0]
    else:
        img = np.transpose(img, (1, 2, 0))

    img_min = float(np.min(img))
    img_max = float(np.max(img))
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = np.zeros_like(img, dtype=np.float32)
    return img


def should_run_swin(args):
    has_cfg = bool(args.swin_cfg)
    has_checkpoint = bool(args.swin_checkpoint)
    if has_cfg != has_checkpoint:
        raise ValueError("Provide both --swin_cfg and --swin_checkpoint to enable Swin-UNet comparison.")
    return has_cfg and has_checkpoint


def save_comparison_figure(input_cwin, gt, err_cwin, out_path, title, input_swin=None, err_swin=None):
    use_swin = input_swin is not None and err_swin is not None
    num_cols = 5 if use_swin else 3
    fig_width = 20 if use_swin else 12
    fig, axes = plt.subplots(1, num_cols, figsize=(fig_width, 4))

    if input_cwin.ndim == 2:
        axes[0].imshow(input_cwin, cmap="gray")
    else:
        axes[0].imshow(input_cwin)
    axes[0].set_title("Input Cwin-UNet")
    axes[0].axis("off")

    axes[1].imshow(gt, cmap="gray")
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(err_cwin, cmap="hot", vmin=0, vmax=1)
    axes[2].set_title("Cwin-UNet Error")
    axes[2].axis("off")

    if use_swin:
        if input_swin.ndim == 2:
            axes[3].imshow(input_swin, cmap="gray")
        else:
            axes[3].imshow(input_swin)
        axes[3].set_title("Input Swin-UNet")
        axes[3].axis("off")

        axes[4].imshow(err_swin, cmap="hot", vmin=0, vmax=1)
        axes[4].set_title("Swin-UNet Error")
        axes[4].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_prediction_figure(input_cwin, pred_cwin, out_path, title, input_swin=None, pred_swin=None):
    use_swin = input_swin is not None and pred_swin is not None
    num_cols = 4 if use_swin else 2
    fig_width = 16 if use_swin else 8
    fig, axes = plt.subplots(1, num_cols, figsize=(fig_width, 4))

    if input_cwin.ndim == 2:
        axes[0].imshow(input_cwin, cmap="gray")
    else:
        axes[0].imshow(input_cwin)
    axes[0].set_title("Input Cwin-UNet")
    axes[0].axis("off")

    axes[1].imshow(pred_cwin, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Cwin-UNet Prediction")
    axes[1].axis("off")

    if use_swin:
        if input_swin.ndim == 2:
            axes[2].imshow(input_swin, cmap="gray")
        else:
            axes[2].imshow(input_swin)
        axes[2].set_title("Input Swin-UNet")
        axes[2].axis("off")

        axes[3].imshow(pred_swin, cmap="gray", vmin=0, vmax=1)
        axes[3].set_title("Swin-UNet Prediction")
        axes[3].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_single_image(image_path, args, cwin_model, swin_model, device):
    import torchvision.transforms as transforms
    print(f"\n{'=' * 80}")
    print(f"Specific Image Evaluation")
    print(f"Image: {image_path}")
    print(f"{'=' * 80}")

    if not os.path.exists(image_path):
        print(f"[ERROR] Image path does not exist: {image_path}")
        return

    mode = "L" if args.in_channels == 1 else "RGB"
    img_pil = Image.open(image_path).convert(mode)
    
    transform = transforms.Compose([
        transforms.Resize((args.base_size, args.base_size)),
        transforms.ToTensor(),
    ])
    image = transform(img_pil)
    
    cwin_input_disp = tensor_to_display_image(image)
    
    cwin_logits = forward_model(cwin_model, image, device)
    cwin_pred = logits_to_binary(cwin_logits)[0].detach().cpu().numpy()
    
    swin_input_disp = None
    swin_pred_numpy = None
    
    if swin_model is not None:
        swin_input = image.unsqueeze(0)
        if swin_input.shape[-2:] != (args.swin_img_size, args.swin_img_size):
            swin_input = F.interpolate(
                swin_input,
                size=(args.swin_img_size, args.swin_img_size),
                mode="bilinear",
                align_corners=False,
            )
        swin_input_disp = tensor_to_display_image(swin_input[0])
        
        swin_logits = forward_swin_with_resize(swin_model, image, device, args.swin_img_size)
        swin_pred_numpy = logits_to_binary(swin_logits)[0].detach().cpu().numpy()
        
    out_name = f"specific_image_{os.path.basename(image_path)}_prediction.png"
    save_dir = args.output_dir
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, out_name)
    
    save_prediction_figure(
        cwin_input_disp,
        cwin_pred,
        out_path,
        f"Prediction for {os.path.basename(image_path)}",
        input_swin=swin_input_disp,
        pred_swin=swin_pred_numpy
    )
    print(f"Saved prediction for specific image to {out_path}")


def evaluate_dataset(dataset_name, args, cwin_model, swin_model, device):
    if dataset_name not in datasets_dict:
        raise ValueError(f"Dataset '{dataset_name}' not found in trans-cwin datasets_dict")

    ds_args = build_dataset_args(args, dataset_name)
    try:
        dataset = datasets_dict[dataset_name](
            args=ds_args,
            split=args.split,
            data_limit=args.data_limit,
        )
    except Exception as exc:
        print(f"[WARN] Failed to initialize dataset '{dataset_name}': {exc}")
        return

    if len(dataset) == 0:
        print(f"[WARN] Dataset '{dataset_name}' split '{args.split}' has 0 samples. Skipped.")
        return

    dataset_seed = args.sample_seed + stable_dataset_offset(dataset_name)
    indices = sample_indices(len(dataset), args.num_samples, dataset_seed)

    save_dir = os.path.join(args.output_dir, dataset_name)
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'=' * 80}")
    print(f"Dataset: {dataset_name}")
    print(f"Split: {args.split}")
    print(f"Total samples: {len(dataset)} | Selected: {len(indices)}")
    print(f"Output: {save_dir}")
    print(f"{'=' * 80}")

    for rank, idx in enumerate(tqdm(indices, desc=f"{dataset_name} samples"), start=1):
        image, mask, case_name = dataset[idx]

        cwin_input_disp = tensor_to_display_image(image)

        cwin_logits = forward_model(cwin_model, image, device)
        cwin_pred = logits_to_binary(cwin_logits)[0].detach().cpu().numpy()
        gt = gt_to_binary(mask)

        if cwin_pred.shape != gt.shape:
            cwin_pred = np.array(
                Image.fromarray(cwin_pred.astype(np.float32)).resize((gt.shape[1], gt.shape[0]))
            )
            cwin_pred = (cwin_pred > 0.5).astype(np.float32)

        err_cwin = np.abs(gt - cwin_pred)

        swin_input_disp = None
        err_swin = None
        if swin_model is not None:
            swin_input = image.unsqueeze(0)
            if swin_input.shape[-2:] != (args.swin_img_size, args.swin_img_size):
                swin_input = F.interpolate(
                    swin_input,
                    size=(args.swin_img_size, args.swin_img_size),
                    mode="bilinear",
                    align_corners=False,
                )
            swin_input_disp = tensor_to_display_image(swin_input[0])

            swin_logits = forward_swin_with_resize(swin_model, image, device, args.swin_img_size)
            swin_pred = logits_to_binary(swin_logits)[0].detach().cpu().numpy()

            if swin_pred.shape != gt.shape:
                swin_pred = np.array(
                    Image.fromarray(swin_pred.astype(np.float32)).resize((gt.shape[1], gt.shape[0]))
                )
                swin_pred = (swin_pred > 0.5).astype(np.float32)

            err_swin = np.abs(gt - swin_pred)

        case_str = normalize_case_name(case_name)
        file_name = f"sample_{rank:03d}_idx_{idx:05d}_{case_str}.png"
        out_path = os.path.join(save_dir, file_name)

        title = f"{dataset_name} | idx={idx} | case={case_str}"
        save_comparison_figure(
            cwin_input_disp,
            gt,
            err_cwin,
            out_path,
            title,
            input_swin=swin_input_disp,
            err_swin=err_swin,
        )


def main():
    args = parse_args()

    # Keep backward compatibility with dataset classes expecting these aliases.
    args.train_batch = 1
    args.val_batch = 1

    # Some dataset classes use these names.
    args.nclass = args.cwin_nclass

    device = get_device(args.device)
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    cwin_model = load_cwin_model(args, device)
    print("Loaded Cwin-UNet")

    swin_model = None
    if should_run_swin(args):
        swin_model = load_swin_model(args, device)
        print("Loaded Swin-UNet")
    else:
        print("Swin-UNet comparison disabled")

    if args.image_path:
        evaluate_single_image(args.image_path, args, cwin_model, swin_model, device)

    for dataset_name in args.datasets:
        evaluate_dataset(dataset_name.lower(), args, cwin_model, swin_model, device)

    print("\nDone. Comparison figures were saved successfully.")


if __name__ == "__main__":
    main()
