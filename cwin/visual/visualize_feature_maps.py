#!/usr/bin/env python3
"""
Visualize feature map changes across major network layers.

This script:
1) Loads a model checkpoint.
2) Loads a configurable number of images from dataset via dataloader.
3) Runs forward pass.
4) Extracts intermediate feature tensors produced by the architecture.
5) Saves visualization figures for each sample.
"""

import argparse
import os
import random
import re
import sys
from collections import OrderedDict

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import torch
from tqdm import tqdm

# Add paths (prioritize repository root over site-packages)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(1, SCRIPT_DIR)

from datasets import datasets_dict, get_dataloder
from cwin import genotypes
from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7


def str2bool(v):
    if isinstance(v, bool):
        return v
    val = v.lower()
    if val in ("yes", "true", "t", "1", "y"):
        return True
    if val in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def load_model(checkpoint_path, genotype_name, args):
    """Load model and checkpoint weights."""
    print("\n" + "=" * 80)
    print(f"Loading model from: {checkpoint_path}")
    print("=" * 80)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if "genotype" in checkpoint:
        genotype = checkpoint["genotype"]
        print("Genotype: loaded from checkpoint")
    else:
        print(f"Genotype: {genotype_name} (from args)")
        try:
            genotype = eval(f"genotypes.{genotype_name}")
        except AttributeError as exc:
            raise ValueError(f"Genotype '{genotype_name}' not found in genotypes.py") from exc

    if "layer7" in args.model:
        layers = 7
    elif "layer9" in args.model:
        layers = 9
    else:
        layers = args.layers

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
    )

    state_dict = checkpoint["state_dict"]
    first_key = list(state_dict.keys())[0]
    if first_key.startswith("module."):
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            new_state_dict[k[7:]] = v
        state_dict = new_state_dict

    model.load_state_dict(state_dict)
    model.eval()

    print("Model loaded successfully")
    print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    return model


def denormalize_image(img_chw):
    """Convert CHW normalized tensor image to displayable HWC image."""
    mean = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(3, 1, 1)
    img = img_chw * std + mean
    img = np.clip(img, 0.0, 1.0)
    return np.transpose(img, (1, 2, 0))


def reduce_feature_map(feature_3d, reduce_mode="mean", channel_index=0):
    """Reduce CxHxW feature tensor into a 2D map for visualization."""
    if feature_3d.ndim != 3:
        raise ValueError(f"Expected 3D feature map (C,H,W), got shape: {feature_3d.shape}")

    if reduce_mode == "mean":
        fmap = feature_3d.mean(axis=0)
    elif reduce_mode == "max":
        fmap = feature_3d.max(axis=0)
    elif reduce_mode == "abs_mean":
        fmap = np.abs(feature_3d).mean(axis=0)
    elif reduce_mode == "channel":
        c = max(0, min(channel_index, feature_3d.shape[0] - 1))
        fmap = feature_3d[c]
    else:
        raise ValueError(f"Unsupported reduce_mode: {reduce_mode}")

    return fmap


def feature_tensor_names(model):
    """Ordered list of major intermediate tensors stored by model.forward."""
    names = [
        "stem0_f",
        "stem1_f",
        "cell_0",
        "cell_1_1_f",
        "cell_1",
        "cell_2_0_f",
        "cell_2_2_f",
        "cell_2",
        "cell_3_1_f",
        "cell_3_3_f",
        "cell_4_0_f",
        "cell_4_2_f",
        "cell_5_1_f",
        "cell_6_0_f",
        "output_2_0",
        "ouput_4_0",
        "ouput_6_0",
    ]
    return [n for n in names if hasattr(model, n)]


def collect_samples(dataloader, num_images, device):
    """Collect exactly num_images samples from dataloader."""
    images_all = []
    masks_all = []
    names_all = []

    pbar = tqdm(total=num_images, desc="Collecting images")
    with torch.no_grad():
        for images, masks, names in dataloader:
            bsz = images.size(0)
            for i in range(bsz):
                if len(images_all) >= num_images:
                    break
                images_all.append(images[i].to(device))
                masks_all.append(masks[i].to(device))
                names_all.append(str(names[i]))
                pbar.update(1)
            if len(images_all) >= num_images:
                break
    pbar.close()

    if len(images_all) == 0:
        raise RuntimeError("No sample found in dataloader.")

    if len(images_all) < num_images:
        print(f"Warning: dataset has only {len(images_all)} samples for requested split.")

    return images_all, masks_all, names_all


def run_and_collect_features(model, image_bchw):
    """Run forward pass and return intermediate features + prediction for one sample."""
    with torch.no_grad():
        output = model(image_bchw)

    pred = None
    pred_tensor = None
    if isinstance(output, torch.Tensor):
        pred_tensor = output
    elif isinstance(output, (list, tuple)):
        for item in output:
            if isinstance(item, torch.Tensor):
                pred_tensor = item
                break
    elif isinstance(output, dict):
        for key in ("pred", "logits", "out", "output"):
            if key in output and isinstance(output[key], torch.Tensor):
                pred_tensor = output[key]
                break
        if pred_tensor is None:
            for item in output.values():
                if isinstance(item, torch.Tensor):
                    pred_tensor = item
                    break

    if isinstance(pred_tensor, torch.Tensor):
        pred_tensor = pred_tensor.detach().cpu()
        if pred_tensor.ndim == 4:
            if pred_tensor.shape[1] == 1:
                pred = torch.sigmoid(pred_tensor[:, 0]).numpy()
            else:
                pred = torch.argmax(pred_tensor, dim=1).numpy().astype(np.float32)
        elif pred_tensor.ndim == 3:
            pred = pred_tensor.numpy()

    feats = OrderedDict()
    for name in feature_tensor_names(model):
        tensor = getattr(model, name)
        if isinstance(tensor, torch.Tensor):
            feats[name] = tensor.detach().cpu()
    return feats, pred


def sanitize_filename(name):
    """Make a string safe for use in file/folder names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "sample"


def _flow_layout():
    """Return architecture node positions (x, y in [0,1]) by layer/scale."""
    return {
        # layer 0
        "stem0_f": (0.08, 0.86),
        "stem1_f": (0.16, 0.72),
        # layer 1
        "cell_0": (0.28, 0.72),
        "cell_1_1_f": (0.28, 0.56),
        # layer 2
        "cell_2_0_f": (0.40, 0.72),
        "cell_1": (0.40, 0.56),
        "cell_2_2_f": (0.40, 0.40),
        # layer 3
        "cell_3_1_f": (0.52, 0.56),
        "cell_2": (0.52, 0.40),
        # layer 4
        "cell_4_0_f": (0.64, 0.72),
        "cell_4_2_f": (0.64, 0.56),
        "cell_3_3_f": (0.64, 0.40),
        # layer 5
        "cell_5_1_f": (0.76, 0.56),
        # layer 6
        "cell_6_0_f": (0.88, 0.72),
        # side outputs (upsampled to full resolution)
        "output_2_0": (0.44, 0.86),
        "ouput_4_0": (0.68, 0.86),
        "ouput_6_0": (0.94, 0.86),
    }


def _flow_edges():
    """Directed edges following the exact forward definitions in the model."""
    return [
        # stem
        ("stem0_f", "stem1_f", "main"),
        # transformer-style encoder->decoder skips (enabled depending on genotype)
        ("stem1_f", "cell_6_0_f", "transformer"),
        ("cell_1_1_f", "cell_5_1_f", "transformer"),
        ("cell_2_2_f", "cell_4_2_f", "transformer"),
        # layer 1
        ("stem1_f", "cell_0", "main"),
        ("stem1_f", "cell_1_1_f", "main"),
        # layer 2
        ("cell_1_1_f", "cell_1", "main"),
        ("stem1_f", "cell_2_0_f", "main"),
        ("cell_1_1_f", "cell_2_0_f", "main"),
        ("cell_1_1_f", "cell_2_2_f", "main"),
        # layer 3
        ("cell_2_2_f", "cell_2", "main"),
        ("cell_1_1_f", "cell_3_1_f", "main"),
        ("cell_2_0_f", "cell_3_1_f", "main"),
        ("cell_2_2_f", "cell_3_1_f", "main"),
        ("cell_2_2_f", "cell_3_3_f", "main"),
        # layer 4
        ("stem1_f", "cell_4_0_f", "main"),
        ("cell_2_0_f", "cell_4_0_f", "main"),
        ("cell_3_1_f", "cell_4_0_f", "main"),
        ("cell_2_2_f", "cell_4_2_f", "main"),
        ("cell_3_1_f", "cell_4_2_f", "main"),
        ("cell_3_3_f", "cell_4_2_f", "main"),
        # layer 5
        ("cell_3_1_f", "cell_5_1_f", "main"),
        ("cell_4_0_f", "cell_5_1_f", "main"),
        ("cell_1_1_f", "cell_5_1_f", "main"),
        ("cell_4_2_f", "cell_5_1_f", "main"),
        # layer 6
        ("cell_2_0_f", "cell_6_0_f", "main"),
        ("cell_4_0_f", "cell_6_0_f", "main"),
        ("cell_5_1_f", "cell_6_0_f", "main"),
        # deep-supervision outputs
        ("cell_2_0_f", "output_2_0", "output"),
        ("cell_4_0_f", "ouput_4_0", "output"),
        ("cell_6_0_f", "ouput_6_0", "output"),
    ]


def save_feature_flow_overview(feature_dict, sample_name, sample_dir, args):
    """Save one architecture graph image (names + arrows, no feature thumbnails)."""
    layout = _flow_layout()
    available = [name for name in layout if name in feature_dict]
    if not available:
        return None

    fig, ax = plt.subplots(1, 1, figsize=(18, 9))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title(f"Architecture Overview (Code-Defined Forward) | sample={sample_name}", fontsize=14, pad=10)

    # Scale and layer guides to mimic architecture diagrams.
    layer_x = [0.08, 0.16, 0.28, 0.40, 0.52, 0.64, 0.76, 0.88, 0.94]
    for i, x in enumerate(layer_x[:8]):
        ax.text(x, 0.95, str(i), ha="center", va="center", fontsize=10, color="#2f2f2f")
    ax.text(0.97, 0.95, "Layer", ha="right", va="center", fontsize=10, color="#2f2f2f")

    scale_rows = [
        (0.86, "1"),
        (0.72, "1/2"),
        (0.56, "1/4"),
        (0.40, "1/8"),
    ]
    ax.text(0.02, 0.90, "Scale", ha="left", va="center", fontsize=10, color="#2f2f2f")
    for y, label in scale_rows:
        ax.plot([0.06, 0.95], [y, y], color="#d9d9d9", linewidth=0.8, zorder=0)
        ax.text(0.025, y, label, ha="left", va="center", fontsize=9, color="#444444")

    node_w = 0.09
    node_h = 0.055

    # Bundle edges with slight offsets/curvatures so lines at the same scale do not overlap.
    edge_group_count = {}
    y_offsets = [0.0, 0.012, -0.012, 0.022, -0.022, 0.030, -0.030]

    for src, dst, edge_type in _flow_edges():
        if src not in layout or dst not in layout:
            continue
        if src not in feature_dict or dst not in feature_dict:
            continue

        x1, y1 = layout[src]
        x2, y2 = layout[dst]

        group_key = (edge_type, round(y1, 3), round(y2, 3))
        idx = edge_group_count.get(group_key, 0)
        edge_group_count[group_key] = idx + 1

        y_off = y_offsets[idx % len(y_offsets)]
        start = (x1 + node_w / 2, y1 + y_off * 0.6)
        end = (x2 - node_w / 2, y2 + y_off)

        delta_y = y2 - y1

        if edge_type == "transformer":
            color = "#ff7f0e"
            style = "--"
            rad = 0.10 if (idx % 2 == 0) else -0.10
            alpha = 0.95
            width = 1.4
        elif edge_type == "output":
            color = "#111111"
            style = "-"
            rad = 0.06 if (idx % 2 == 0) else -0.06
            alpha = 0.9
            width = 1.3
        else:
            if delta_y < -0.01:
                # Encoder/downward flow
                color = "#1f77b4"
            elif delta_y > 0.01:
                # Decoder/upward flow
                color = "#d6278b"
            else:
                # Same-scale lateral links
                color = "#2ca02c"
            style = "-"
            if abs(delta_y) <= 0.01:
                rad = 0.12 if (idx % 2 == 0) else -0.12
            else:
                rad = 0.03 if (idx % 2 == 0) else -0.03
            alpha = 0.85
            width = 1.2

        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=12,
            linewidth=width,
            color=color,
            alpha=alpha,
            linestyle=style,
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
        ax.add_patch(arrow)

    for name in available:
        x, y = layout[name]
        is_output = name in {"output_2_0", "ouput_4_0", "ouput_6_0"}
        face = "#f0f7ff" if not is_output else "#fff4e8"
        edge = "#2f2f2f" if not is_output else "#a95a00"
        rect = Rectangle(
            (x - node_w / 2, y - node_h / 2),
            node_w,
            node_h,
            linewidth=1.1,
            edgecolor=edge,
            facecolor=face,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            x,
            y,
            name,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#222222",
            zorder=3,
        )

    ax.text(0.70, 0.11, "Blue: encoder/down flow", fontsize=9, color="#1f77b4")
    ax.text(0.70, 0.08, "Pink: decoder/up flow", fontsize=9, color="#d6278b")
    ax.text(0.70, 0.05, "Green: same-scale links", fontsize=9, color="#2ca02c")
    ax.text(0.70, 0.02, "Orange dashed: transformer | Black: deep-supervision", fontsize=9, color="#222222")

    out_path = os.path.join(sample_dir, "99_feature_flow_overview.png")
    plt.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_feature_images(image_tensor, mask_tensor, pred_map, feature_dict, sample_name, sample_dir, args):
    """Save input, mask, prediction, and each feature map as separate image files."""
    image_np = image_tensor.detach().cpu().numpy()
    mask_np = mask_tensor.detach().cpu().numpy()

    if image_np.ndim == 3:
        image_vis = denormalize_image(image_np)
    else:
        raise ValueError(f"Unexpected image shape: {image_np.shape}")

    if mask_np.ndim == 3 and mask_np.shape[0] == 1:
        mask_vis = mask_np[0]
    elif mask_np.ndim == 2:
        mask_vis = mask_np
    else:
        mask_vis = mask_np.squeeze()

    os.makedirs(sample_dir, exist_ok=True)

    # Save input image
    input_path = os.path.join(sample_dir, "00_input.png")
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(image_vis)
    ax.set_title(f"Input | sample={sample_name}", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(input_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # Save mask image
    mask_path = os.path.join(sample_dir, "01_mask.png")
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(mask_vis, cmap="gray")
    ax.set_title(f"Mask | sample={sample_name}", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(mask_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # Save prediction image
    saved_count = 2
    if pred_map is not None and len(pred_map) > 0:
        pred_vis = pred_map[0]
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(pred_vis, cmap="gray")
        ax.set_title(f"Prediction | sample={sample_name}", fontsize=11)
        ax.axis("off")
        plt.tight_layout()
        pred_path = os.path.join(sample_dir, "02_prediction.png")
        plt.savefig(pred_path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        saved_count = 3

    for feat_name, feat in feature_dict.items():
        feat_np = feat[0].numpy()  # first sample in batch
        if feat_np.ndim != 3:
            continue

        fmap = reduce_feature_map(
            feat_np,
            reduce_mode=args.reduce_mode,
            channel_index=args.channel_index,
        )

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        im = ax.imshow(fmap, cmap=args.cmap)
        ax.set_title(f"{feat_name} | C={feat_np.shape[0]}", fontsize=9)
        ax.axis("off")

        if args.show_colorbar:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        safe_feat_name = sanitize_filename(feat_name)
        feat_path = os.path.join(sample_dir, f"{saved_count:02d}_{safe_feat_name}.png")
        plt.tight_layout()
        plt.savefig(feat_path, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        saved_count += 1

    overview_path = save_feature_flow_overview(feature_dict, sample_name, sample_dir, args)
    if overview_path is not None:
        saved_count += 1

    return saved_count


def main(args):
    if args.seed is None:
        seed = random.randint(0, 999999)
        print(f"Using random seed: {seed}")
    else:
        seed = args.seed
        print(f"Using fixed seed: {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    use_cuda = torch.cuda.is_available() and args.gpus > 0
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")

    if not use_cuda:
        print("Warning: this architecture has internal '.cuda()' calls in transformer masks.")
        print("For full compatibility, run on CUDA if transformer connections are active.")

    model = load_model(args.checkpoint, args.genotype_name, args).to(device)

    if args.split == "test":
        try:
            dataloader = get_dataloder(args, split_flag="test")
        except Exception:
            print("Warning: test split not found, fallback to valid")
            dataloader = get_dataloder(args, split_flag="valid")
    else:
        dataloader = get_dataloder(args, split_flag=args.split)

    print(f"Loaded dataset split='{args.split}' with {len(dataloader.dataset)} samples")

    images, masks, names = collect_samples(dataloader, args.num_images, device)

    os.makedirs(args.save_dir, exist_ok=True)

    sample_root_dir = os.path.join(args.save_dir, "sample")
    os.makedirs(sample_root_dir, exist_ok=True)

    for idx in range(len(images)):
        image = images[idx].unsqueeze(0)
        mask = masks[idx]
        sample_name = names[idx]

        features, pred_map = run_and_collect_features(model, image)

        safe_sample_name = sanitize_filename(sample_name)
        sample_dir = os.path.join(sample_root_dir, f"sample_{idx:03d}_{safe_sample_name}")
        count = save_feature_images(images[idx], mask, pred_map, features, sample_name, sample_dir, args)
        print(f"Saved {count} images to: {sample_dir}")

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize feature maps across model layers")

    # Model
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pth.tar)")
    parser.add_argument("--genotype_name", type=str, default="cvc_swin", help="Genotype name")
    parser.add_argument("--model", type=str, default="layer7_cwin", help="Model architecture name")

    # Dataset
    parser.add_argument("--dataset", type=str, default="cvc", choices=sorted(datasets_dict.keys()))
    parser.add_argument("--split", type=str, default="valid", choices=["train", "valid", "test"])
    parser.add_argument("--base_size", type=int, default=256)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--val_batch", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)

    # Model config
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--init_channels", type=int, default=16)
    parser.add_argument("--nclass", type=int, default=1)
    parser.add_argument("--middle_nodes", type=int, default=4)
    parser.add_argument("--layers", type=int, default=7)
    parser.add_argument("--dropout_prob", type=float, default=0.2)
    parser.add_argument("--use_sharing", type=str2bool, default=True)
    parser.add_argument("--double_down_channel", type=str2bool, default=True)
    parser.add_argument("--aux", type=str2bool, default=False)

    # Visualization
    parser.add_argument("--num_images", type=int, default=4, help="Number of images to visualize")
    parser.add_argument("--save_dir", type=str, default="feature_map_visualizations", help="Output folder")
    parser.add_argument("--reduce_mode", type=str, default="mean", choices=["mean", "max", "abs_mean", "channel"])
    parser.add_argument("--channel_index", type=int, default=0, help="Used when reduce_mode=channel")
    parser.add_argument("--grid_cols", type=int, default=4, help="Columns in subplot grid")
    parser.add_argument("--cmap", type=str, default="viridis", help="Colormap for feature maps")
    parser.add_argument("--show_colorbar", type=str2bool, default=False)
    parser.add_argument("--dpi", type=int, default=150)

    # Runtime
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpus", type=int, default=1)

    args = parser.parse_args()
    main(args)
