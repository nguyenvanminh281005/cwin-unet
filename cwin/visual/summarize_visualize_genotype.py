#!/usr/bin/env python3
"""Load a genotype/model, summarize it, and visualize architecture graph."""

import argparse
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import torch

# Add paths (prioritize repository root over site-packages)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(1, SCRIPT_DIR)

from cwin import genotypes
from cwin.nas_hybrid_cnn_trans import BuildSinglePthPrune_l7


def str2bool(v):
    if isinstance(v, bool):
        return v
    val = str(v).lower()
    if val in ("yes", "true", "t", "1", "y"):
        return True
    if val in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def count_parameters(module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def format_param_count(value):
    if value >= 1_000_000:
        return f"{value:,} ({value / 1_000_000:.2f}M)"
    if value >= 1_000:
        return f"{value:,} ({value / 1_000:.2f}K)"
    return f"{value:,}"


def summarize_genotype(genotype_name, genotype):
    lines = []
    lines.append(f"Genotype name: {genotype_name}")
    lines.append(f"Transformer info: {genotype.get_transformer_info()}")
    lines.append("")

    lines.append("normal_down ops:")
    for idx, (op_name, src_idx) in enumerate(genotype.normal_down):
        lines.append(f"  {idx:02d}. op={op_name:20s} from_state={src_idx}")

    lines.append("")
    lines.append("normal_normal ops:")
    for idx, (op_name, src_idx) in enumerate(genotype.normal_normal):
        lines.append(f"  {idx:02d}. op={op_name:20s} from_state={src_idx}")

    lines.append("")
    lines.append("normal_up ops:")
    for idx, (op_name, src_idx) in enumerate(genotype.normal_up):
        lines.append(f"  {idx:02d}. op={op_name:20s} from_state={src_idx}")

    lines.append("")
    lines.append(f"normal_down_concat  : {list(genotype.normal_down_concat)}")
    lines.append(f"normal_normal_concat: {list(genotype.normal_normal_concat)}")
    lines.append(f"normal_up_concat    : {list(genotype.normal_up_concat)}")

    return "\n".join(lines)


def summarize_model(model):
    total, trainable = count_parameters(model)
    lines = []
    lines.append("Model summary")
    lines.append("=" * 80)
    lines.append(f"Model class: {model.__class__.__name__}")
    lines.append(f"Total params    : {format_param_count(total)}")
    lines.append(f"Trainable params: {format_param_count(trainable)}")
    lines.append("")

    lines.append("Top-level modules (parameter counts):")
    lines.append("-" * 80)
    for name, child in model.named_children():
        child_total, child_trainable = count_parameters(child)
        if child_total == 0:
            continue
        lines.append(
            f"{name:28s} total={format_param_count(child_total):>18s} "
            f"trainable={format_param_count(child_trainable):>18s}"
        )

    lines.append("")
    lines.append("Forward outputs:")
    lines.append("- output_2_0: shallow supervision head")
    lines.append("- ouput_4_0 : middle supervision head")
    lines.append("- ouput_6_0 : deepest/final head")

    return "\n".join(lines)


def _flow_layout():
    """Node positions (x, y in [0,1]) matching model forward graph."""
    return {
        "stem0_f": (0.08, 0.86),
        "stem1_f": (0.16, 0.72),
        "cell_0": (0.28, 0.72),
        "cell_1_1_f": (0.28, 0.56),
        "cell_2_0_f": (0.40, 0.72),
        "cell_1": (0.40, 0.56),
        "cell_2_2_f": (0.40, 0.40),
        "cell_3_1_f": (0.52, 0.56),
        "cell_2": (0.52, 0.40),
        "cell_4_0_f": (0.64, 0.72),
        "cell_4_2_f": (0.64, 0.56),
        "cell_3_3_f": (0.64, 0.40),
        "cell_5_1_f": (0.76, 0.56),
        "cell_6_0_f": (0.88, 0.72),
        "output_2_0": (0.44, 0.86),
        "ouput_4_0": (0.68, 0.86),
        "ouput_6_0": (0.94, 0.86),
    }


def _flow_edges_main():
    """Exact main dataflow edges from BuildSinglePthPrune_l7.forward."""
    return [
        ("stem0_f", "stem1_f"),
        ("stem1_f", "cell_0"),
        ("cell_1_1_f", "cell_1"),
        ("cell_2_2_f", "cell_2"),
        ("stem1_f", "cell_1_1_f"),
        ("stem1_f", "cell_2_0_f"),
        ("cell_1_1_f", "cell_2_0_f"),
        ("cell_1_1_f", "cell_2_2_f"),
        ("cell_1_1_f", "cell_3_1_f"),
        ("cell_2_0_f", "cell_3_1_f"),
        ("cell_2_2_f", "cell_3_1_f"),
        ("cell_2_2_f", "cell_3_3_f"),
        ("stem1_f", "cell_4_0_f"),
        ("cell_2_0_f", "cell_4_0_f"),
        ("cell_3_1_f", "cell_4_0_f"),
        ("cell_2_2_f", "cell_4_2_f"),
        ("cell_3_1_f", "cell_4_2_f"),
        ("cell_3_3_f", "cell_4_2_f"),
        ("cell_3_1_f", "cell_5_1_f"),
        ("cell_4_0_f", "cell_5_1_f"),
        ("cell_1_1_f", "cell_5_1_f"),
        ("cell_4_2_f", "cell_5_1_f"),
        ("cell_2_0_f", "cell_6_0_f"),
        ("cell_4_0_f", "cell_6_0_f"),
        ("cell_5_1_f", "cell_6_0_f"),
        ("cell_2_0_f", "output_2_0"),
        ("cell_4_0_f", "ouput_4_0"),
        ("cell_6_0_f", "ouput_6_0"),
    ]


def _flow_edges_transformer(active_connections):
    idx_to_edge = {
        0: ("stem1_f", "cell_6_0_f"),
        1: ("cell_1_1_f", "cell_5_1_f"),
        2: ("cell_2_2_f", "cell_4_2_f"),
    }
    return [idx_to_edge[idx] for idx in active_connections if idx in idx_to_edge]


def visualize_architecture(genotype_name, genotype, save_path):
    layout = _flow_layout()
    fig, ax = plt.subplots(1, 1, figsize=(18, 9))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title(f"Architecture Graph | genotype={genotype_name}", fontsize=14, pad=10)

    # Layer labels
    layer_x = [0.08, 0.16, 0.28, 0.40, 0.52, 0.64, 0.76, 0.88]
    for i, x in enumerate(layer_x):
        ax.text(x, 0.95, str(i), ha="center", va="center", fontsize=10, color="#2f2f2f")
    ax.text(0.98, 0.95, "Layer", ha="right", va="center", fontsize=10, color="#2f2f2f")

    # Scale guides
    scale_rows = [(0.86, "1"), (0.72, "1/2"), (0.56, "1/4"), (0.40, "1/8")]
    ax.text(0.02, 0.90, "Scale", ha="left", va="center", fontsize=10, color="#2f2f2f")
    for y, label in scale_rows:
        ax.plot([0.06, 0.95], [y, y], color="#d9d9d9", linewidth=0.8, zorder=0)
        ax.text(0.025, y, label, ha="left", va="center", fontsize=9, color="#444444")

    node_w = 0.09
    node_h = 0.055

    # Main edges
    for src, dst in _flow_edges_main():
        x1, y1 = layout[src]
        x2, y2 = layout[dst]
        arrow = FancyArrowPatch(
            (x1 + node_w / 2, y1),
            (x2 - node_w / 2, y2),
            arrowstyle="->",
            mutation_scale=12,
            linewidth=1.2,
            color="#1f77b4",
            alpha=0.85,
            connectionstyle="arc3,rad=0.0",
            zorder=1,
        )
        ax.add_patch(arrow)

    # Transformer edges (enabled in genotype)
    active_connections = getattr(genotype, "transformer_connections", [])
    for src, dst in _flow_edges_transformer(active_connections):
        x1, y1 = layout[src]
        x2, y2 = layout[dst]
        arrow = FancyArrowPatch(
            (x1 + node_w / 2, y1),
            (x2 - node_w / 2, y2),
            arrowstyle="->",
            mutation_scale=12,
            linewidth=1.5,
            color="#ff7f0e",
            alpha=0.95,
            linestyle="--",
            connectionstyle="arc3,rad=0.08",
            zorder=2,
        )
        ax.add_patch(arrow)

    # Nodes
    output_nodes = {"output_2_0", "ouput_4_0", "ouput_6_0"}
    for name, (x, y) in layout.items():
        is_output = name in output_nodes
        face = "#f0f7ff" if not is_output else "#fff4e8"
        edge = "#2f2f2f" if not is_output else "#a95a00"
        rect = Rectangle(
            (x - node_w / 2, y - node_h / 2),
            node_w,
            node_h,
            linewidth=1.1,
            edgecolor=edge,
            facecolor=face,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x, y, name, ha="center", va="center", fontsize=8.5, color="#222222", zorder=4)

    # Legend text
    trans_text = f"Active transformer connections: {list(active_connections)}"
    ax.text(0.66, 0.10, "Blue: main dataflow", fontsize=9, color="#1f77b4")
    ax.text(0.66, 0.07, "Orange dashed: transformer links", fontsize=9, color="#ff7f0e")
    ax.text(0.66, 0.04, trans_text, fontsize=9, color="#333333")

    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_model_from_genotype(genotype, args):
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
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load genotype, summarize model, and visualize architecture graph"
    )
    parser.add_argument("--genotype_name", type=str, default="cvc_swin", help="Genotype name in cwin/genotypes.py")
    parser.add_argument("--save_dir", type=str, default="architecture_reports", help="Folder to save outputs")

    # Model config defaults (align with training scripts)
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--init_channels", type=int, default=16)
    parser.add_argument("--nclass", type=int, default=1)
    parser.add_argument("--middle_nodes", type=int, default=4)
    parser.add_argument("--layers", type=int, default=7)
    parser.add_argument("--dropout_prob", type=float, default=0.2)
    parser.add_argument("--use_sharing", type=str2bool, default=True)
    parser.add_argument("--double_down_channel", type=str2bool, default=True)
    parser.add_argument("--aux", type=str2bool, default=False)

    return parser.parse_args()


def main():
    args = parse_args()

    if not hasattr(genotypes, args.genotype_name):
        raise ValueError(f"Genotype '{args.genotype_name}' not found in cwin/genotypes.py")

    genotype = getattr(genotypes, args.genotype_name)
    model = build_model_from_genotype(genotype, args)

    os.makedirs(args.save_dir, exist_ok=True)

    summary_path = os.path.join(args.save_dir, f"{args.genotype_name}_summary.txt")
    fig_path = os.path.join(args.save_dir, f"{args.genotype_name}_architecture.png")

    summary_text = []
    summary_text.append(summarize_genotype(args.genotype_name, genotype))
    summary_text.append("\n" + "=" * 80 + "\n")
    summary_text.append(summarize_model(model))

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_text) + "\n")

    visualize_architecture(args.genotype_name, genotype, fig_path)

    print("Done.")
    print(f"Summary saved to: {summary_path}")
    print(f"Architecture figure saved to: {fig_path}")


if __name__ == "__main__":
    main()
