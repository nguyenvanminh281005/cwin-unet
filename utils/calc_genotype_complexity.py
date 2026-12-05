#!/usr/bin/env python3
import os
import sys
import argparse

import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
HCT_NET_DIR = os.path.join(PROJECT_ROOT, 'cwin')

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, HCT_NET_DIR)

import genotypes
from nas_hybrid_cnn_trans import BuildSinglePthPrune_l7
from count_flops import get_model_complexity_info


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ('true', '1', 'yes', 'y', 't'):
        return True
    if value in ('false', '0', 'no', 'n', 'f'):
        return False
    raise argparse.ArgumentTypeError(f'Invalid boolean value: {value}')


def resolve_layers(model_name, layers_default):
    model_name = (model_name or '').lower()
    if 'layer7' in model_name:
        return 7
    if 'layer9' in model_name:
        return 9
    return layers_default


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compute FLOPs and Params for a genotype in CWIN-UNET. Transformer metadata is read from genotypes.py.'
    )

    parser.add_argument('--genotype_name', type=str, required=True,
                        help='Name of genotype variable in hct_net/genotypes.py')
    parser.add_argument('--model', type=str, default='layer7_double_deep',
                        help='Model name hint to infer layers (contains layer7/layer9). This is not stored in Genotype.')
    parser.add_argument('--layers', type=int, default=7,
                        help='Fallback layer count if --model does not contain layer7/layer9. This is not stored in Genotype.')

    parser.add_argument('--in_channels', type=int, default=3,
                        help='Input channels')
    parser.add_argument('--init_channels', type=int, default=16,
                        help='Initial channels')
    parser.add_argument('--nclass', type=int, default=1,
                        help='Number of output classes')
    parser.add_argument('--middle_nodes', type=int, default=4,
                        help='Meta node number')
    parser.add_argument('--dropout_prob', type=float, default=0.2,
                        help='Dropout probability')
    parser.add_argument('--crop_size', type=int, default=256,
                        help='Input H=W for FLOPs calculation')

    parser.add_argument('--use_sharing', type=str2bool, default=True,
                        help='Use sharing in model (true/false)')
    parser.add_argument('--double_down_channel', type=str2bool, default=True,
                        help='Double down channels (true/false)')
    parser.add_argument('--aux', type=str2bool, default=False,
                        help='Enable aux branch (true/false)')

    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                        help='Device for profiling')

    return parser.parse_args()


def main():
    args = parse_args()

    if not hasattr(genotypes, args.genotype_name):
        raise ValueError(f"Genotype '{args.genotype_name}' not found in hct_net/genotypes.py")

    genotype = getattr(genotypes, args.genotype_name)

    layers = resolve_layers(args.model, args.layers)

    # Transformer metadata is part of the Genotype definition. Keep this script
    # aligned with genotypes.py instead of requiring the same values on CLI.
    transformer_type = getattr(genotype, 'transformer_type', 'deformable')
    window_size = getattr(genotype, 'window_size', 7)
    num_encoder_layers = getattr(genotype, 'num_encoder_layers', 6)
    transformer_configs = getattr(genotype, 'transformer_configs', {}) or {}

    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print('=' * 80)
    print(f"Genotype: {args.genotype_name}")
    print(f"Layers: {layers}")
    print(f"Transformer type: {transformer_type}")
    print(f"Window size: {window_size}")
    print(f"Encoder layers: {num_encoder_layers}")
    if hasattr(genotype, 'transformer_connections'):
        print(f"Transformer connections: {getattr(genotype, 'transformer_connections')}")
    if transformer_configs:
        print(f"Transformer configs: {transformer_configs}")
    print(f"Device: {device}")
    print('=' * 80)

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
    ).to(device)
    model.eval()

    _, params_str = get_model_complexity_info(
        model,
        (args.in_channels, args.crop_size, args.crop_size),
        print_per_layer_stat=False,
        as_strings=True,
    )

    flops_raw, params_raw = get_model_complexity_info(
        model,
        (args.in_channels, args.crop_size, args.crop_size),
        print_per_layer_stat=False,
        as_strings=False,
    )

    flops_gflops = flops_raw / 1e9

    print('Results:')
    print(f"  Input size: ({args.in_channels}, {args.crop_size}, {args.crop_size})")
    print(f"  FLOPs: {flops_gflops:.2f} GFLOPs")
    print(f"  Params: {params_str}")
    print(f"  FLOPs (raw): {flops_raw:,.0f}")
    print(f"  Params (raw): {params_raw:,}")


if __name__ == '__main__':
    main()
