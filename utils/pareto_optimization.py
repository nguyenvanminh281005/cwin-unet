"""
Architecture complexity lookup table (FLOPs / Params) used by the NSGA-II search.
"""

import math
import torch


# ========================================================================================
# LOOKUP TABLE (LUT) FOR DISCRETE ARCHITECTURE COMPLEXITY (FLOPs / Params objectives)
# ========================================================================================

def calculate_connection_complexity(config, in_c, h, w, num_encoder_layers=4,
                                    window_size=7, transformer_type='swin'):
    """
    Calculate exact FLOPs (GMac) and Params (M) for a specific transformer connection
    at its real spatial resolution (h x w) and input channel count.
    
    Accounts for:
    - Feature map size shrinking at deeper layers (e.g. 128x128 -> 64x64 -> 32x32)
    - Channel dimension at that stage (e.g. 64 -> 128 -> 256)
    - 1x1 input and output projection convolutions
    - Swin window attention vs Deformable attention
    """
    d_model = config['d_model']
    d_ff = config['d_ff']
    n_head = config['n_head']
    seq_len = h * w

    # 1. Input and Output Projections (1x1 convs)
    # in_proj: in_c -> d_model, out_proj: d_model -> in_c
    in_proj_flops = in_c * d_model * seq_len
    out_proj_flops = d_model * in_c * seq_len
    in_proj_params = in_c * d_model
    out_proj_params = d_model * in_c

    # 2. Transformer Block
    if transformer_type in ('swin', 'both'):
        M = window_size
        N_w = math.ceil(h / M) * math.ceil(w / M)
        qkv = 3 * d_model * d_model * seq_len
        attn = 2 * (M * M) ** 2 * d_model * N_w
        proj = d_model * d_model * seq_len
        ffn = 2 * d_model * d_ff * seq_len
        block_flops = (qkv + attn + proj + ffn) * num_encoder_layers
        block_params = (4 * d_model * d_model + 2 * d_model * d_ff) * num_encoder_layers
    else:  # deformable
        n_points = 4
        q_proj = d_model * d_model * seq_len
        offsets = 2 * d_model * (n_head * n_points * 3) * seq_len
        v_proj = d_model * d_model * seq_len
        out_p = d_model * d_model * seq_len
        agg = 2 * (n_head * n_points * (d_model // n_head)) * seq_len
        ffn = 2 * d_model * d_ff * seq_len
        block_flops = (q_proj + offsets + v_proj + out_p + agg + ffn) * num_encoder_layers
        block_params = (4 * d_model * d_model + 2 * d_model * d_ff + d_model * n_head * 12) * num_encoder_layers

    total_flops_g = (in_proj_flops + out_proj_flops + block_flops) / 1e9
    total_params_m = (in_proj_params + out_proj_params + block_params) / 1e6
    return total_flops_g, total_params_m


class ArchitectureComplexityLUT:
    """
    Lookup Table (LUT) giving the FLOPs / Params objectives of NSGA-II.
    - Precomputed FLOPs and Params per stage and candidate operator.
    - True resolution scaling across stages:
        Connection 0 (128x128): largest resolution, highest FLOPs
        Connection 1 (64x64):   1/4 tokens of connection 0
        Connection 2 (32x32):   1/16 tokens of connection 0
    """
    def __init__(self, crop_size=256, init_channel=16, meta_node_num=4, layers=7,
                 num_encoder_layers=4, window_size=7, transformer_type='swin'):
        self.crop_size = crop_size
        self.init_channel = init_channel
        self.meta_node_num = meta_node_num
        self.layers = layers
        self.num_connections = (layers - 1) // 2
        self.num_encoder_layers = num_encoder_layers
        self.window_size = window_size
        self.transformer_type = transformer_type

        # Fetch model transformer configs (4 configurations)
        from cwin.nas_model.hybrid_cnn_trans import TRANSFORMER_CONFIG_CHOICES as MODEL_CONFIGS
        self.configs = MODEL_CONFIGS

        # Build Transformer LUT: [num_connections, num_configs]
        self.trans_flops = torch.zeros(self.num_connections, len(self.configs))
        self.trans_params = torch.zeros(self.num_connections, len(self.configs))

        for i in range(self.num_connections):
            h = crop_size // (2 ** (i + 1))
            w = h
            in_c = init_channel * meta_node_num * (2 ** i)
            for k, cfg in enumerate(self.configs):
                fg, pm = calculate_connection_complexity(
                    cfg, in_c, h, w,
                    num_encoder_layers=num_encoder_layers,
                    window_size=window_size,
                    transformer_type=transformer_type
                )
                self.trans_flops[i, k] = fg
                self.trans_params[i, k] = pm

        # Accurate profiled CNN operation costs (GMac and M params, base 64 channels)
        # Normal ops: CellPos (8 ops: none, identity, cweight, dil_conv, dep_conv, conv, mbconv, lfe_block)
        # Real profiled computational costs (non-parametric ops have 0 FLOPs/params)
        self.normal_flops = torch.tensor([0.0000, 0.0000, 0.0300, 0.1510, 0.0191, 0.1510, 0.0718, 0.1096])
        self.normal_params = torch.tensor([0.0000, 0.0000, 0.0050, 0.0369, 0.0047, 0.0369, 0.0175, 0.0268])

        # Down ops: CellLinkDownPos (6 ops: max_pool, down_cweight, down_dil_conv, down_dep_conv, down_conv, down_mbconv)
        self.down_flops = torch.tensor([0.0000, 0.0380, 0.0377, 0.0048, 0.0377, 0.0431])
        self.down_params = torch.tensor([0.0000, 0.0374, 0.0369, 0.0047, 0.0369, 0.0175])

        # Up ops: CellLinkUpPos (5 ops: up_cweight, up_dep_conv, up_conv, up_dil_conv, up_mbconv)
        self.up_flops = torch.tensor([0.1464, 0.0350, 0.1463, 0.1463, 0.0467])
        self.up_params = torch.tensor([0.0374, 0.0100, 0.0369, 0.0369, 0.0175])

        # Stem operations (fixed: 0.362 GMac, 0.019 M params)
        self.stem_flops = 0.362
        self.stem_params = 0.019

    def compute_discrete_cost(self, normal_ops=None, down_ops=None, up_ops=None,
                              trans_conns=None, trans_configs=None, individual=None, args=None):
        """
        Compute exact FLOPs (GMac) and Params (M) for a specific discrete architecture.
        Takes either an individual object or discrete operator index lists.
        Execution time: < 0.0001s.
        """
        if hasattr(normal_ops, 'normal_ops'):
            individual = normal_ops
            normal_ops = None
        if individual is not None:
            normal_ops = getattr(individual, 'normal_ops', normal_ops)
            down_ops = getattr(individual, 'down_ops', down_ops)
            up_ops = getattr(individual, 'up_ops', up_ops)
            trans_conns = getattr(individual, 'trans_conns', trans_conns)
            trans_configs = getattr(individual, 'trans_configs', trans_configs)

        # 1. Transformer cost
        trans_f = 0.0
        trans_p = 0.0
        if trans_conns is not None and not getattr(args, 'cnn_only', False):
            for i, is_on in enumerate(trans_conns):
                if is_on and i < self.num_connections:
                    cfg_idx = trans_configs[i] if trans_configs is not None and i < len(trans_configs) else 0
                    cfg_idx = min(max(0, cfg_idx), self.trans_flops.shape[1] - 1)
                    trans_f += self.trans_flops[i, cfg_idx].item()
                    trans_p += self.trans_params[i, cfg_idx].item()

        # 2. CNN cost
        cnn_cost_mult = float(getattr(args, 'cnn_cost_multiplier', 32.0)) if args is not None else 32.0

        if normal_ops is not None and len(normal_ops) > 0:
            norm_f = sum(self.normal_flops[op].item() for op in normal_ops) / len(normal_ops)
            norm_p = sum(self.normal_params[op].item() for op in normal_ops) / len(normal_ops)
        else:
            norm_f = 0.0
            norm_p = 0.0

        if down_ops is not None and len(down_ops) > 0:
            down_f = sum(self.down_flops[op].item() for op in down_ops) / len(down_ops)
            down_p = sum(self.down_params[op].item() for op in down_ops) / len(down_ops)
        else:
            down_f = 0.0
            down_p = 0.0

        if up_ops is not None and len(up_ops) > 0:
            up_f = sum(self.up_flops[op].item() for op in up_ops) / len(up_ops)
            up_p = sum(self.up_params[op].item() for op in up_ops) / len(up_ops)
        else:
            up_f = 0.0
            up_p = 0.0

        cnn_f = (norm_f + down_f + up_f) * (cnn_cost_mult / 3.0)
        cnn_p = (norm_p + down_p + up_p) * (cnn_cost_mult / 3.0)

        total_flops = trans_f + cnn_f + self.stem_flops
        total_params = trans_p + cnn_p + self.stem_params
        return total_flops, total_params

    def summary(self):
        """Human-readable summary of the LUT."""
        try:
            from cwin.genotypes import CellPos, CellLinkDownPos, CellLinkUpPos
        except ImportError:
            from genotypes import CellPos, CellLinkDownPos, CellLinkUpPos

        lines = []
        lines.append("=" * 78)
        lines.append("ARCHITECTURE COMPLEXITY LUT")
        lines.append("=" * 78)
        lines.append(
            f"crop_size={self.crop_size} init_channel={self.init_channel} "
            f"meta_node_num={self.meta_node_num} layers={self.layers}"
        )
        lines.append(
            f"transformer_type={self.transformer_type} window_size={self.window_size} "
            f"num_encoder_layers={self.num_encoder_layers}"
        )
        lines.append("-" * 78)
        lines.append("CNN op costs (GMac / M params), per-edge expectation units:")
        for name, f, p in zip(CellPos, self.normal_flops.tolist(), self.normal_params.tolist()):
            lines.append(f"  normal  {name:<14s} {f:.4f} G  {p:.4f} M")
        for name, f, p in zip(CellLinkDownPos, self.down_flops.tolist(), self.down_params.tolist()):
            lines.append(f"  down    {name:<14s} {f:.4f} G  {p:.4f} M")
        for name, f, p in zip(CellLinkUpPos, self.up_flops.tolist(), self.up_params.tolist()):
            lines.append(f"  up      {name:<14s} {f:.4f} G  {p:.4f} M")
        lines.append("-" * 78)
        lines.append("Transformer connection costs (GMac / M params) per candidate config:")
        for i in range(self.num_connections):
            h = self.crop_size // (2 ** (i + 1))
            in_c = self.init_channel * self.meta_node_num * (2 ** i)
            parts = ", ".join(
                f"cfg{k}(d={cfg['d_model']})={self.trans_flops[i, k]:.3f}G/{self.trans_params[i, k]:.3f}M"
                for k, cfg in enumerate(self.configs)
            )
            lines.append(f"  conn {i} ({h}x{h}, in_c={in_c}): {parts}")
        lines.append("=" * 78)
        return "\n".join(lines)


# Global cache for the LUT to avoid re-instantiating every step
_GLOBAL_LUT = None
_GLOBAL_LUT_KEY = None

def get_architecture_lut(args):
    global _GLOBAL_LUT, _GLOBAL_LUT_KEY
    crop = getattr(args, 'crop_size', 256)
    init_c = getattr(args, 'init_channel', getattr(args, 'init_channels', 16))
    meta = getattr(args, 'meta_node_num', 4)
    layers = getattr(args, 'layers', 7)
    num_enc = getattr(args, 'num_encoder_layers', 4)
    w_size = getattr(args, 'window_size', 7)
    trans_t = getattr(args, 'transformer_type', 'swin')

    # Rebuild if any LUT-relevant setting changed (e.g. after --resume with new args)
    key = (crop, init_c, meta, layers, num_enc, w_size, trans_t)
    if _GLOBAL_LUT is None or _GLOBAL_LUT_KEY != key:
        _GLOBAL_LUT = ArchitectureComplexityLUT(
            crop_size=crop,
            init_channel=init_c,
            meta_node_num=meta,
            layers=layers,
            num_encoder_layers=num_enc,
            window_size=w_size,
            transformer_type=trans_t
        )
        _GLOBAL_LUT_KEY = key
    return _GLOBAL_LUT
