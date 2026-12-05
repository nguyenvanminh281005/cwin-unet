"""
Transformer Configuration Search Space and Complexity Calculations

This module contains:
- Transformer hyperparameter search space definitions
- Complexity (FLOPs, params) calculation for transformer blocks
- Pre-computed complexity lookup tables
"""

import numpy as np

# ========================================================================================
# TRANSFORMER CONFIGURATION SEARCH SPACE
# ========================================================================================

# Candidate values for transformer hyperparameters
TRANSFORMER_D_MODEL_CHOICES = [64, 128, 256, 512]  # Hidden dimension
TRANSFORMER_N_HEAD_CHOICES = [2, 4, 8]  # Number of attention heads
TRANSFORMER_EXPANSION_CHOICES = [2, 4, 8]  # FFN expansion ratio (d_ff = d_model * expansion)


def get_transformer_config_choices():
    """Get all valid transformer configuration choices"""
    configs = []
    for d_model in TRANSFORMER_D_MODEL_CHOICES:
        for n_head in TRANSFORMER_N_HEAD_CHOICES:
            for expansion in TRANSFORMER_EXPANSION_CHOICES:
                # Constraint: d_model must be divisible by n_head
                if d_model % n_head == 0:
                    configs.append({
                        'd_model': d_model,
                        'n_head': n_head,
                        'expansion': expansion,
                        'd_ff': d_model * expansion
                    })
    return configs


TRANSFORMER_CONFIG_CHOICES = get_transformer_config_choices()
NUM_TRANSFORMER_CONFIGS = len(TRANSFORMER_CONFIG_CHOICES)


# ========================================================================================
# COMPLEXITY CALCULATION FOR TRANSFORMERS
# ========================================================================================

def calculate_transformer_complexity(config, seq_len=256, num_layers=6):
    """
    Calculate FLOPs and parameters for a transformer block configuration
    
    Args:
        config: Dict with d_model, n_head, expansion, d_ff
        seq_len: Sequence length (H*W for images)
        num_layers: Number of transformer layers
    
    Returns:
        tuple: (flops, params) in millions
    """
    d_model = config['d_model']
    n_head = config['n_head']
    d_ff = config['d_ff']
    
    # Multi-head attention FLOPs per layer
    # Q, K, V projections: 3 * seq_len * d_model * d_model
    qkv_flops = 3 * seq_len * d_model * d_model
    
    # Attention score calculation (Q @ K^T): seq_len * seq_len * d_model
    # Applying attention to V (scores @ V): seq_len * seq_len * d_model
    attn_flops = 2 * seq_len * seq_len * d_model
    
    # Output linear projection: seq_len * d_model * d_model
    output_proj_flops = seq_len * d_model * d_model
    
    mhsa_flops = qkv_flops + attn_flops + output_proj_flops

    # 2. Feed-Forward Network (FFN)
    # First linear layer: seq_len * d_model * d_ff
    # Second linear layer: seq_len * d_ff * d_model
    ffn_flops = seq_len * d_model * d_ff + seq_len * d_ff * d_model
    
    # Total FLOPs per layer
    flops_per_layer = mhsa_flops + ffn_flops
    
    # Total FLOPs for all layers, converted to millions
    total_flops = flops_per_layer * num_layers / 1e6
    
    # --- Parameter Calculation (per layer) ---
    
    # 1. MHSA Parameters
    # Q, K, V weights and biases: 3 * (d_model * d_model)
    qkv_params = 3 * d_model * d_model
    
    # Output projection weights and biases
    output_proj_params = d_model * d_model
    
    # 2. FFN Parameters
    # Two linear layers: (d_model * d_ff) + (d_ff * d_model)
    ffn_params = d_model * d_ff + d_ff * d_model
    
    # 3. Layer Normalization Parameters
    # Standard transformer block has 2 LayerNorms (one before MHSA, one before FFN)
    # Each LayerNorm has 2 learnable params (gamma, beta) per feature
    ln_params = 2 * (2 * d_model)
    
    # Total parameters per layer
    params_per_layer = qkv_params + output_proj_params + ffn_params + ln_params
    
    # Total params for all layers, converted to millions
    total_params = params_per_layer * num_layers / 1e6
    
    return total_flops, total_params


def _build_complexity_lookup():
    """Pre-calculate complexity for all configurations"""
    lookup = {}
    for i, config in enumerate(TRANSFORMER_CONFIG_CHOICES):
        flops, params = calculate_transformer_complexity(config)
        lookup[i] = {
            'flops': flops,
            'params': params,
            'complexity_score': flops + 0.1 * params  # Weighted combination
        }
    return lookup


TRANSFORMER_COMPLEXITY_LOOKUP = _build_complexity_lookup()


def print_transformer_configs(num_to_print=5):
    """Print transformer configuration information"""
    print(f"Total transformer configurations: {NUM_TRANSFORMER_CONFIGS}")
    for i, config in enumerate(TRANSFORMER_CONFIG_CHOICES[:num_to_print]):
        print(f"  Config {i}: d_model={config['d_model']}, n_head={config['n_head']}, "
              f"expansion={config['expansion']}, d_ff={config['d_ff']}")
