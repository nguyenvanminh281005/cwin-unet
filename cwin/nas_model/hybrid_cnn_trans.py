"""
Unified Hybrid CNN-Transformer Model for Neural Architecture Search

This module combines all transformer variants into a single unified architecture:
1. Deformable Transformer (KSTM) - Global attention with deformable sampling
2. Swin Transformer - Window-based attention with shifted windows
3. Both - Search between the two types during NAS

Features:
- Dynamic layer support (3, 5, 7, 9, ... layers)
- Searchable transformer connections (on/off per layer)
- Searchable transformer configurations (d_model, n_head, d_ff)
- Searchable transformer type (deformable vs swin)
- Multi-scale output heads

Usage:
    model = HybridCnnTransformer(
        transformer_type='both',  # 'deformable' | 'swin' | 'both'
        layers=7,
        ...
    )

Author: Research Team
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
from torch.autograd import Variable
from torch.nn import init

sys.path.append('./')
from cwin.cell import Cell
from cwin.genotypes import *
from cwin.operations import *
from cwin.nas_model.Kp_Trans.position_encoding import build_position_encoding
from cwin.nas_model.Kp_Trans.DeformableTrans import DeformableTransformer

# Try to import Swin Transformer (may not be available in all setups)
try:
    from cwin.nas_model.Kp_Trans.SwinTransformer import SwinTransformerWrapper, build_swin_transformer
    SWIN_AVAILABLE = True
except ImportError:
    SWIN_AVAILABLE = False
    print("Warning: SwinTransformer not available. Using Deformable only.")


# =============================================================================
# Transformer Type Constants
# =============================================================================
TRANSFORMER_TYPE_DEFORMABLE = 'deformable'
TRANSFORMER_TYPE_SWIN = 'swin'
TRANSFORMER_TYPE_BOTH = 'both'

# =============================================================================
# Transformer Configuration Choices for NAS
# =============================================================================
TRANSFORMER_CONFIG_CHOICES = [
    {'d_model': 32,  'n_head': 2, 'expansion': 2, 'd_ff': 64},
    {'d_model': 64,  'n_head': 4, 'expansion': 4, 'd_ff': 256},
    {'d_model': 128, 'n_head': 4, 'expansion': 4, 'd_ff': 512},
    {'d_model': 256, 'n_head': 8, 'expansion': 4, 'd_ff': 1024},
]
NUM_TRANSFORMER_CONFIGS = len(TRANSFORMER_CONFIG_CHOICES)


def calculate_transformer_complexity(config, seq_len=256, transformer_type='deformable'):
    """
    Calculate FLOPs and parameters for a transformer configuration.
    
    Args:
        config: dict with d_model, d_ff, n_head
        seq_len: sequence length for attention calculation
        transformer_type: 'deformable' or 'swin'
    
    Returns:
        total_flops: estimated FLOPs
        total_params: estimated parameters
    """
    d_model = config['d_model']
    d_ff = config['d_ff']
    n_head = config['n_head']
    
    if transformer_type == TRANSFORMER_TYPE_SWIN:
        # Swin has linear attention complexity within windows
        window_size = 7
        num_windows = max(1, seq_len // (window_size * window_size))
        attention_flops = num_windows * (window_size ** 4) * d_model
    else:
        # Deformable has reduced quadratic complexity
        attention_flops = 2 * seq_len * seq_len * d_model
    
    ffn_flops = 2 * seq_len * d_model * d_ff
    total_flops = (attention_flops + ffn_flops) * 6  # 6 encoder layers
    
    attention_params = 4 * d_model * d_model  # Q, K, V, O projections
    ffn_params = 2 * d_model * d_ff
    total_params = (attention_params + ffn_params) * 6
    
    return total_flops, total_params


class HybridCnnTransformer(nn.Module):
    """
    Unified Hybrid CNN-Transformer model with switchable transformer blocks.
    
    This model supports:
    - Dynamic number of layers (3, 5, 7, 9, etc.)
    - Deformable Transformer (KSTM): Global attention with deformable sampling
    - Swin Transformer: Local window-based attention with shifted windows
    - Both: Search between the two types during architecture search
    - Searchable transformer configurations (d_model, n_head, etc.)
    - Searchable transformer connections (on/off per layer)
    
    Args:
        input_c: Input channels (default: 3)
        c: Base channel count (default: 16)
        num_classes: Number of output classes (default: 1)
        meta_node_num: Meta node count for NAS cells (default: 4)
        layers: Number of model layers (default: 7, supports 3, 5, 7, 9, ...)
        dp: Dropout probability (default: 0)
        use_sharing: Share cell weights (default: True)
        double_down_channel: Double channels at each scale (default: True)
        use_softmax_head: Use softmax output head (default: False)
        switches_normal: Operation switches for normal cells
        switches_down: Operation switches for downsampling cells
        switches_up: Operation switches for upsampling cells
        early_fix_arch: Fix architecture early (default: False)
        gen_max_child_flag: Generate max child for inference (default: False)
        random_sample: Random sampling mode (default: False)
        transformer_type: 'deformable' | 'swin' | 'both' (default: 'deformable')
        window_size: Window size for Swin Transformer (default: 7)
        num_encoder_layers: Transformer encoder layers (default: 6)
    """
    
    def __init__(self, input_c=3, c=16, num_classes=1, meta_node_num=4, layers=7, dp=0,
                 use_sharing=True, double_down_channel=True, use_softmax_head=False,
                 switches_normal=[], switches_down=[], switches_up=[], 
                 early_fix_arch=False, gen_max_child_flag=False, random_sample=False,
                 transformer_type='deformable', window_size=7, num_encoder_layers=6,
                 cnn_only=False,
                 **kwargs):
        super(HybridCnnTransformer, self).__init__()
        
        # =================================================================
        # Basic Cell/Network Parameters
        # =================================================================
        self.CellLinkDownPos = CellLinkDownPos
        self.CellPos = CellPos
        self.CellLinkUpPos = CellLinkUpPos
        self.switches_normal = switches_normal
        self.switches_down = switches_down
        self.switches_up = switches_up
        self.dropout_prob = dp
        self.input_c = input_c
        self.num_class = num_classes
        self.meta_node_num = meta_node_num
        self.layers = layers  # Can be 3, 5, 7, 9, etc.
        self.use_sharing = use_sharing
        self.double_down_channel = double_down_channel
        self.use_softmax_head = use_softmax_head
        self.depth = (self.layers + 1) // 2
        self.c_prev_prev = 32
        self.c_prev = 64
        self.early_fix_arch = early_fix_arch
        self.gen_max_child_flag = gen_max_child_flag
        self.random_sample = random_sample
        
        # =================================================================
        # Transformer Configuration
        # =================================================================
        self.transformer_type = transformer_type
        self.window_size = window_size
        self.num_encoder_layers = num_encoder_layers
        self.gumbel_temperature = 1.0
        
        # Validate transformer type
        if self.transformer_type == TRANSFORMER_TYPE_SWIN and not SWIN_AVAILABLE:
            print("Warning: Swin Transformer not available, falling back to Deformable")
            self.transformer_type = TRANSFORMER_TYPE_DEFORMABLE
        
        if self.transformer_type == TRANSFORMER_TYPE_BOTH and not SWIN_AVAILABLE:
            print("Warning: Swin Transformer not available, falling back to Deformable")
            self.transformer_type = TRANSFORMER_TYPE_DEFORMABLE
        
        # CNN-only ablation flag: disables the entire transformer search space
        self.cnn_only = cnn_only

        # Calculate number of transformer connections: (layers - 1) / 2
        # When cnn_only=True, force to 0 so no transformer blocks are built.
        self.num_transformer_connections = 0 if cnn_only else (self.layers - 1) // 2
        
        print(f"Initializing HybridCnnTransformer:")
        print(f"  Layers: {self.layers}, Depth: {self.depth}")
        print(f"  Transformer connections: {self.num_transformer_connections}")
        if cnn_only:
            print(f"  [CNN-ONLY MODE] Transformer search space is DISABLED for ablation study")
        else:
            print(f"  Transformer type: {self.transformer_type}")
            if self.transformer_type in [TRANSFORMER_TYPE_SWIN, TRANSFORMER_TYPE_BOTH]:
                print(f"  Window size: {self.window_size}")
            print(f"  Encoder layers: {self.num_encoder_layers}")
        
        # =================================================================
        # Stem Layers
        # =================================================================
        self.stem0 = ConvOps(input_c, self.c_prev_prev, kernel_size=3, stride=1, 
                             ops_order='weight_norm_act')
        self.stem1 = ConvOps(self.c_prev_prev, self.c_prev, kernel_size=3, stride=2, 
                             ops_order='weight_norm_act')
        
        # =================================================================
        # Channel Configuration
        # =================================================================
        init_channel = c
        if self.double_down_channel:
            self.layers_channel = [self.meta_node_num * init_channel * pow(2, i) 
                                   for i in range(self.depth)]
            self.cell_channels = [init_channel * pow(2, i) 
                                  for i in range(self.depth)]
        else:
            self.layers_channel = [self.meta_node_num * init_channel 
                                   for i in range(self.depth)]
            self.cell_channels = [init_channel for i in range(self.depth)]
        
        # =================================================================
        # Build Cells Dynamically
        # =================================================================
        self.cells = nn.ModuleDict()
        self._build_cells()
        
        # =================================================================
        # Build Transformer Blocks  (skipped in cnn_only mode)
        # =================================================================
        self.transformer_blocks = nn.ModuleList()
        self.position_embeds = nn.ModuleList()
        self.input_projections = nn.ModuleList()
        self.output_projections = nn.ModuleList()
        
        if not self.cnn_only:
            # For 'both' mode, build both transformer types
            if self.transformer_type == TRANSFORMER_TYPE_BOTH:
                self.transformer_blocks_deformable = nn.ModuleList()
                self.transformer_blocks_swin = nn.ModuleList()
                self.position_embeds_deformable = nn.ModuleList()
                self.position_embeds_swin = nn.ModuleList()
                self._build_transformers_both()
            else:
                self._build_transformers_single()
        else:
            print("[CNN-ONLY] Skipping transformer block construction.")
        
        # =================================================================
        # Output Layers
        # =================================================================
        self.output_layers = nn.ModuleDict()
        for layer_idx in range(2, self.layers, 2):
            # Get the correct channel size for this layer's level
            level = self._get_level(layer_idx)
            in_channels = self.layers_channel[min(level, len(self.layers_channel) - 1)]
            self.output_layers[f'layer_{layer_idx}'] = ConvOps(
                in_channels, num_classes, kernel_size=1, 
                dropout_rate=0.1, ops_order='weight'
            )
        
        if self.use_softmax_head:
            self.softmax = nn.LogSoftmax(dim=1)
        
        # =================================================================
        # Initialize Architecture Parameters
        # =================================================================
        self._init_arch_parameters()
        
        if self.early_fix_arch:
            self.fix_arch_down_index = {}
            self.fix_arch_normal_index = {}
            self.fix_arch_up_index = {}
    
    # =========================================================================
    # Cell Building Methods
    # =========================================================================
    
    def _build_cells(self):
        """Dynamically build cells based on number of layers."""
        for i in range(1, self.layers):
            level = self._get_level(i)
            prev_level = self._get_level(i - 1) if i > 0 else 0
            
            if i == 1:
                # First downsampling layer
                self.cells[f'cell_{i}_{level}'] = Cell(
                    self.meta_node_num, -1, self.c_prev, self.cell_channels[level],
                    switch_normal=self.switches_normal, switch_down=self.switches_down,
                    switch_up=self.switches_up, cell_type="normal_down", dp=self.dropout_prob
                )
            else:
                # Build cell with proper type based on resolution change
                self._build_cell_at_layer(i, level, prev_level)
    
    def _build_cell_at_layer(self, layer_idx, level, prev_level):
        """Build cells at a specific layer."""
        cell_type = self._get_cell_type(prev_level, level)
        
        # Determine input channels
        if layer_idx <= 1:
            in_channels_prev = self.c_prev
        else:
            in_channels_prev = self.layers_channel[prev_level] if prev_level < len(self.layers_channel) else self.c_prev
        
        out_channel_cell = self.cell_channels[min(level, len(self.cell_channels) - 1)]
        
        # Create cell with appropriate type
        self.cells[f'cell_{layer_idx}_{level}'] = Cell(
            self.meta_node_num, 
            -1, 
            in_channels_prev, 
            out_channel_cell,
            switch_normal=self.switches_normal, 
            switch_down=self.switches_down,
            switch_up=self.switches_up, 
            cell_type=f"normal_{cell_type}", 
            dp=self.dropout_prob
        )
    
    def _get_level(self, layer_idx):
        """Get the depth level for a given layer index (U-Net style)."""
        if layer_idx <= self.depth - 1:
            return layer_idx
        else:
            return self.layers - 1 - layer_idx
    
    def _get_cell_type(self, from_level, to_level):
        """Determine cell type based on spatial resolution change."""
        if from_level == to_level:
            return 'normal'
        elif from_level < to_level:
            return 'down'
        else:
            return 'up'
    
    # =========================================================================
    # Transformer Building Methods
    # =========================================================================
    
    def _build_transformers_single(self):
        """Build single type of transformer blocks."""
        max_config = max(TRANSFORMER_CONFIG_CHOICES, key=lambda c: c['d_model'])
        
        for i in range(self.num_transformer_connections):
            # Encoder->decoder skip uses encoder scales [1/2, 1/4, 1/8, ...]
            level = min(i, len(self.layers_channel) - 1)
            in_channels = self.layers_channel[level]
            
            # Position embedding
            pos_embed = build_position_encoding(mode='v2', hidden_dim=max_config['d_model'])
            self.position_embeds.append(pos_embed)
            
            # Input/output projections
            self.input_projections.append(
                nn.Conv2d(in_channels, max_config['d_model'], kernel_size=1)
            )
            self.output_projections.append(
                nn.Conv2d(max_config['d_model'], in_channels, kernel_size=1)
            )
            
            # Transformer block
            if self.transformer_type == TRANSFORMER_TYPE_SWIN:
                trans = build_swin_transformer(
                    d_model=max_config['d_model'],
                    dim_feedforward=max_config['d_ff'],
                    dropout=0.1,
                    nhead=max_config['n_head'],
                    num_encoder_layers=self.num_encoder_layers,
                    window_size=self.window_size
                )
            else:  # deformable
                trans = DeformableTransformer(
                    d_model=max_config['d_model'],
                    dim_feedforward=max_config['d_ff'],
                    dropout=0.1,
                    activation='gelu',
                    num_feature_levels=1,
                    nhead=max_config['n_head'],
                    num_encoder_layers=self.num_encoder_layers,
                    enc_n_points=4
                )
            
            self.transformer_blocks.append(trans)
        
        print(f"Created {len(self.transformer_blocks)} {self.transformer_type} transformer blocks")
    
    def _build_transformers_both(self):
        """Build both types of transformer blocks for architecture search."""
        max_config = max(TRANSFORMER_CONFIG_CHOICES, key=lambda c: c['d_model'])
        
        for i in range(self.num_transformer_connections):
            # Encoder->decoder skip uses encoder scales [1/2, 1/4, 1/8, ...]
            level = min(i, len(self.layers_channel) - 1)
            in_channels = self.layers_channel[level]
            
            # Shared projections
            self.input_projections.append(
                nn.Conv2d(in_channels, max_config['d_model'], kernel_size=1)
            )
            self.output_projections.append(
                nn.Conv2d(max_config['d_model'], in_channels, kernel_size=1)
            )
            
            # Position embeddings for both types
            pos_embed_def = build_position_encoding(mode='v2', hidden_dim=max_config['d_model'])
            pos_embed_swin = build_position_encoding(mode='v2', hidden_dim=max_config['d_model'])
            self.position_embeds_deformable.append(pos_embed_def)
            self.position_embeds_swin.append(pos_embed_swin)
            
            # Deformable Transformer
            trans_def = DeformableTransformer(
                d_model=max_config['d_model'],
                dim_feedforward=max_config['d_ff'],
                dropout=0.1,
                activation='gelu',
                num_feature_levels=1,
                nhead=max_config['n_head'],
                num_encoder_layers=self.num_encoder_layers,
                enc_n_points=4
            )
            self.transformer_blocks_deformable.append(trans_def)
            
            # Swin Transformer
            trans_swin = build_swin_transformer(
                d_model=max_config['d_model'],
                dim_feedforward=max_config['d_ff'],
                dropout=0.1,
                nhead=max_config['n_head'],
                num_encoder_layers=self.num_encoder_layers,
                window_size=self.window_size
            )
            self.transformer_blocks_swin.append(trans_swin)
        
        print(f"Created {self.num_transformer_connections} transformer connections with BOTH types:")
        print(f"  - Deformable blocks: {len(self.transformer_blocks_deformable)}")
        print(f"  - Swin blocks: {len(self.transformer_blocks_swin)}")
    
    # =========================================================================
    # Architecture Parameters
    # =========================================================================
    
    def _init_arch_parameters(self):
        """Initialize architecture parameters for NAS."""
        normal_num_ops = np.count_nonzero(self.switches_normal[0]) if len(self.switches_normal) > 0 else len(self.CellPos)
        down_num_ops = np.count_nonzero(self.switches_down[0]) if len(self.switches_down) > 0 else len(self.CellLinkDownPos)
        up_num_ops = np.count_nonzero(self.switches_up[0]) if len(self.switches_up) > 0 else len(self.CellLinkUpPos)
        
        k = sum(1 for i in range(self.meta_node_num) for n in range(2 + i))  # 14 for meta_node_num=4
        
        # Cell operation parameters
        self.alphas_down = nn.Parameter(1e-3 * torch.randn(k, down_num_ops))
        self.alphas_normal = nn.Parameter(1e-3 * torch.randn(k, normal_num_ops))
        self.alphas_up = nn.Parameter(1e-3 * torch.randn(k, up_num_ops))
        
        # Network architecture parameters
        self.alphas_network = nn.Parameter(1e-3 * torch.randn(self.layers, self.depth, 3))
        
        if self.cnn_only:
            # CNN-only: no transformer alpha parameters exist.
            # We still register dummy zero-size tensors so that any code that
            # calls hasattr(model, 'alphas_transformer_connections') stays safe.
            self.alphas_transformer_connections = nn.Parameter(
                torch.zeros(0, 2), requires_grad=False
            )
            self.alphas_transformer_configs = nn.Parameter(
                torch.zeros(0, NUM_TRANSFORMER_CONFIGS), requires_grad=False
            )
            print("[CNN-ONLY] Skipping transformer architecture parameter initialization.")
        else:
            # Transformer connection parameters: [num_connections, 2] (OFF/ON)
            # Initialize with bias towards sparse usage
            self.alphas_transformer_connections = nn.Parameter(torch.zeros(self.num_transformer_connections, 2))
            self.alphas_transformer_connections.data[:, 0] = 0.0   # OFF logit
            self.alphas_transformer_connections.data[:, 1] = -2.0  # ON logit (biased towards sparse)
            print(f"Initialized alphas_transformer_connections: {self.alphas_transformer_connections.shape}")
            
            # Transformer configuration parameters: [num_connections, NUM_TRANSFORMER_CONFIGS]
            self.alphas_transformer_configs = nn.Parameter(
                1e-3 * torch.randn(self.num_transformer_connections, NUM_TRANSFORMER_CONFIGS)
            )
            print(f"Initialized alphas_transformer_configs: {self.alphas_transformer_configs.shape}")
            
            # Transformer type parameters (only for 'both' mode): [num_connections, 2]
            # Index 0 = Deformable, Index 1 = Swin
            if self.transformer_type == TRANSFORMER_TYPE_BOTH:
                self.alphas_transformer_type = nn.Parameter(
                    1e-3 * torch.randn(self.num_transformer_connections, 2)
                )
                print(f"Initialized alphas_transformer_type: {self.alphas_transformer_type.shape}")
                print("  Index 0 = Deformable, Index 1 = Swin")
        
        # Setup alphas list
        self._alphas = []
        for n, p in self.named_parameters():
            if 'alphas' in n:
                self._alphas.append((n, p))
        
        # Build arch parameters list
        self._arch_parameters = [
            self.alphas_down,
            self.alphas_up,
            self.alphas_normal,
            self.alphas_network,
        ]
        if not self.cnn_only:
            self._arch_parameters.extend([
                self.alphas_transformer_connections,
                self.alphas_transformer_configs,
            ])
            if self.transformer_type == TRANSFORMER_TYPE_BOTH:
                self._arch_parameters.append(self.alphas_transformer_type)
    
    # =========================================================================
    # Forward Pass
    # =========================================================================
    
    def forward(self, input, target, criterion):
        """
        Forward pass with switchable transformer blocks.
        
        Args:
            input: Input tensor [B, C, H, W]
            target: Target tensor for loss computation
            criterion: Loss criterion
        
        Returns:
            List of output predictions at multiple scales
        """
        _, _, h, w = input.size()
        
        # Get weights for cell operations
        if self.gen_max_child_flag:
            self.weights_normal = torch.zeros_like(self.alphas_normal).scatter_(
                1, torch.argmax(self.alphas_normal, dim=-1).view(-1, 1), 1)
            self.weights_down = torch.zeros_like(self.alphas_down).scatter_(
                1, torch.argmax(self.alphas_down, dim=-1).view(-1, 1), 1)
            self.weights_up = torch.zeros_like(self.alphas_up).scatter_(
                1, torch.argmax(self.alphas_up, dim=-1).view(-1, 1), 1)
            self.network_weight = F.softmax(self.alphas_network, dim=-1)
            # CNN-only mode: alphas_transformer_connections is empty [0,2]
            if self.cnn_only or self.num_transformer_connections == 0:
                self.transformer_weights = self.alphas_transformer_connections.detach()
            else:
                self.transformer_weights = torch.zeros_like(self.alphas_transformer_connections).scatter_(
                    1, torch.argmax(self.alphas_transformer_connections, dim=-1).view(-1, 1), 1)
        else:
            self.weights_normal = self._get_weights(self.alphas_normal)
            self.weights_down = self._get_weights(self.alphas_down)
            self.weights_up = self._get_weights(self.alphas_up)
            self.network_weight = F.softmax(self.alphas_network, dim=-1)
            # CNN-only mode: alphas_transformer_connections is empty [0,2]
            if self.cnn_only or self.num_transformer_connections == 0:
                self.transformer_weights = self.alphas_transformer_connections.detach()
            else:
                self.transformer_weights = self._get_weights(self.alphas_transformer_connections)
        
        # Apply early fix arch if needed
        if self.early_fix_arch:
            self._apply_fixed_arch()
        
        # Forward pass through stem
        stem0_f = self.stem0(input)
        stem1_f = self.stem1(stem0_f)
        
        # Store intermediate features
        features = {0: stem1_f}
        transformed_skips = {}
        
        # Process encoder path (CNN only); transformer skips are fused in mirrored decoder layers.
        encoder_layers = list(range(1, self.depth))
        for layer_idx in encoder_layers:
            level = self._get_level(layer_idx)
            cell_key = f'cell_{layer_idx}_{level}'
            
            if cell_key in self.cells:
                prev_feat = features.get(layer_idx - 1, stem1_f)
                cell_out = self.cells[cell_key](None, prev_feat, self.weights_normal, 
                                               self.weights_down, self.weights_up)
                features[layer_idx] = cell_out

        # Build encoder->decoder transformer skips at matched scales.
        # Connection 0: stem1_f -> decoder last layer
        # Connection 1: layer1 encoder feature -> decoder layer5
        # Connection 2: layer2 encoder feature -> decoder layer4
        # When cnn_only=True, num_transformer_connections=0 so this entire block is skipped.
        if self.num_transformer_connections > 0:
            skip_sources = {0: stem1_f}
            for conn_idx in range(1, self.num_transformer_connections):
                skip_sources[conn_idx] = features.get(conn_idx)

            for conn_idx, src_feat in skip_sources.items():
                if src_feat is None:
                    continue
                gate = self.transformer_weights[conn_idx, 1]  # Index 1 is "ON"
                # If gate is OFF (discrete eval mode gate <= 0.5, or practically 0), skip heavy transformer execution
                if (self.gen_max_child_flag and gate <= 0.5) or gate <= 1e-4:
                    continue
                trans_out = self._apply_transformer(src_feat, conn_idx)
                transformed_skips[conn_idx] = trans_out * gate
        
        # Bottleneck
        bottleneck_idx = self.depth - 1
        
        # Decoder path
        for layer_idx in range(self.depth, self.layers):
            level = self._get_level(layer_idx)
            cell_key = f'cell_{layer_idx}_{level}'
            
            if cell_key in self.cells:
                prev_feat = features.get(layer_idx - 1, stem1_f)
                cell_out = self.cells[cell_key](None, prev_feat, self.weights_normal,
                                               self.weights_down, self.weights_up)

                # Mirror encoder->decoder transformer skips:
                # target layer 6 <- conn 0, layer 5 <- conn 1, layer 4 <- conn 2 (for 7-layer model).
                conn_idx = self.layers - 1 - layer_idx
                if conn_idx in transformed_skips:
                    skip_feat = transformed_skips[conn_idx]
                    if skip_feat.shape[2:] != cell_out.shape[2:]:
                        skip_feat = F.interpolate(
                            skip_feat,
                            size=cell_out.shape[2:],
                            mode='bilinear',
                            align_corners=False,
                        )
                    cell_out = cell_out + skip_feat

                features[layer_idx] = cell_out
        
        # Collect outputs from multiple scales
        outputs = []
        for layer_idx in range(2, self.layers, 2):
            layer_key = f'layer_{layer_idx}'
            if layer_key in self.output_layers:
                feat_key = layer_idx
                if feat_key in features:
                    out = self.output_layers[layer_key](features[feat_key])
                    out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)
                    outputs.append(out)
        
        if len(outputs) == 0:
            outputs = [F.interpolate(features[0], size=(h, w), mode='bilinear', align_corners=False)]
        
        return outputs
    
    # =========================================================================
    # Transformer Application
    # =========================================================================
    
    def _apply_transformer(self, feature, trans_idx):
        """
        Apply transformer to feature map based on type selection.
        
        Args:
            feature: Input feature map [B, C, H, W]
            trans_idx: Index of transformer connection
        
        Returns:
            Transformed feature map [B, C, H, W]
        """
        B, C, H, W = feature.shape
        
        # Project input to transformer dimension
        feature_proj = self.input_projections[trans_idx](feature)
        
        if self.transformer_type == TRANSFORMER_TYPE_BOTH:
            # Get type weights
            type_probs = F.softmax(self.alphas_transformer_type[trans_idx], dim=-1)
            
            # Apply both transformers and mix outputs
            # Deformable
            x_fea_def = [feature_proj]
            x_posemb_def = [self.position_embeds_deformable[trans_idx](feature_proj)]
            masks_def = [torch.zeros((B, H, W), dtype=torch.bool, device=feature.device)]
            
            out_deformable = self.transformer_blocks_deformable[trans_idx](x_fea_def, masks_def, x_posemb_def)
            out_deformable = out_deformable[:, :H*W, :].transpose(-1, -2).view(B, -1, H, W)
            
            # Swin
            x_fea_swin = [feature_proj]
            x_posemb_swin = [self.position_embeds_swin[trans_idx](feature_proj)]
            masks_swin = [torch.zeros((B, H, W), dtype=torch.bool, device=feature.device)]
            
            out_swin = self.transformer_blocks_swin[trans_idx](x_fea_swin, masks_swin, x_posemb_swin)
            out_swin = out_swin[:, :H*W, :].transpose(-1, -2).view(B, -1, H, W)
            
            # Mix outputs based on type weights
            trans_out = type_probs[0] * out_deformable + type_probs[1] * out_swin
        else:
            # Single transformer type
            x_fea = [feature_proj]
            x_posemb = [self.position_embeds[trans_idx](feature_proj)]
            masks = [torch.zeros((B, H, W), dtype=torch.bool, device=feature.device)]
            
            x_trans = self.transformer_blocks[trans_idx](x_fea, masks, x_posemb)
            trans_out = x_trans[:, :H*W, :].transpose(-1, -2).view(B, -1, H, W)
        
        # Project back to CNN channels
        trans_out = self.output_projections[trans_idx](trans_out)
        
        return trans_out
    
    # =========================================================================
    # Helper Methods
    # =========================================================================
    
    def _get_weights(self, log_alpha):
        """Sample weights from architecture parameters using Gumbel-Softmax."""
        if self.training:
            temperature = getattr(self, 'gumbel_temperature', 1.0)
            return F.gumbel_softmax(log_alpha, tau=temperature, hard=False, dim=-1)
        return F.softmax(log_alpha, dim=-1)
    
    def _compute_alpha_loss(self):
        """Compute loss for architecture parameters."""
        loss_alpha_normal = torch.log(
            (self.weights_normal * F.softmax(self.alphas_normal, dim=-1)).sum(-1)
        ).sum()
        loss_alpha_down = torch.log(
            (self.weights_down * F.softmax(self.alphas_down, dim=-1)).sum(-1)
        ).sum()
        loss_alpha_up = torch.log(
            (self.weights_up * F.softmax(self.alphas_up, dim=-1)).sum(-1)
        ).sum()
        loss_alpha_network = torch.log(
            (self.network_weight * F.softmax(self.alphas_network, dim=-1)).sum(-1)
        ).sum()
        # CNN-only: transformer_connections is empty [0,2], skip transformer loss
        if self.cnn_only or self.num_transformer_connections == 0:
            loss_alpha_transformer = torch.tensor(0.0, device=self.alphas_normal.device)
        else:
            loss_alpha_transformer = torch.log(
                (self.transformer_weights * F.softmax(self.alphas_transformer_connections, dim=-1)).sum(-1)
            ).sum()
        
        # Add transformer config loss
        if hasattr(self, 'alphas_transformer_configs') and self.alphas_transformer_configs.numel() > 0:
            config_weights = F.softmax(self.alphas_transformer_configs, dim=-1)
            loss_alpha_config = torch.log(config_weights.sum(-1)).sum()
        else:
            loss_alpha_config = 0.0
        
        # Enable gradients for policy gradient
        self.weights_normal.requires_grad_()
        self.weights_up.requires_grad_()
        self.weights_down.requires_grad_()
        self.network_weight.requires_grad_()
        self.transformer_weights.requires_grad_()
        
        return (loss_alpha_normal + loss_alpha_up + loss_alpha_down + 
                loss_alpha_network + loss_alpha_transformer + loss_alpha_config)
    
    def _compute_architecture_gradients(self, preds, target, criterion, loss_alpha):
        """Compute gradients for architecture parameters using REINFORCE."""
        preds_flat = [pred.view(pred.size(0), -1) for pred in preds]
        target_flat = target.view(target.size(0), -1)
        
        # Compute task loss
        error_loss = sum(criterion(pred, target_flat) for pred in preds_flat)
        
        # Initialize gradients
        self.weights_normal.grad = torch.zeros_like(self.weights_normal)
        self.weights_up.grad = torch.zeros_like(self.weights_up)
        self.weights_down.grad = torch.zeros_like(self.weights_down)
        self.network_weight.grad = torch.zeros_like(self.network_weight)
        self.transformer_weights.grad = torch.zeros_like(self.transformer_weights)
        
        # Backward pass
        (error_loss + loss_alpha).backward(retain_graph=True)
        
        # Compute rewards
        self.cell_up_reward = self.weights_up.grad.data.sum(dim=1)
        self.cell_down_reward = self.weights_down.grad.data.sum(dim=1)
        self.cell_normal_reward = self.weights_normal.grad.data.sum(dim=1)
        self.transformer_reward = self.transformer_weights.grad.data.sum(dim=1)
        
        # Apply rewards to alphas
        if self.alphas_normal.grad is not None:
            self.alphas_normal.grad.data.mul_(self.cell_normal_reward.view(-1, 1))
        if self.alphas_down.grad is not None:
            self.alphas_down.grad.data.mul_(self.cell_down_reward.view(-1, 1))
        if self.alphas_up.grad is not None:
            self.alphas_up.grad.data.mul_(self.cell_up_reward.view(-1, 1))
        if self.alphas_transformer_connections.grad is not None:
            self.alphas_transformer_connections.grad.data.mul_(self.transformer_reward.view(-1, 1))
    
    def _apply_fixed_arch(self):
        """Apply fixed architecture for early stopping."""
        if len(self.fix_arch_down_index.keys()) > 0:
            fixed_weights_down = self.weights_down.clone()
            for key, value_lst in self.fix_arch_down_index.items():
                fixed_weights_down[key, :] = 0
                fixed_weights_down[key, int(value_lst[0])] = 1
            self.weights_down = fixed_weights_down
        
        if len(self.fix_arch_normal_index.keys()) > 0:
            fixed_weights_normal = self.weights_normal.clone()
            for key, value_lst in self.fix_arch_normal_index.items():
                fixed_weights_normal[key, :] = 0
                fixed_weights_normal[key, int(value_lst[0])] = 1
            self.weights_normal = fixed_weights_normal
        
        if len(self.fix_arch_up_index.keys()) > 0:
            fixed_weights_up = self.weights_up.clone()
            for key, value_lst in self.fix_arch_up_index.items():
                fixed_weights_up[key, :] = 0
                fixed_weights_up[key, int(value_lst[0])] = 1
            self.weights_up = fixed_weights_up
    
    # =========================================================================
    # Architecture Query Methods
    # =========================================================================
    
    def get_transformer_type_decision(self, trans_idx):
        """Get current transformer type decision for a connection."""
        if self.transformer_type != TRANSFORMER_TYPE_BOTH:
            return self.transformer_type
        
        type_probs = F.softmax(self.alphas_transformer_type[trans_idx], dim=-1)
        if type_probs[0] > type_probs[1]:
            return TRANSFORMER_TYPE_DEFORMABLE
        else:
            return TRANSFORMER_TYPE_SWIN
    
    def get_selected_transformer_config(self, connection_idx):
        """
        Get the selected transformer configuration for a specific connection.
        
        Args:
            connection_idx: Index of the transformer connection
        
        Returns:
            config_dict: Selected configuration with d_model, n_head, expansion, d_ff
            config_idx: Index of selected configuration
        """
        if self.gen_max_child_flag:
            config_idx = torch.argmax(self.alphas_transformer_configs[connection_idx]).item()
        else:
            config_probs = F.softmax(self.alphas_transformer_configs[connection_idx], dim=-1)
            config_idx = torch.argmax(config_probs).item()
        
        return TRANSFORMER_CONFIG_CHOICES[config_idx], config_idx
    
    def get_current_complexity(self):
        """Calculate expected complexity of current architecture."""
        complexity = {
            'total_flops': 0.0,
            'total_params': 0.0,
            'active_transformers': 0,
            'transformer_types': []
        }
        
        if not hasattr(self, 'alphas_transformer_configs'):
            return complexity
        
        # CNN-only: no transformer connections, nothing to compute
        if self.cnn_only or self.num_transformer_connections == 0:
            return complexity
        
        config_probs = F.softmax(self.alphas_transformer_configs, dim=-1).detach()
        conn_probs = F.softmax(self.alphas_transformer_connections, dim=-1).detach()
        
        for conn_idx in range(self.num_transformer_connections):
            conn_on_prob = conn_probs[conn_idx, 1].item()
            
            # Expected complexity for this connection
            for cfg_idx, cfg in enumerate(TRANSFORMER_CONFIG_CHOICES):
                cfg_prob = config_probs[conn_idx, cfg_idx].item()
                trans_type = self.get_transformer_type_decision(conn_idx)
                flops, params = calculate_transformer_complexity(cfg, transformer_type=trans_type)
                
                complexity['total_flops'] += conn_on_prob * cfg_prob * flops
                complexity['total_params'] += conn_on_prob * cfg_prob * params
            
            if conn_on_prob > 0.5:
                complexity['active_transformers'] += 1
                complexity['transformer_types'].append(self.get_transformer_type_decision(conn_idx))
        
        return complexity
    
    # =========================================================================
    # Genotype Export
    # =========================================================================
    
    def genotype(self):
        """Extract final architecture as genotype."""
        weight_normal = F.softmax(self.alphas_normal, dim=-1).data.cpu().numpy()
        weight_down = F.softmax(self.alphas_down, dim=-1).data.cpu().numpy()
        weight_up = F.softmax(self.alphas_up, dim=-1).data.cpu().numpy()
        
        # Get transformer connections and configurations
        # Return list of enabled connection indices (compatible with existing genotypes)
        transformer_connections = []
        transformer_connections_detail = []  # Detailed info for logging
        transformer_configs = {}
        
        if self.cnn_only:
            # CNN-only ablation: genotype always has empty transformer_connections
            pass
        else:
            weight_transformer = F.softmax(self.alphas_transformer_connections, dim=-1).data.cpu().numpy()
            for i in range(self.num_transformer_connections):
                is_on = weight_transformer[i, 1] > 0.5  # True only when P(ON) > 50%
                config, config_idx = self.get_selected_transformer_config(i)
                trans_type = self.get_transformer_type_decision(i)
                
                transformer_configs[i] = {
                    'd_model': int(config['d_model']),
                    'n_head': int(config['n_head']),
                    'd_ff': int(config['d_ff']),
                    'expansion': int(config['expansion']),
                }

                # Only add enabled connections to the list (for compatibility)
                if is_on:
                    transformer_connections.append(i)
                
                # Store detailed info for logging/debugging
                transformer_connections_detail.append({
                    'connection_idx': i,
                    'enabled': bool(is_on),
                    'probability': float(weight_transformer[i, 1]),
                    'config_idx': config_idx,
                    'config': config,
                    'transformer_type': trans_type,
                })
        
        # Parse cell structures
        normal_down_gen = self._parse_cell_structure(weight_normal.copy(), weight_down.copy(), 
                                                     self.CellLinkDownPos, self.CellPos,
                                                     self.switches_normal, self.switches_down)
        normal_up_gen = self._parse_cell_structure(weight_normal.copy(), weight_up.copy(), 
                                                   self.CellLinkUpPos, self.CellPos,
                                                   self.switches_normal, self.switches_up)
        normal_normal_gen = self._parse_normal_cell(weight_normal.copy(), self.switches_normal, self.CellPos)
        
        concat = range(2, self.meta_node_num + 2)
        
        geno_type = Genotype(
            normal_down=normal_down_gen, normal_down_concat=concat,
            normal_up=normal_up_gen, normal_up_concat=concat,
            normal_normal=normal_normal_gen, normal_normal_concat=concat,
            transformer_connections=transformer_connections,
            transformer_configs=transformer_configs,
            transformer_type=self.transformer_type,
            window_size=self.window_size,
            num_encoder_layers=self.num_encoder_layers,
        )
        
        return geno_type
    
    def _parse_cell_structure(self, weight_normal, weight_down, CellLinkDownPos, CellPos, 
                              switches_normal, switches_down):
        """Parse normal-down/up cell structure."""
        normalize_scale_nd = min(len(weight_normal[0]), len(weight_down[0])) / max(len(weight_normal[0]), len(weight_down[0]))
        down_normalize = len(weight_down[0]) < len(weight_normal[0])
        normal_down_res = []
        
        for i in range(len(weight_normal)):
            idx_normal = np.argmax(weight_normal[i])
            normal_value = weight_normal[i][idx_normal]
            if down_normalize:
                normal_value *= normalize_scale_nd
            
            idx_down = np.argmax(weight_down[i])
            down_value = weight_down[i][idx_down]
            if not down_normalize:
                down_value *= normalize_scale_nd
            
            if normal_value >= down_value:
                op_idx = idx_normal
                for j in range(len(switches_normal[0])):
                    if switches_normal[0][j]:
                        if op_idx == 0:
                            normal_down_res.append((CellPos[j], normal_value))
                            break
                        op_idx -= 1
            else:
                op_idx = idx_down
                for j in range(len(switches_down[0])):
                    if switches_down[0][j]:
                        if op_idx == 0:
                            normal_down_res.append((CellLinkDownPos[j], down_value))
                            break
                        op_idx -= 1
        
        # Keep top 2 edges per node.
        # NOTE: enumerate-based selection instead of list.index(edge): when several
        # edges hold identical (op_name, prob) tuples (e.g. rows restored by
        # early_fix_arch), .index() returns the FIRST match for every selected edge,
        # corrupting the input-node indices of the exported genotype.
        n = 2
        start = 0
        normal_down_gen = []
        for i in range(self.meta_node_num):
            end = start + i + 2
            scored = list(enumerate(normal_down_res[start:end]))
            top = sorted(scored, key=lambda x: x[1][1], reverse=True)[:n]
            for local_idx, (op_name, _value) in top:
                normal_down_gen.append((op_name, local_idx))
            start = end

        return normal_down_gen
    
    def _parse_normal_cell(self, weights_normal, switches_normal, PRIMITIVES):
        """Parse normal cell structure."""
        num_mixops = len(weights_normal)
        edge_keep = []
        
        for i in range(num_mixops):
            idx = np.argmax(weights_normal[i])
            op_idx = idx
            for j in range(len(switches_normal[0])):
                if switches_normal[0][j]:
                    if op_idx == 0:
                        edge_keep.append((PRIMITIVES[j], weights_normal[i][idx]))
                        break
                    op_idx -= 1
        
        # Keep top 2 edges per node.
        # NOTE: enumerate-based selection instead of list.index(edge) -- see the
        # note in _parse_cell_structure about identical (op_name, prob) tuples.
        start = 0
        n = 2
        keep_operations = []
        for i in range(self.meta_node_num):
            end = start + i + 2
            scored = list(enumerate(edge_keep[start:end]))
            top = sorted(scored, key=lambda x: x[1][1], reverse=True)[:n]
            for local_idx, (op_name, _value) in top:
                keep_operations.append((op_name, local_idx))
            start = end

        return keep_operations
    
    # =========================================================================
    # Save/Load Methods
    # =========================================================================
    
    def load_alphas(self, alphas_dict):
        """Load architecture parameters from checkpoint."""
        self.alphas_down = alphas_dict['alphas_down']
        self.alphas_up = alphas_dict['alphas_up']
        self.alphas_normal = alphas_dict['alphas_normal']
        self.alphas_network = alphas_dict['alphas_network']
        
        if 'alphas_transformer_connections' in alphas_dict:
            self.alphas_transformer_connections = alphas_dict['alphas_transformer_connections']
        if 'alphas_transformer_configs' in alphas_dict:
            self.alphas_transformer_configs = alphas_dict['alphas_transformer_configs']
        if 'alphas_transformer_type' in alphas_dict:
            self.alphas_transformer_type = alphas_dict['alphas_transformer_type']
        
        self._rebuild_arch_parameters()
    
    def _rebuild_arch_parameters(self):
        """Rebuild architecture parameters list."""
        self._arch_parameters = [
            self.alphas_down,
            self.alphas_up,
            self.alphas_normal,
            self.alphas_network,
            self.alphas_transformer_connections,
            self.alphas_transformer_configs,
        ]
        
        if hasattr(self, 'alphas_transformer_type'):
            self._arch_parameters.append(self.alphas_transformer_type)
    
    def alphas_dict(self):
        """Return architecture parameters as dictionary."""
        result = {
            'alphas_down': self.alphas_down,
            'alphas_normal': self.alphas_normal,
            'alphas_up': self.alphas_up,
            'alphas_network': self.alphas_network,
            'alphas_transformer_connections': self.alphas_transformer_connections,
            'alphas_transformer_configs': self.alphas_transformer_configs,
        }
        
        if hasattr(self, 'alphas_transformer_type'):
            result['alphas_transformer_type'] = self.alphas_transformer_type
        
        return result
    
    def arch_parameters(self):
        """Return architecture parameters."""
        return self._arch_parameters
    
    def weight_parameters(self):
        """Return weight parameters (non-architecture)."""
        params = []
        for name, param in self.named_parameters():
            if 'alphas' not in name:
                params.append(param)
        return params


# =============================================================================
# Factory Function
# =============================================================================

def get_hybrid_model(args, switches_normal, switches_down, switches_up,
                     early_fix_arch=False, gen_max_child_flag=False, random_sample=False):
    """
    Factory function to create hybrid CNN-Transformer model.
    
    Args:
        args: Arguments containing:
            - transformer_type: 'deformable' | 'swin' | 'both'
            - window_size: For Swin Transformer (default: 7)
            - layers: Number of model layers
            - num_classes: Number of output classes
            - input_c: Input channels
            - init_channels: Initial channel count
            - meta_node_num: Meta node count for NAS cells
            - num_encoder_layers: Transformer encoder layers (default: 6)
        switches_*: Operation switches for NAS
        
    Returns:
        HybridCnnTransformer model
    """
    transformer_type = getattr(args, 'transformer_type', 'deformable')
    window_size = getattr(args, 'window_size', 7)
    num_encoder_layers = getattr(args, 'num_encoder_layers', 6)
    
    model = HybridCnnTransformer(
        input_c=getattr(args, 'input_c', 3),
        c=getattr(args, 'init_channels', 16),
        num_classes=getattr(args, 'num_classes', 1),
        meta_node_num=getattr(args, 'meta_node_num', 4),
        layers=getattr(args, 'layers', 7),
        dp=getattr(args, 'dropout', 0),
        use_sharing=getattr(args, 'use_sharing', True),
        double_down_channel=getattr(args, 'double_down_channel', True),
        use_softmax_head=getattr(args, 'use_softmax_head', False),
        switches_normal=switches_normal,
        switches_down=switches_down,
        switches_up=switches_up,
        early_fix_arch=early_fix_arch,
        gen_max_child_flag=gen_max_child_flag,
        random_sample=random_sample,
        transformer_type=transformer_type,
        window_size=window_size,
        num_encoder_layers=num_encoder_layers,
    )
    
    return model


# =============================================================================
# Backward Compatibility Aliases
# =============================================================================

# For backward compatibility with old code
hybridCnnTrans = HybridCnnTransformer
hybridCnnTransDynamic = HybridCnnTransformer
HybridCnnTransformerSwitchable = HybridCnnTransformer


# =============================================================================
# Main for Testing
# =============================================================================

if __name__ == "__main__":
    print("Testing HybridCnnTransformer...")
    
    normal_num_ops = len(CellPos)
    down_num_ops = len(CellLinkDownPos)
    up_num_ops = len(CellLinkUpPos)
    
    switches_normal = []
    switches_down = []
    switches_up = []
    for i in range(14):
        switches_normal.append([True] * normal_num_ops)
    for i in range(14):
        switches_down.append([True] * down_num_ops)
    for i in range(14):
        switches_up.append([True] * up_num_ops)
    
    # Test different transformer types
    for trans_type in ['deformable', 'swin', 'both']:
        print(f"\n{'='*60}")
        print(f"Testing transformer_type='{trans_type}'")
        print(f"{'='*60}")
        
        try:
            model = HybridCnnTransformer(
                input_c=3, c=16, num_classes=1, meta_node_num=4, layers=7, dp=0,
                use_sharing=True, double_down_channel=True, use_softmax_head=False,
                switches_normal=switches_normal, switches_down=switches_down, 
                switches_up=switches_up,
                transformer_type=trans_type
            )
            
            x = torch.FloatTensor(torch.ones(1, 3, 256, 256))
            target = torch.FloatTensor(torch.ones(1, 1, 256, 256))
            criterion = nn.BCEWithLogitsLoss()
            
            model.eval()
            with torch.no_grad():
                ress = model(x, target, criterion)
                for idx, res in enumerate(ress):
                    print(f"  Output {idx}: {res.shape}")
            
            print(f"  Genotype: {model.genotype()}")
            print(f"  Complexity: {model.get_current_complexity()}")
            print(f"  SUCCESS!")
            
        except Exception as e:
            print(f"  FAILED: {e}")
    
    print(f"\n{'='*60}")
    print("Testing complete!")
