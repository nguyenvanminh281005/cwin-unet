"""
Swin Transformer Block Implementation for Medical Image Segmentation

Based on: "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
Key ideas:
1. W-MSA (Window-based Multi-head Self-Attention): Attention within local windows
2. SW-MSA (Shifted Window MSA): Shifted windows for cross-window connections
3. More efficient than global attention: O(n) vs O(n^2) complexity

Architecture per consecutive block pair:
    z^l = W-MSA(LN(z^{l-1})) + z^{l-1}
    z^l = MLP(LN(z^l)) + z^l
    z^{l+1} = SW-MSA(LN(z^l)) + z^l
    z^{l+1} = MLP(LN(z^{l+1})) + z^{l+1}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition feature map into non-overlapping windows.
    
    Args:
        x: (B, H, W, C) feature map
        window_size: Window size M
    
    Returns:
        windows: (num_windows*B, M, M, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Reverse window partition to feature map.
    
    Args:
        windows: (num_windows*B, M, M, C)
        window_size: Window size M
        H, W: Height and width of original feature map
    
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """
    Window-based Multi-head Self-Attention (W-MSA) with relative position bias.
    
    Supports both regular and shifted windows.
    """
    
    def __init__(self, dim: int, window_size: Tuple[int, int], num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0., proj_drop: float = 0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Mh, Mw)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        # Relative position bias table
        # (2*Mh-1) * (2*Mw-1), num_heads
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        
        # Get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # 2, Mh, Mw
        coords_flatten = torch.flatten(coords, 1)  # 2, Mh*Mw
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Mh*Mw, Mh*Mw
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Mh*Mw, Mh*Mw, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Mh*Mw, Mh*Mw
        self.register_buffer("relative_position_index", relative_position_index)
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (num_windows*B, M*M, C)
            mask: (num_windows, M*M, M*M) or None
        
        Returns:
            (num_windows*B, M*M, C)
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B_, num_heads, N, head_dim)
        
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))  # (B_, num_heads, N, N)
        
        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1
        )  # (M*M, M*M, num_heads)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # (num_heads, M*M, M*M)
        attn = attn + relative_position_bias.unsqueeze(0)
        
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """MLP module used in Swin Transformer."""
    
    def __init__(self, in_features: int, hidden_features: Optional[int] = None,
                 out_features: Optional[int] = None, act_layer: nn.Module = nn.GELU,
                 drop: float = 0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """
    Single Swin Transformer Block.
    
    Applies either W-MSA (window_size shift=0) or SW-MSA (shifted window).
    
    Structure:
        x = W-MSA/SW-MSA(LN(x)) + x
        x = MLP(LN(x)) + x
    """
    
    def __init__(self, dim: int, num_heads: int, window_size: int = 7,
                 shift_size: int = 0, mlp_ratio: float = 4.,
                 qkv_bias: bool = True, drop: float = 0., attn_drop: float = 0.,
                 drop_path: float = 0., act_layer: nn.Module = nn.GELU,
                 norm_layer: nn.Module = nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in [0, window_size)"
        
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(window_size, window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )
        
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        
        self.H = None
        self.W = None
    
    def create_mask(self, x: torch.Tensor, H: int, W: int) -> Optional[torch.Tensor]:
        """Create attention mask for SW-MSA."""
        if self.shift_size == 0:
            return None
        
        # Calculate attention mask for SW-MSA
        img_mask = torch.zeros((1, H, W, 1), device=x.device)  # 1, H, W, 1
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        
        mask_windows = window_partition(img_mask, self.window_size)  # nW, M, M, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        
        return attn_mask
    
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: (B, H*W, C)
            H, W: Spatial dimensions
        
        Returns:
            (B, H*W, C)
        """
        B, L, C = x.shape
        assert L == H * W, f"Input feature has wrong size: {L} vs {H*W}"
        
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        
        # Pad feature maps to multiples of window size
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = x.shape
        
        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x
        
        # Create attention mask
        attn_mask = self.create_mask(shifted_x, Hp, Wp)
        
        # Partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, M, M, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # nW*B, M*M, C
        
        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)  # nW*B, M*M, C
        
        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)  # B, Hp, Wp, C
        
        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        
        # Remove padding
        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()
        
        x = x.view(B, H * W, C)
        
        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        
        return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class SwinTransformerEncoder(nn.Module):
    """
    Swin Transformer Encoder consisting of multiple Swin Transformer Blocks.
    
    Following the paper: blocks come in pairs (W-MSA, SW-MSA)
    """
    
    def __init__(self, d_model: int = 256, nhead: int = 8, num_layers: int = 6,
                 window_size: int = 7, mlp_ratio: float = 4., qkv_bias: bool = True,
                 drop: float = 0., attn_drop: float = 0., drop_path: float = 0.1,
                 norm_layer: nn.Module = nn.LayerNorm):
        super().__init__()
        
        self.d_model = d_model
        self.num_layers = num_layers
        self.window_size = window_size
        
        # Build blocks in pairs (W-MSA + SW-MSA)
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            shift_size = 0 if (i % 2 == 0) else window_size // 2
            block = SwinTransformerBlock(
                dim=d_model,
                num_heads=nhead,
                window_size=window_size,
                shift_size=shift_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path,
            )
            self.blocks.append(block)
        
        self.norm = norm_layer(d_model)
    
    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Args:
            x: (B, H*W, C)
            H, W: Spatial dimensions
        
        Returns:
            (B, H*W, C)
        """
        for block in self.blocks:
            x = block(x, H, W)
        x = self.norm(x)
        return x


class SwinTransformerWrapper(nn.Module):
    """
    Wrapper to match DeformableTransformer interface.
    
    Input: List of feature maps [(B, C, H, W), ...]
    Output: (B, H*W, C) transformer output
    """
    
    def __init__(self, d_model: int = 256, nhead: int = 8, num_encoder_layers: int = 6,
                 dim_feedforward: int = 1024, dropout: float = 0.1, 
                 activation: str = "gelu", num_feature_levels: int = 1,
                 window_size: int = 7, enc_n_points: int = 4):
        super().__init__()
        
        self.d_model = d_model
        
        # Calculate MLP ratio from d_ff
        mlp_ratio = dim_feedforward / d_model
        
        self.encoder = SwinTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            drop=dropout,
            attn_drop=dropout,
            drop_path=dropout,
        )
        
        # Level embedding (for multi-scale if needed)
        self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))
        nn.init.normal_(self.level_embed)
    
    def forward(self, srcs: list, masks: list, pos_embeds: list) -> torch.Tensor:
        """
        Match DeformableTransformer interface.
        
        Args:
            srcs: List of feature maps [(B, C, H, W), ...]
            masks: List of masks [(B, H, W), ...]
            pos_embeds: List of position embeddings [(B, C, H, W), ...]
        
        Returns:
            memory: (B, H*W, C)
        """
        # For single level input
        src = srcs[0]
        pos_embed = pos_embeds[0]
        
        B, C, H, W = src.shape
        
        # Flatten and add position embedding
        src = src.flatten(2).transpose(1, 2)  # (B, H*W, C)
        pos_embed = pos_embed.flatten(2).transpose(1, 2)  # (B, H*W, C)
        
        # Add level embedding and position embedding
        src = src + pos_embed + self.level_embed[0].view(1, 1, -1)
        
        # Apply Swin Transformer
        memory = self.encoder(src, H, W)
        
        return memory


def build_swin_transformer(d_model: int = 256, nhead: int = 8, num_encoder_layers: int = 6,
                           dim_feedforward: int = 1024, dropout: float = 0.1,
                           window_size: int = 7) -> SwinTransformerWrapper:
    """
    Build Swin Transformer with standard interface.
    
    Args:
        d_model: Hidden dimension
        nhead: Number of attention heads
        num_encoder_layers: Number of transformer layers
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
        window_size: Window size for local attention
    
    Returns:
        SwinTransformerWrapper module
    """
    return SwinTransformerWrapper(
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_encoder_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        window_size=window_size,
    )
