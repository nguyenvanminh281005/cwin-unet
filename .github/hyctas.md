# HyCTAS: Core Idea and Architecture Search Analysis

This document provides a comprehensive summary of the core concepts, methodology, search space design, and implementation details of the repository based on the paper **"HyCTAS: Multi-Objective Hybrid Convolution-Transformer Architecture Search for Real-Time Image Segmentation"** ([arXiv:2403.10413](https://arxiv.org/abs/2403.10413)) and [README.md](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/README.md).

---

## 1. Executive Summary & Core Motivation

### The Dilemma in Real-Time Segmentation
Real-time image segmentation requires models to preserve fine spatial details while simultaneously capturing broad global context under strict inference latency and memory budgets:
1. **High-Resolution Representation vs. Compute**: Architectures like HRNet maintain parallel multi-resolution branches throughout the network to avoid spatial loss from aggressive downsampling, but they incur substantial computational overhead.
2. **Transformers vs. Efficiency**: Vision Transformers (ViTs) provide unrestricted global receptive fields via multi-head self-attention. However, self-attention incurs quadratic computational and memory complexity $\mathcal{O}(H^2 W^2)$, making direct replacement of convolutions in high-resolution streams impractical.
3. **Manual Design Limitations**: Manually determining *where*, *at which resolution*, and *how frequently* to insert self-attention layers alongside convolutions is labor-intensive, error-prone, and hardware-dependent. Most existing hybrid NAS methods are restricted to single-path or single-resolution backbones and optimize for a single target, yielding only one architecture per search run.

### The HyCTAS Solution
**HyCTAS (Hybrid Convolutional-Transformer Architecture Search)** introduces a unified **multi-target, multi-branch supernet** combined with a **multi-objective evolutionary algorithm (NSGA-II)**. It automatically searches for the optimal hybrid placement of lightweight convolutions and memory-efficient self-attention across parallel multi-resolution branches. In a **single search run**, HyCTAS discovers an **approximate Pareto-optimal front** of models balancing segmentation accuracy ($\text{mIoU}$) and hardware inference speed ($\text{latency} / \text{FPS}$, $\text{FLOPs}$, or parameters) without requiring ImageNet pretraining.

```mermaid
flowchart TD
    subgraph S1["Stage 1: Multi-Branch Supernet Training"]
        A["Input Image"] --> B["Stem Network (Stride 1/8)"]
        B --> C["Multi-Branch Supernet (Strides 1/8, 1/16, 1/32)"]
        C --> D["Biased Subnet Sampling (ρ1=0.2, ρ2=0.3, ρ3=0.5)"]
        D --> E["Shared Weight Optimization (OHEM Loss + AMP)"]
    end

    subgraph S2["Stage 2: Multi-Objective Search (NSGA-II)"]
        E --> F["Loaded Supernet Weights"]
        F --> G["Population Sampling & Crossover/Mutation"]
        G --> H["Constraint Verification (Branch, Downsampling, Skip)"]
        H --> I["BN Statistics Recalibration"]
        I --> J["Proxy Evaluation: mIoU vs. Hardware Latency"]
        J --> K["Non-Dominated Sorting & Crowding Distance"]
        K --> L["Approximate Pareto Frontier"]
    end

    subgraph S3["Stage 3: Training From Scratch"]
        L --> M["HyCTAS-S (1-Branch, Fast: 159 FPS)"]
        L --> N["HyCTAS-M (2-Branch, Balanced: 88 FPS, 77.1% mIoU)"]
        L --> O["HyCTAS-L (3-Branch, High Accuracy: 80.9% mIoU)"]
    end
```

---

## 2. HyCTAS Search Space Architecture

The search space preserves the multi-resolution, multi-branch philosophy of HRNet while adding modular flexibility. It operates over three spatial strides: $S = \{1/8, 1/16, 1/32\}$. (The $1/4$ stride is handled in the stem and early fusion to prevent quadratic memory explosion with attention).

### 2.1 Cells vs. Nodes
The supernet decouples operator selection from topological routing:
- **Searchable Cells ($C$)**: Located at each layer and branch resolution. Each cell chooses an operation from the primitive set (lightweight convolution vs. memory-efficient self-attention vs. identity/skip) and selects channel multipliers via slimmable convolutions.
- **Searchable Nodes ($N$)**: Positioned between consecutive layers to act as binary routing and fusion gates. A node decides whether to pass features through, drop incoming edges, or fuse with sibling branches (via bilinear upsampling/downsampling, concatenation, and a $3 \times 3$ convolution).

Implemented in [`search/model_search.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/model_search.py):
- [`Cell`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/model_search.py#L51-L82): Manages searchable operations inside a specific scale stream.
- [`MixedOp`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/model_search.py#L17-L50): Dynamically executes candidate primitives and applies channel pruning ratios.
- [`Network_Multi_Path`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/model_search.py#L83-L150): Encodes the full supernet architecture across all scales and layers.

### 2.2 Searchable Primitive Modules
Defined in [`search/genotypes.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/genotypes.py#L5-L11) and [`search/operations.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/operations.py#L1068-L1076):

| Primitive Name | Class Implementation | Description & Efficiency Strategy |
| :--- | :--- | :--- |
| `'skip'` | [`FactorizedReduce`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/operations.py#L605-L716) | Identity shortcut or factorized channel/stride reduction. |
| `'conv'` | `BasicResidual1x` | Standard single-residual $3 \times 3$ convolution block. |
| `'conv_downup'` | `BasicResidual_downup_1x` | Lightweight convolution with downsampling-upsampling path + $1 \times 1$ parallel detail-preserving branch. |
| `'conv_2x_downup'` | [`BasicResidual_downup_2x`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/operations.py#L479-L604) | Two-stage residual lightweight convolution. |
| `'sa'` | [`Self_Attn`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/operations.py#L832-L1014) | Memory-efficient multi-head self-attention bottleneck. |

#### Design of Efficient Modules:
1. **Lightweight Convolution Module** ([`BasicResidual_downup_2x`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/operations.py#L479-L604)):
   - Bilinearly downsamples feature maps to lower resolution before applying $3 \times 3$ convolutions, significantly reducing FLOPs.
   - Bilinearly upsamples back to original resolution and adds a **parallel $1 \times 1$ convolution branch** from the input to prevent the severe spatial detail loss typical of zoomed or dilated convolutions.
2. **Memory-Efficient Self-Attention Module** ([`Self_Attn`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/operations.py#L832-L1014)):
   - **Removes Feed-Forward Network (FFN)**: Employs only the self-attention layer to eliminate heavy parameter and FLOP overhead.
   - **Channel Bottleneck Sandwich**: Applies $1 \times 1$ convolutions to aggressively reduce channel dimensions before self-attention and restore them afterward.
   - **Exact Dot-Product**: Retains true dot-product attention ([`ATT`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/operations.py#L1015-L1064)) rather than linear approximations, ensuring high representation capability within a constrained memory budget.
   - **Residual Bypass**: Includes a parallel $1 \times 1$ shortcut connection to preserve uncompressed residual features.

### 2.3 Dynamic Feature Aggregation Head
Because the search explores subnets with varying numbers of branches (1 to 3) and exit strides, the output shape is dynamic. The aggregation head adapts using:
1. A slimmable $1 \times 1$ convolution ([`USConv2d`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/slimmable_ops.py)) to standardize channel depth.
2. Bilinear upsampling to the highest active resolution.
3. Concatenation and a final $3 \times 3$ fusion convolution.
4. Pre-built heads covering all 6 potential output combinations $\theta \in \{(8), (16), (32), (8, 16), (8, 32), (8, 16, 32)\}$.

---

## 3. Two-Stage NAS Methodology

HyCTAS adopts a two-stage Single-Path One-Shot (SPOS) optimization framework:

### Stage 1: Supernet Training with Biased Prior Distribution
In the first stage, supernet weights $W$ are optimized:
$$W^* = \arg\min_W \mathcal{L}_{\text{train}}(\mathcal{N}(\mathcal{A}, W))$$
During each step, a candidate subnet is randomly sampled:
- **Biased Branch Sampling**: Sub-networks with more branches encapsulate sub-networks with fewer branches. To ensure balanced training across multi-resolution paths, the sampling probability increases with branch count:
  $$\rho_1 < \rho_2 < \rho_3 \quad (\rho_1 = 0.2, \; \rho_2 = 0.3, \; \rho_3 = 0.5)$$
  Implemented in [`search/train_search.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/train_search.py#L248-L255).
- **Slimmable Convolutions**: Width ratios are dynamically sampled from `width_mult_list = [0.5, 0.75, 1.0]`.
- **Training Setup**: Trained on Cityscapes with Online Hard Example Mining ([`ProbOhemCrossEntropy2d`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/train_search.py#L34)) and Automatic Mixed Precision (`apex.amp`).

### Stage 2: Multi-Objective Evolutionary Search (NSGA-II)
After supernet pretraining, weights $W^*$ remain frozen. The architecture search is framed as a multi-objective optimization problem (MOP):
$$\max_{\alpha \in \mathcal{A}} \; y = f(\alpha) = (f_{\text{mIoU}}(\alpha), \; -f_{\text{latency}}(\alpha)) \quad \text{s.t.} \quad e(\alpha) \le 0$$

Implemented in [`search/ea_pymoo1path.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/ea_pymoo1path.py), [`search/ea_pymoo2path.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/ea_pymoo2path.py), and [`search/ea_pymoo3path.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/ea_pymoo3path.py):
1. **Search Algorithm**: NSGA-II (`pymoo`) with population size 40 over 20 generations (800 evaluations per branch configuration, 2,400 total).
2. **Genetic Operations**:
   - One-point crossover ($p_c = 0.9$) at the branch-level topology.
   - Categorical bit-flip mutation ($p_m = 1/n_{\text{var}}$) over candidate operators and widths.
3. **Architectural Constraints ($e(\alpha) \le 0$)**:
   - Number of active branches $> 0$.
   - Unique downsampling layer positions across multiple branches.
   - Skip connections forbidden at downsampling locations.
   - The final layer cannot be a downsample.
   - Strict GPU memory and latency bound filtering ($S_{\text{min}} \le \text{latency} \le S_{\text{max}}$).
4. **Reliable Proxy Evaluation**:
   - **BatchNorm Recalibration**: Recalculates running mean and variance on 1,000 training images before proxy evaluation to address weight-sharing BN bias ([`set_bn`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/search/ea_pymoo1path.py#L382-L399)).
   - **Direct Hardware Latency**: Measured using PyTorch CUDA events with batch size 1 at deployment resolution ($1024 \times 2048$ for Cityscapes).
   - High correlation between proxy supernet performance and train-from-scratch mIoU (Kendall's $\tau = 0.51$, Pearson's $\rho = 0.70$).

---

## 4. Key Findings: Emerging Attention Patterns

The multi-objective search uncovered clear, automated structural patterns regarding the placement of self-attention across different branch topologies:

```
Single-Branch Architecture (e.g. HyCTAS-S):
[Input] -> [Stem] -> [High-Resolution SA Cells] -> [Conv Cells] -> [Output]
(Places Attention early/at higher resolution to maximize receptive field when depth/branches are limited)

Multi-Branch Architecture (e.g. HyCTAS-L):
Stream 1/8:  [Conv] ---------> [Conv] ---------> [Conv] ---------> [Fusion]
Stream 1/16: [Conv] ---------> [Conv] ---------> [SA Cell] ------> [Fusion]
Stream 1/32: [Conv] ---------> [SA Cell] ------> [SA Cell] ------> [Fusion]
(Places Attention in deeper/lower-resolution streams to act as a cross-scale global feature aggregator)
```

- **In 1-Branch Subnets**: Self-attention is preferred at **shallower / higher-resolution stages**, where expanding the receptive field early provides the greatest boost in accuracy.
- **In 3-Branch Subnets**: Self-attention is selected at **deeper stages and lower resolutions**, functioning as a powerful global contextual aggregator across scales while avoiding excessive high-resolution memory overhead.

---

## 5. Model Family & Empirical Performance

The search discovered three landmark architectures on the Pareto front, trained **from scratch without ImageNet pretraining**:

| Model | Branches | Cityscapes val mIoU | Test mIoU | FLOPs | Params | Speed (RTX 3090, 1024x2048) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HyCTAS-S** | 1 | 72.3% | 73.0% | 13.0G | 1.5M | **159.2 FPS** |
| **HyCTAS-M** | 2 | 77.1% | 75.7% | 29.4G | 2.4M | **87.8 FPS** |
| **HyCTAS-L** | 3 | **80.9%** | **79.4%** | 527.0G | 43.2M | **12.4 FPS** |

### Benchmark Highlights
- **Real-Time Regime ($\ge 100\text{ FPS}$)**: HyCTAS-S establishes state-of-the-art accuracy (72.3% mIoU) at 159.2 FPS with only 1.5M parameters.
- **Balanced Regime**: HyCTAS-M outperforms BiSeNet, Fast-SCNN, and FasterSeg (+4.2% test mIoU) while running at 87.8 FPS. It beats HRNetV2-W18-Small-v1 by +6.8% mIoU at similar parameter count.
- **High-Accuracy Regime**: HyCTAS-L achieves 80.9% mIoU from scratch, surpassing Auto-DeepLab (+0.6%) and human-crafted HRNetV2-W40 (+0.7%) while saving ~100G FLOPs.
- **Generalization**: Without architecture retuning, the searched models transfer effectively to **ADE20K** (HyCTAS-L achieves 44.9% mIoU at 71.8 FPS) and **COCO Panoptic Segmentation** (HyCTAS-L achieves 35.4% PQ at 63.9 FPS).

---

## 6. Repository Layout & Workflow Quick Reference

```
hyctas/
├── configs/                  # Training & evaluation configuration files
├── dataloaders/              # Dataset loaders (Cityscapes, ADE20K, COCO)
├── search/                   # Neural Architecture Search codebase
│   ├── config_search.py      # Search hyperparameters, paths, and resolution settings
│   ├── genotypes.py          # Candidate primitive operator definitions
│   ├── operations.py         # Custom operations (BasicResidual_downup, Self_Attn, etc.)
│   ├── slimmable_ops.py      # Slimmable conv and BN layers for variable widths
│   ├── model_search.py       # Supernet architecture definition (Cell, MixedOp, Network)
│   ├── train_search.py       # Stage 1: Supernet pretraining script
│   ├── ea_pymoo1path.py      # Stage 2: NSGA-II search for 1-branch architectures
│   ├── ea_pymoo2path.py      # Stage 2: NSGA-II search for 2-branch architectures
│   ├── ea_pymoo3path.py      # Stage 2: NSGA-II search for 3-branch architectures
│   ├── model_seg.py          # Decoded standalone model generator
│   └── operations_seg.py     # Standalone operations for retraining/inference
├── tools/                    # Utility scripts, dataset indexing, and metric evaluators
├── train/                    # Stage 3: Train-from-scratch scripts
│   ├── train.py              # Multi-GPU training script using Detectron2 pipeline
│   └── test.py               # Evaluation script for mIoU, PQ, and latency
└── README.md                 # Setup, pretraining, search, and evaluation instructions
```

### Execution Flow
1. **Pretrain Supernet**:
   ```bash
   cd search
   CUDA_VISIBLE_DEVICES=0 python train_search.py --epochs 120 --bs 4 --save ep120_sk50_jp40_bs4
   ```
2. **Multi-Objective Evolutionary Search (e.g. 2-Branch for Latency)**:
   ```bash
   CUDA_VISIBLE_DEVICES=0 python ea_pymoo2path.py \
     --resume ../OUTPUT/ep120_sk50_jp40_bs4/weights.pth.tar \
     --save_dir ./search_2path_latency \
     --target 0
   ```
3. **Train Discovered Architecture From Scratch**:
   ```bash
   cd train
   python -m torch.distributed.launch --nproc_per_node=8 train.py \
     --world_size 8 --seed 12367 --config ../configs/cityscapes/semantic.yaml
   ```
