# CWIN-UNet: Framework Core Idea and Neural Architecture Search Analysis

This document outlines the core architecture, research rationale, search space design, and mathematical foundations of the **CWIN-UNet (Hybrid CNN-Transformer U-Net)** framework based on [`cwin/train.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/train.py), [`cwin/nas_model/hybrid_cnn_trans.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py), [`utils/pareto_optimization.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/utils/pareto_optimization.py), and associated research specifications.

---

## 1. Executive Summary & Core Motivation

### 1.1 The Challenge in Medical Image Segmentation
Medical image segmentation (e.g., polyp detection in colonoscopy, organ segmentation in CT/MRI, infection masks) faces two contradictory architectural requirements:
1. **Local Boundary & Detail Sensitivity**: Capturing fine-grained micro-structures, ambiguous lesion contours, and sharp organ margins requires high spatial resolution and localized receptive fields typically provided by Convolutional Neural Networks (CNNs).
2. **Global Context & Long-Range Dependencies**: Disambiguating homogeneous tissue backgrounds, variable organ sizes, and multi-focal lesions requires global contextual reasoning typically modeled by Vision Transformers (ViTs).
3. **Hardware & Resource Constraints**: Pure transformer models (or naive hybrid approaches) suffer from quadratic complexity $\mathcal{O}(H^2W^2)$, heavy parameter counts, and excessive GPU latency, making them impractical in clinical workflows. Furthermore, manually deciding **where** (which encoder-decoder skip connections) and **how** (which transformer configuration and cell operators) to inject attention is labor-intensive and sub-optimal.
4. **Severe Class Imbalance**: Target lesions often occupy under 1–5% of the total pixel volume. Naive loss functions lead models to collapse into predicting all-background masks.

### 1.2 The CWIN-UNet Solution
**CWIN-UNet** is a gradient-based **Differentiable Neural Architecture Search (DNAS)** framework designed to discover an optimal, lightweight **Hybrid CNN-Transformer U-Net** on a multi-objective Pareto front. 

Rather than adopting a fixed hybrid topology or a uniform attention replacement, CWIN-UNet searches simultaneously across three orthogonal dimensions:
- **Macro Architecture**: Dynamic U-Net encoder-decoder topology with searchable long-range Transformer skip connections (deciding ON/OFF activation per resolution level).
- **Transformer Space**: Per-connection choice of attention mechanism (Deformable Attention vs. Swin Window-based Attention) and internal transformer capacity (`d_model`, `n_head`, `d_ff`, `expansion`).
- **Micro Architecture (Cells)**: Searchable DAG-based Normal, Downsampling, and Upsampling CNN cells populated with modern lightweight operators (**MBConv**, **LFE Block**, dilated and depthwise convolutions).
- **Multi-Objective Pareto Engine (Pareto V2)**: Joint gradient-based optimization over **Accuracy** ($f_1$), **Differentiable Hardware Complexity** ($f_2$ via an analytical Lookup Table), and **Structural Decisiveness / Anti-Spam Diversity** ($f_3$).

```mermaid
flowchart TD
    subgraph Input["Input Data"]
        IMG["Medical Image (e.g. 3 x 256 x 256)"]
    end

    subgraph Macro["Macro U-Net with Searchable Transformer Bridges"]
        STEM["Stem Layers (H/2, W/2)"]
        ENC1["Encoder Cell 1 (H/4, W/4)"]
        ENC2["Encoder Cell 2 (H/8, W/8)"]
        BTL["Bottleneck Cell 3 (H/16, W/16)"]
        DEC2["Decoder Cell 4 (H/8, W/8)"]
        DEC1["Decoder Cell 5 (H/4, W/4)"]
        DEC0["Decoder Cell 6 (H/2, W/2)"]

        STEM --> ENC1 --> ENC2 --> BTL --> DEC2 --> DEC1 --> DEC0

        T0{{"Transformer Bridge 0 (H/2)"}}
        T1{{"Transformer Bridge 1 (H/4)"}}
        T2{{"Transformer Bridge 2 (H/8)"}}

        STEM -.->|"α_conn[0], α_cfg[0]"| T0 -.->|"+ trans_skip_0"| DEC0
        ENC1 -.->|"α_conn[1], α_cfg[1]"| T1 -.->|"+ trans_skip_1"| DEC1
        ENC2 -.->|"α_conn[2], α_cfg[2]"| T2 -.->|"+ trans_skip_2"| DEC2
    end

    subgraph Micro["Micro Cell Architecture (14 Edges / Cell)"]
        OPS["Candidate Pool:<br/>MBConv, LFE Block, Conv, DilConv, DepConv, CWeight, Identity, None"]
    end

    subgraph Pareto["Multi-Objective Pareto Optimization Engine"]
        F1["f1: Task Segmentation Error<br/>(WeightedBCEDiceLoss / DiceLoss)"]
        F2["f2: Hardware Complexity (LUT)<br/>(log(1 + Expected_FLOPs) & Params)"]
        F3["f3: Decisiveness & Anti-Spam<br/>(Connection Entropy + Intra-node Orthogonality)"]
        
        SCALAR["Pareto Scalarization<br/>(Logarithmic / Augmented Tchebycheff)"]
        F1 --> SCALAR
        F2 --> SCALAR
        F3 --> SCALAR
    end

    IMG --> STEM
    Micro -.-> Macro
    Macro --> Pareto
```

---

## 2. Search Space Formulation

The architecture space is formally divided into macro-level transformer skip bridges and micro-level CNN cells.

### 2.1 Macro U-Net & Searchable Transformer Bridges
In a typical $L$-layer U-Net (e.g., $L=7$ layers, depth $D=4$), the encoder and decoder stages have matching spatial resolutions:
- Connection $0$: Stride $1/2$ (Scale $128 \times 128$, input channels $C = 64$) $\to$ fuses into Decoder layer 6.
- Connection $1$: Stride $1/4$ (Scale $64 \times 64$, input channels $C = 128$) $\to$ fuses into Decoder layer 5.
- Connection $2$: Stride $1/8$ (Scale $32 \times 32$, input channels $C = 256$) $\to$ fuses into Decoder layer 4.

Implemented in [`cwin/nas_model/hybrid_cnn_trans.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py):
1. **Connection Activation ($\alpha_{\text{conn}}$)**:
   - Parameterized by [`alphas_transformer_connections`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py#L479-L482) of shape $[K, 2]$, where $K = (L - 1) / 2$.
   - Index 0 represents **OFF** (standard or zero skip), and Index 1 represents **ON** (active transformer).
   - During search, gates are sampled differentiably using Gumbel-Softmax or Softmax with temperature $\tau$:
     $$w_{\text{trans}, i} = \text{Gumbel-Softmax}(\alpha_{\text{conn}, i}, \tau)$$
2. **Transformer Configuration Selection ($\alpha_{\text{cfg}}$)**:
   - Parameterized by [`alphas_transformer_configs`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py#L485-L488) of shape $[K, 4]$, choosing from [`TRANSFORMER_CONFIG_CHOICES`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py#L60-L65):
     - **Config 0 (Ultra-light)**: $d_{\text{model}} = 32, \; n_{\text{head}} = 2, \; \text{expansion} = 2, \; d_{\text{ff}} = 64$
     - **Config 1 (Light)**: $d_{\text{model}} = 64, \; n_{\text{head}} = 4, \; \text{expansion} = 4, \; d_{\text{ff}} = 256$
     - **Config 2 (Medium)**: $d_{\text{model}} = 128, \; n_{\text{head}} = 4, \; \text{expansion} = 4, \; d_{\text{ff}} = 512$
     - **Config 3 (Large)**: $d_{\text{model}} = 256, \; n_{\text{head}} = 8, \; \text{expansion} = 4, \; d_{\text{ff}} = 1024$
3. **Switchable Transformer Mechanism ($\alpha_{\text{type}}$)**:
   - When `--transformer_type both` is set, [`alphas_transformer_type`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py#L492-L498) searches between:
     - **Deformable Attention (KSTM)**: Global sparse attention with learnable reference sampling points.
     - **Swin Transformer**: Shifted local window-based multi-head self-attention.

### 2.2 Micro Cell Architecture & Modernized Candidate Pool
Each cell is structured as a Directed Acyclic Graph (DAG) with 2 input nodes, 4 intermediate meta-nodes ($\sum_{i=0}^3 (2+i) = 14$ edges), and an output node formed by concatenating intermediate states.

Defined in [`cwin/operations.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/operations.py#L6-L38) and [`cwin/genotypes.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/genotypes.py):

| Cell Type | Primitives Count | Candidate Operators | Key Features |
| :--- | :---: | :--- | :--- |
| **Normal Cell** | 8 | `none`, `identity`, `cweight`, `dil_conv`, `dep_conv`, `conv`, **`mbconv`**, **`lfe_block`** | Maintains spatial resolution; mixes local detail and residual expansion. |
| **Down Cell** | 6 | `max_pool`, `down_cweight`, `down_dil_conv`, `down_dep_conv`, `down_conv`, **`down_mbconv`** | Stride=2 downsampling; preserves boundary cues while halving spatial grid. |
| **Up Cell** | 5 | `up_cweight`, `up_dep_conv`, `up_conv`, `up_dil_conv`, **`up_mbconv`** | Transposed convolution / stride=2 upsampling; restores spatial resolution. |

#### Modern Additions to the Candidate Pool:
- **`mbconv` (Mobile Inverted Bottleneck Convolution)**: Combines $1\times 1$ pointwise expansion $\to$ $3\times 3$ Depthwise Separable Conv $\to$ linear $1\times 1$ projection with residual connection. Saves $>70\%$ parameters compared to standard $3\times 3$ convolutions while providing high expressiveness.
- **`lfe_block` (Local Feature Extraction from MSLAU-Net)**: Combines $3\times 3$ Depthwise Positional Encoding + $1\times 1$ Conv + $5\times 5$ Depthwise Conv (for enlarged receptive field) + Convolutional MLP (`CMlp`). Specifically tailored for capturing subtle medical lesion boundaries.

---

## 3. Multi-Objective Differentiable Pareto Optimization (Pareto V2)

The core optimization logic is implemented in [`utils/pareto_optimization.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/utils/pareto_optimization.py) and executed within [`cwin/train.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/train.py#L716-L737).

The search minimizes a 3-objective vector:
$$\min_{\alpha} \quad \mathbf{F}(\alpha) = \big[f_1(\alpha), \; f_2(\alpha), \; f_3(\alpha)\big]$$

```mermaid
graph LR
    subgraph F1["f1: Accuracy / Task Loss"]
        DICE["Dice Loss"]
        WBCE["Weighted BCE (Class-Balanced)"]
        DICE & WBCE --> F1_VAL["f1 = Dice_Loss(Y_pred, Y_true)"]
    end

    subgraph F2["f2: Differentiable Hardware Cost"]
        LUT["Analytical Complexity LUT"]
        TRANS_EXP["Expected Trans FLOPs/Params"]
        CNN_EXP["Expected CNN FLOPs/Params"]
        LUT --> TRANS_EXP & CNN_EXP
        TRANS_EXP & CNN_EXP --> F2_VAL["f2 = log(1 + Expected_FLOPs)"]
    end

    subgraph F3["f3: Decisiveness & Anti-Spam"]
        ENT["Transformer Connection Entropy"]
        ORTHO["Cell Intra-Node Orthogonality"]
        CAP["Skip-Connection Capping (≤ 25%)"]
        ENT & ORTHO & CAP --> F3_VAL["f3 = α*Div_Trans + β*AntiSpam_Cells"]
    end

    F1_VAL & F2_VAL & F3_VAL --> LOSS["Scalarized Architecture Loss (a_loss)"]
```

### 3.1 Objective $f_1$: Task Segmentation Error & Handling Extreme Imbalance
$f_1$ is evaluated on the validation queue (`val_queue`) during the architecture step:
$$f_1 = \mathcal{L}_{\text{Dice}}(Y_{\text{pred}}, Y_{\text{true}})$$

To prevent background collapse on imbalanced medical targets (e.g., small polyps), [`WeightedBCEDiceLoss`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/train.py#L210-L223) dynamically weights positive pixels:
$$\text{pos\_weight} = \text{clamp}\left(\frac{1 - \text{fg\_ratio}}{\text{fg\_ratio}}, \; 1.0, \; 100.0\right)$$
where $\text{fg\_ratio} = \text{target.mean()}$. This forces the network to penalize false negatives severely.

### 3.2 Objective $f_2$: Differentiable Analytical Expected Complexity (LUT)
Instead of invoking runtime GPU profiling during training, [`ArchitectureComplexityLUT`](file:///mnt/data/KHTN2023/Research/cwin-unet/utils/pareto_optimization.py#L225-L346) precomputes offline exact FLOPs and parameter counts across all resolutions and candidates:
- **Transformer Scaling Across Stages**:
  - Connection 0 ($128 \times 128$): Highest token count ($N = 16,384$), highest FLOPs.
  - Connection 1 ($64 \times 64$): $1/4$ token count ($N = 4,096$).
  - Connection 2 ($32 \times 32$): $1/16$ token count ($N = 1,024$).
- **Analytical Expectation Over Architectures**:
  $$\text{Expected\_FLOPs}(\alpha) = \sum_{i=0}^{K-1} p_{\text{on}, i} \left(\sum_{k=0}^{3} p_{\text{cfg}, i, k} \cdot \text{LUT}_{\text{trans}}[i, k]\right) + \sum_{e=1}^{14} \sum_{j} p_{\text{cell}, e, j} \cdot \text{LUT}_{\text{cnn}}[e, j] + \text{Stem}$$
  Because $p$ is obtained via Softmax over $\alpha$, the expected complexity is **fully differentiable with respect to $\alpha$**.

#### Penalty Formulations:
- **Dạng B: Logarithmic Penalty (Default when budget $\le 0$)**:
  $$\mathcal{L}_{\text{flop}} = \log(1 + \text{Expected\_FLOPs}), \quad \mathcal{L}_{\text{param}} = \log(1 + \text{Expected\_Params})$$
  Smooth logarithmic gradients prevent hardware penalties from exploding at early iterations or overpowering the task gradient.
- **Dạng A: Target Penalty (When budget $> 0$)**:
  $$\mathcal{L}_{\text{flop}} = \text{ReLU}\left(\frac{\text{Expected\_FLOPs}}{\text{Budget}_{\text{flop}}} - 1\right)^2$$
  Yields exactly zero penalty and zero gradient when under budget, eliminating unwanted creep.

### 3.3 Objective $f_3$: Decisiveness & Cell-Level Anti-Spam Diversity
$f_3$ prevents two common NAS failure modes: indecisive alpha weights ($p \approx 0.5$) and operator monopoly (e.g., cells drowning in `identity` or `none`):
1. **Transformer Connection Differentiation**:
   - Encourages $p_{\text{on}, i} \to \{0, 1\}$ using binary Shannon entropy or variance repulsion.
2. **Cell-Level Anti-Spam & Diversity Regularization** ([`_compute_cell_anti_spam_loss`](file:///mnt/data/KHTN2023/Research/cwin-unet/utils/pareto_optimization.py#L449-L506)):
   - **Intra-Node Pairwise Orthogonality**: Minimizes the Gram matrix overlap $\langle p_u, p_v \rangle$ between incoming edges to the same intermediate node, forcing edges into any node to pick **different** operations.
   - **Cell-Wide Anti-Monopoly**: Minimizes $1 - \frac{H(\bar{p})}{\log(N_{\text{ops}})}$, penalizing the dominance of any single operator across the cell.
   - **Non-Parametric Capping**: Imposes a squared ReLU penalty if non-parametric ops (`identity` + `none` in normal cells, `max_pool` in down cells) exceed a $25\%$ budget.

### 3.4 Multi-Objective Scalarization & Optimization Safeguards
Combined loss is constructed in [`compute_pareto_loss_scalarization`](file:///mnt/data/KHTN2023/Research/cwin-unet/utils/pareto_optimization.py#L734-L780):

$$\mathcal{L}_{\text{arch}} = w_{\text{dice}} f_1 + \gamma(t) \cdot \big(w_{\text{flop}} \mathcal{L}_{\text{flop}} + w_{\text{param}} \mathcal{L}_{\text{param}}\big) + w_{\text{decision}} f_3$$

- **Hardware Penalty Warmup ($\gamma(t)$)**: Ramps up linearly from $0.0 \to 1.0$ over `penalty_warmup_epochs` after `arch_after`. This prevents the heavy transformer cost from slamming alphas at epoch 0 and extinguishing attention connections before weights stabilize.
- **Augmented Tchebycheff Scalarization**:
  $$\mathcal{L}_{\text{arch}} = \max_{i} \{w_i \cdot f_i\} + \rho \sum_{i} f_i$$
  Allows discovery of non-convex segments along the Pareto frontier where linear weighted sums fail.

---

## 4. End-to-End Training and Search Workflow

The execution flow in [`cwin/train.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/train.py) operates as follows:

```
[Start Training]
  │
  ├─ Phase 1: Warmup (Epoch 0 → arch_after, e.g. Epoch 30)
  │    │
  │    └─ Train ONLY network weights (W) on train_queue using SGD.
  │       Alphas are frozen.
  │
  ├─ Phase 2: Bi-Level Differentiable Search (Epoch arch_after → Total Epochs)
  │    │
  │    ├─ Step A: Update weights W on train_queue with SGD.
  │    │
  │    ├─ Step B: Update alphas on val_queue with Adam:
  │    │    ├─ Forward pass with Gumbel-Softmax temperature annealing.
  │    │    ├─ Compute Pareto objectives: f1 (Dice), f2 (LUT FLOPs/Params), f3 (Anti-Spam).
  │    │    └─ Backpropagate scalarized loss into α_normal, α_down, α_up, α_conn, α_cfg.
  │    │
  │    └─ Step C: Late Edge Freezing (_fix_cell_operations)
  │         Only active in final 5 epochs with top1-top2 margin ≥ 0.6 and anti-redundancy checks.
  │
  └─ Phase 3: Genotype Export & Retraining
       │
       ├─ Extract discrete genotype: model.genotype() & argmax transformer configs.
       ├─ Instantiate standalone pruned model (BuildSinglePthPrune_l7).
       ├─ Profile EXACT single-path FLOPs and Params (CPU fallback supported).
       └─ Save discovered_genotype.txt and JSON configs for retrain.py.
```

---

## 5. Comparison: CWIN-UNet vs. HyCTAS

To understand how CWIN-UNet compares to other state-of-the-art hybrid search architectures in the workspace (such as [HyCTAS](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/)):

| Dimension | HyCTAS ([`ref/hyctas/`](file:///mnt/data/KHTN2023/Research/cwin-unet/ref/hyctas/)) | CWIN-UNet ([`cwin/`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/)) |
| :--- | :--- | :--- |
| **Domain** | Real-time natural image semantic & panoptic segmentation (Cityscapes, ADE20K, COCO). | Dense medical image segmentation (colonoscopy polyps, COVID-19 lungs, organ CT/MRI). |
| **Macro Backbone** | Parallel multi-resolution branches (HRNet-style; strides $1/8, 1/16, 1/32$). | Symmetric Encoder-Decoder U-Net with skip connections. |
| **Search Paradigm** | Two-stage: Supernet pretraining (SPOS) + NSGA-II Evolutionary Algorithm. | Single-stage bi-level gradient-based DNAS (Alternating SGD for weights, Adam for alphas). |
| **Attention Search** | Searchable Cell operator choices (`Self_Attn` bottleneck without FFN) placed in streams. | Searchable skip bridges (ON/OFF per scale, Swin vs. Deformable, 4 configuration choices). |
| **Complexity Engine** | Hardware profiling during EA (direct PyTorch CUDA event latency with batch size 1). | Analytical Expected Complexity LUT (differentiable $\log(1 + \text{FLOPs})$ and Params). |
| **Class Imbalance** | Standard Cross-Entropy with OHEM (Online Hard Example Mining). | `WeightedBCEDiceLoss` with dynamic foreground ratio and clamped positive weighting. |
| **Pareto Outcome** | Non-dominated discrete model family (HyCTAS-S, HyCTAS-M, HyCTAS-L) in one EA search. | Single continuous Pareto-guided trajectory with customizable budget/scalarization targets. |

---

## 6. Codebase Architecture Map

### 6.1 Core Modules & Files
- [`cwin/train.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/train.py): Main entry point for architecture search, CLI parsing, bi-level loop, logging, and genotype export.
- [`cwin/nas_model/hybrid_cnn_trans.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py): Unified hybrid supernet model ([`HybridCnnTransformer`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_model/hybrid_cnn_trans.py#L105-L650)) defining architecture parameters $\alpha$ and Gumbel-Softmax forward routing.
- [`cwin/cell.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/cell.py): Defines DAG cells ([`Cell`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/cell.py#L62-L163)) and mixed operations ([`MixedOp`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/cell.py#L15-L61)).
- [`cwin/operations.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/operations.py): Implementation of all CNN candidates (`MBConvOp`, `LFEOp`, `ConvOps`, `CWeightOp`, `PoolingOp`).
- [`cwin/genotypes.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/genotypes.py): Genotype data structure and primitive candidate lists (`CellPos`, `CellLinkDownPos`, `CellLinkUpPos`).
- [`cwin/nas_hybrid_cnn_trans.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_hybrid_cnn_trans.py): Standalone pruned single-path model builder ([`BuildSinglePthPrune_l7`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/nas_hybrid_cnn_trans.py#L250-L601)) for post-search evaluation and retraining.
- [`utils/pareto_optimization.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/utils/pareto_optimization.py): Lookup Table ([`ArchitectureComplexityLUT`](file:///mnt/data/KHTN2023/Research/cwin-unet/utils/pareto_optimization.py#L225-L346)), objectives computation ($f_1, f_2, f_3$), and scalarization functions.
- [`cwin/retrain.py`](file:///mnt/data/KHTN2023/Research/cwin-unet/cwin/retrain.py): Retraining script from scratch using discovered genotypes.

### 6.2 Key CLI Arguments for Search Tuning
```bash
python cwin/train.py \
  --dataset "cvc" \
  --crop_size 256 \
  --layers 7 \
  --epochs 60 \
  --arch_after 30 \
  --loss "weighted_bcedice" \
  --transformer_type "swin" \
  --window_size 7 \
  --num_encoder_layers 6 \
  --pareto_scalarization "logarithmic" \
  --pareto_weight_dice 0.50 \
  --pareto_weight_complexity 0.35 \
  --pareto_weight_param 0.15 \
  --pareto_weight_connection 0.15 \
  --pareto_weight_cell_diversity 0.40 \
  --penalty_warmup_epochs 5 \
  --diversity_loss_type "entropy"
```
