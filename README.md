# Hybrid NAS UNet Based Medical Image Segmentation

This repository implements a novel hybrid search space for Neural Architecture Search (NAS) to discover optimized architectures combining Convolutional Neural Networks (CNNs) and Transformers for medical image segmentation. The framework is designed to discover flexible, high-performing architectures tailored to various medical imaging datasets.

---

## 🌟 Key Features

*   **Novel Hybrid Search Space**: Integrates the local feature extraction capability of CNNs with the global context modeling of Transformers (Deformable and Swin Transformers).
*   **Automated Architecture Discovery (NAS stage)**: Utilizes differentiable NAS to automatically search for optimal cell architectures and transformer connections.
*   **Multi-Dataset Versatility**: Out-of-the-box support for popular medical imaging datasets: **ACDC, CVC-ClinicDB, CHAOS, COVID-19 CT, and ISIC2018**.
*   **Pareto Optimization**: Optimizes performance (Dice/mIoU) while balancing model complexity (Parameters and FLOPs) and connectivity constraints.
*   **Advanced Visualizations**: Comprehensive built-in tools for:
    *   Plotting discovered cell genotypes.
    *   Visualizing feature maps at various stages.
    *   Generating prediction vs. ground truth mask overlays.
*   **Robust Framework**: Fully implemented in PyTorch, ensuring high flexibility, extensibility, and seamless GPU acceleration.

---

## 💻 Environment Setup

### Prerequisites
*   **OS**: Linux (recommended)
*   **Python**: `3.10.19`
*   **CUDA**: `12.1` or `11.8`
*   **Hardware**: A GPU with at least 6GB VRAM (e.g., NVIDIA RTX 4050/4060) is recommended. The development and baseline experiments were conducted on an NVIDIA GPU with 16GB VRAM.

### Installation Steps

#### 1. Clone the Repository
```bash
git clone https://github.com/uit-iec/2023_Hybrid-NAS-UNet-based-in-Medical-Segmentation cwin-unet
cd cwin-unet
```

#### 2. Create and Activate the Environment

*   **Using Conda (Recommended):**
    ```bash
    conda create -n cwin-unet python=3.10.19 -y
    conda activate cwin-unet
    ```
*   **Using `venv`:**
    ```bash
    python -m venv cwin-unet
    source cwin-unet/bin/activate
    ```

#### 3. Install PyTorch and Torchvision
Choose the command matching your CUDA configuration:

*   **For CUDA 11.8 / PyTorch 2.6.0 (Recommended matching requirements):**
    ```bash
    pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 --index-url https://download.pytorch.org/whl/cu118
    ```
*   **For CUDA 12.1 / PyTorch 2.9.1:**
    ```bash
    pip install torch==2.9.1 torchvision==0.21.2 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu121
    ```

#### 4. Install Project Dependencies
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

---

## 📂 Data Preparation

Datasets are configured via [datasets/paths.py](file:///./datasets/paths.py). By default, the scripts assume your datasets are located in `./data/` (or similar configured path).

### Default Paths Configuration
```python
cvc: './data/cvc'
isic2018: './data/isic2018'
chaos: './data/chaos-dataset/CHAOS_Train_Sets/Train_Sets/CT'
covid: './data/covid'
acdc: './data/ACDC'
```

### Dataset Sources & Download Links
*   **ISIC2018 (Skin Lesion)**: [Kaggle Dataset](https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation)
*   **ACDC (Cardiac MRI)**: [Kaggle Dataset](https://www.kaggle.com/datasets/anhoangvo/acdc-dataset)
*   **CHAOS (CT Liver)**: [Zenodo Record](https://zenodo.org/records/3431873)
*   **CVC-ClinicDB (Polyp Segmentation)**: [Kaggle Dataset](https://www.kaggle.com/datasets/balraj98/cvcclinicdb)
*   **COVID-19 CT (Lung Lesion)**: [Kaggle Dataset](https://www.kaggle.com/datasets/maedemaftouni/covid19-ct-scan-lesion-segmentation-dataset)

#### Downloading via Kaggle CLI
Ensure you have set up your Kaggle API credentials (`kaggle.json` placed in `~/.kaggle/` or exported to environment variables). You create new API key and download the file kaggle.json then put it in folder ~/.kaggle/ in root folder.
Example workflow for ACDC dataset:
```bash
mkdir -p ./data
cd ./data

# Download and extract ACDC
kaggle datasets download -d anhoangvo/acdc-dataset
unzip acdc-dataset.zip
mv ACDC_preprocessed ACDC
```

---

## 🚀 Usage & Reproduction

All training, searching, and evaluation stages are launched using parameterized shell scripts within the `scripts/` folder.

The two main python entry points:
*   **`cwin/train.py`** — Differentiable NAS search stage.
*   **`cwin/retrain.py`** — Evaluation/retraining stage with discovered configurations.

> Weights & Biases (WandB) is integrated for logging and visualization. Ensure you run `wandb login` before executing scripts.

---

### Phase 1: Architecture Search (NAS)
Run the search script for the target dataset. You can override defaults using flags: `--dataset_root`, `--epochs`, `--train_batch`, and `--val_batch`.

Example: Run search on the ACDC dataset:
```bash
./scripts/run_train_acdc.sh \
    --dataset_root ./data/ACDC \
    --epochs 60 \
    --train_batch 2 \
    --val_batch 2
```

| Search Script | Target Dataset |
| :--- | :--- |
| `scripts/run_train_cvc.sh` | CVC-ClinicDB |
| `scripts/run_train_chaos.sh` | CHAOS (CT) |
| `scripts/run_train_isic2018.sh` | ISIC2018 |
| `scripts/run_train_covid.sh` | COVID19-CT |
| `scripts/run_train_acdc.sh` | ACDC |

#### Storing Discovered Genotypes:
1. Once search completes, look in the experiment output directory (e.g., `search_exp/UnetLayer7/`) to find `discovered_genotype.txt`.
2. Open [cwin/genotypes.py] and paste your discovered genotype definition under a unique name (e.g., `acdc_new`).

---

### Phase 2: Retraining Discovered Architectures
Retrain the model from scratch using the discovered genotype. Supported arguments: `--dataset`, `--genotype`, `--dataset_root`, `--epoch`, `--train_batch`, `--val_batch`, `--loss`, and `--in_channel`.

Example: Retrain on the ACDC dataset with the searched genotype:
```bash
./scripts/run_retrain_acdc.sh \
    --dataset acdc \
    --genotype acdc_new \
    --dataset_root ./data/ACDC \
    --epoch 1600 \
    --train_batch 2 \
    --val_batch 2 \
    --loss bcedice \
    --in_channel 3 \
```

| Retrain Script | Target Dataset |
| :--- | :--- |
| `scripts/run_retrain_cvc.sh` | CVC-ClinicDB |
| `scripts/run_retrain_chaos.sh` | CHAOS (CT) |
| `scripts/run_retrain_isic2018.sh` | ISIC2018 |
| `scripts/run_retrain_covid.sh` | COVID19-CT |
| `scripts/run_retrain_acdc.sh` | ACDC |

---

### Phase 3: Run Test Inference and Visualizations

There are **two separate tools** depending on what you need:

| Tool | Script | Purpose |
|------|--------|---------|
| **Visualize** | `scripts/visualize.sh` → `cwin/visualize.py` | Saves side-by-side images: GT mask, prediction, error map |
| **Metrics** | `python cwin/test.py` | Prints Dice, Jaccard, F1, Precision, Recall, Specificity, Accuracy |

---

#### 🖼️ Visualization — save segmentation images (GT vs prediction vs error map)

Use `scripts/visualize.sh` when you want **visual output** — it calls `cwin/visualize.py` and saves images to `./results/`.

```bash
# EXAMPLE WITH ISIC2018 AND ACDC
# ISIC2018
./scripts/visualize.sh \
    --datasets isic2018 \
    --num_samples 20 \
    --cwin_genotype isic2018_new \
    --in_channels 3 \
    --cwin_checkpoint ./models/models_best_isic2018.pth

# ACDC
./scripts/visualize.sh \
    --datasets acdc \
    --num_samples 20 \
    --cwin_genotype acdc_new \
    --in_channels 3 \
    --cwin_checkpoint ./models/models_best_acdc.pth
```

Output images are saved to `./results/<dataset>/`.

---

#### 📊 Metrics — reproduce Dice / Jaccard from retrain validation

Use `cwin/test.py` when you want **quantitative metrics** printed to the terminal.
Pass the same `--train_portion`, `--val_portion`, and `--manualSeed` as used during retrain to evaluate on the **exact same validation split**.

```bash
python cwin/test.py \
    --checkpoint ./models/model_best_acdc.pth \
    --genotype_name acdc_new \
    --dataset acdc \
    --split valid \
    --train_portion 0.7 \
    --val_portion 0.3 \
    --manualSeed 945 \
    --in_channels 3 
```

> **Tip:** `--train_portion`, `--val_portion` `--manualSeed` must match the values logged in the retrain log file to reproduce the exact best Dice/Jaccard scores.

Pre-trained model weights are hosted on Hugging Face: [hybrid_cnn_transformers](https://huggingface.co/nvming2005/hybrid_cnn_transformers).

<a href="#download-guidelines"><kbd>👉 Go to Download Guidelines</kbd></a>


## 📊 Benchmark Results

Below are the benchmark metrics obtained across the datasets. You can reproduce these results using the corresponding scripts.

| Dataset | mIoU (Dice) | Jaccard | Parameters (M) | FLOPs (G) |
| :--- | :--- | :--- | :--- | :--- |
| **ISIC2018** | 0.905 | 0.828 | 6.99 | 17.93 |
| **CVC-ClinicDB** | 0.928 | 0.832 | 6.28 | 5.61 |
| **CHAOS (CT)** | 0.964 | 0.931 | 6.18 | 12.54 |
| **ACDC** | 0.961 | 0.925 | 5.15 | 9.82 |
| **COVID19-CT** | 0.670 | 0.500 | 5.88 | 12.34 |

---

## 📂 Directory Structure

```text
.
├── README.md
├── requirements.txt
├── __init__.py
│
├── datasets/                          # Dataset loaders & preprocessing
│   ├── paths.py                       # Default dataset root paths
│   ├── acdc.py
│   ├── chaos.py
│   ├── covid.py
│   ├── cvc.py
│   ├── isic2018.py
│   ├── data_cleaning/                 # Scripts for dataset-specific cleanup
│   │   ├── chaos_transform.py
│   │   ├── cvc_split.py
│   │   └── isic2018_cleaning.py
│   └── transform/                     # Data augmentation & transformations
│       ├── color_labels.py
│       └── custom_transforms.py
│
├── cwin/                           # Core model & training code
│   ├── cell.py                        # Cell definition for NAS
│   ├── genotypes.py                   # Searched architecture genotypes
│   ├── operations.py                  # Search space operations
│   ├── train.py                       # Architecture search (NAS stage)
│   ├── retrain.py                     # Retrain with discovered architecture
│   ├── test.py                        # Test inference with available checkpoint
│   ├── inference_and_visualize.py     # Single sample inference
│   ├── summarize_visualize_genotype.py # NAS genotype summarization
│   ├── visualize_feature_maps.py      # Feature map visualization
│   ├── nas_hybrid_CNN_Transformer_prune.py
│   ├── nas_model/
│   │   ├── hybridCnnTransformer.py
│   │   └── Kp_Trans/                  # Transformer components (Deformable, Swin)
│   │       ├── DeformableTrans.py
│   │       ├── SwinTransformer.py
│   │       ├── position_encoding.py
│   │       └── ops/                   # Multi-Scale Deformable Attention ops
│   └── cell_visualize/                # NAS cell structure visualization
│       ├── genotypes.py
│       └── visualize.py
│
├── utils/                             # Utilities & helpers
│   ├── utils.py
│   ├── losses.py
│   ├── metrics.py
│   ├── count_flops.py
│   ├── calc_genotype_complexity.py    # Complexity analysis
│   ├── pareto_optimization.py         # Pareto-based search optimization
│   ├── performance_indicators.py
│   ├── transformer_search.py
│   ├── loss/                          # Custom loss functions
│   ├── optimizers/                    # Custom optimizers
│   └── schedulers/                    # LR schedulers
│
├── scripts/                           # Shell scripts to launch training/eval
│   ├── run_train_*.sh                 # Search scripts for various datasets
│   ├── run_retrain_*.sh               # Retrain scripts for various datasets
│   ├── run_pareto_ablation.sh         # Pareto & ablation study
│   ├── calc_genotype_complexity.sh    # Complexity calculation
│   └── test.sh                        # Evaluation script
│
├── tools/                             # Visualization & analysis tools
│   ├── calc_mean_std.py
│   ├── cell_visualize.py
│   ├── log_display.py
│   ├── train_display.py
│   ├── para.py                        # Parameter counting
│   └── pred_gt_visualizer.py          # Prediction vs Ground Truth visualization
│
├── models/                            # Saved best model weights (.pth)
├── search_exp/                        # NAS search experiment outputs
└── logs/                              # NAS retrain experiment outputs

```

---

## 📦 Pre-trained Weights & Evaluation

<div id="download-guidelines"></div>

### 1. Download Checkpoints from Hugging Face

You can download the checkpoints using the `hf` CLI or Python script.

#### Option A: Using `hf` CLI (Recommended)
```bash
# Install the hf CLI
pip install huggingface_hub[cli]

# Download all checkpoints to the models/ folder
hf download nvming2005/hybrid_cnn_transformers --local-dir models
```

#### Option B: Using Python
```python
from huggingface_hub import snapshot_download
# This will download the repository content into the models/ folder
snapshot_download(repo_id="nvming2005/hybrid_cnn_transformers", local_dir="models")
```
#### Option C: Download directly
---