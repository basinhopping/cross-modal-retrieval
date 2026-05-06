# Cross-Modal Product Retrieval — ABO Dataset

**DATA 561 Final Project — Harrison Christophersen, Gonzaga University MSDS**

Given a text query or product image, retrieve the most relevant products from a catalog — without relying on structured metadata. Three progressively complex models are trained and compared on the [Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) dataset.

## Models

| # | Model | Image Encoder | Text Encoder | Loss | Explainability |
|---|-------|--------------|-------------|------|----------------|
| 1 | Custom Dual Encoder | CNN (from scratch) | Embedding + MLP | InfoNCE | — |
| 2 | Fine-tuned CLIP | CLIP ViT-B/32 (frozen) | CLIP Text (frozen) | InfoNCE | — |
| 3 | ViT + DistilBERT | ViT-B/16 (partial fine-tune) | DistilBERT (partial) | InfoNCE + Hard Neg | Attention Rollout, Grad-CAM |

## Project Structure

```
cross-modal-retrieval/
├── scripts/
│   ├── download_abo.sh          # Download ABO data from S3 (no credentials needed)
│   ├── preprocess.py            # Filter categories, build train/val/test splits
│   └── train_slurm.sh           # SLURM batch script for cluster training
├── src/
│   ├── data/
│   │   ├── dataset.py           # PyTorch Dataset (shared by all models)
│   │   └── tokenizer.py         # Simple word-level tokenizer (Model 1)
│   ├── models/
│   │   ├── dual_encoder.py      # Model 1: Custom CNN + Text MLP
│   │   ├── clip_finetuned.py    # Model 2: Fine-tuned CLIP
│   │   └── vit_distilbert.py    # Model 3: ViT + DistilBERT
│   ├── losses/
│   │   └── contrastive.py       # InfoNCE + Hard Negative variant
│   └── evaluation/
│       ├── metrics.py           # Recall@K, Median Rank
│       └── explainability.py    # Attention Rollout, Grad-CAM, Token Importance
├── notebooks/
│   ├── 01_model1_training.ipynb       # Train & evaluate Model 1
│   ├── 02_model2_clip_training.ipynb  # Train & evaluate Model 2
│   ├── 03_model3_vit_bert_training.ipynb  # Train, evaluate, & explain Model 3
│   └── 04_comparison_analysis.ipynb   # Side-by-side comparison, presentation figures
├── configs/
│   └── default.yaml             # Hyperparameters
├── train.py                     # Unified CLI training script (all 3 models)
├── evaluate.py                  # Unified CLI evaluation script
├── requirements.txt
└── README.md
```
## Reproduction

All training and evaluation was performed on Google Colab (A100 GPU). 
The four notebooks in `notebooks/` contain the complete pipeline with 
saved outputs. To reproduce, mount Google Drive with the ABO dataset 
and run each notebook top to bottom.

Alternatively, the CLI scripts (`train.py`, `evaluate.py`) and SLURM 
script (`scripts/train_slurm.sh`) support local or cluster execution.

## Quick Start

### 1. Environment

```bash
conda create -n retrieval python=3.10 -y
conda activate retrieval
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Download Data (~3.1 GB)

```bash
bash scripts/download_abo.sh /path/to/abo
```

Downloads the downscaled catalog images (max 256px, 3 GB) and product metadata (83 MB) from the public S3 bucket — no AWS credentials needed.

### 3. Preprocess

```bash
python scripts/preprocess.py \
    --data-dir /path/to/abo \
    --output-dir /path/to/abo/processed \
    --min-samples-per-category 100
```

Filters to the top ~20 product categories, joins images to metadata, and creates stratified 80/10/10 train/val/test splits.

### 4. Train

**Option A: Jupyter notebooks** (interactive, recommended for first run)

Open `notebooks/01_model1_training.ipynb` and update `ABO_DATA_DIR` at the top.

**Option B: CLI**

```bash
python train.py --model dual_encoder    --data-dir processed/ --images-dir images/small/
python train.py --model clip_finetuned  --data-dir processed/ --images-dir images/small/
python train.py --model vit_distilbert  --data-dir processed/ --images-dir images/small/
```

**Option C: SLURM** (cluster batch jobs)

```bash
sbatch scripts/train_slurm.sh dual_encoder
sbatch scripts/train_slurm.sh clip_finetuned
sbatch scripts/train_slurm.sh vit_distilbert
```

### 5. Evaluate

```bash
python evaluate.py --checkpoint checkpoints/dual_encoder/best_model.pt \
    --data-dir processed/ --images-dir images/small/
```

### 6. Compare & Present

Open `notebooks/04_comparison_analysis.ipynb` to generate presentation-ready figures.

## Evaluation Metrics

All models are evaluated on:
- **Recall@1, @5, @10** — how often the correct product appears in the top-K retrieved results
- **Median Rank** — median position of the correct match
- Both **text-to-image** and **image-to-image** retrieval directions

## Key Design Decisions

- **Shared embedding space**: All three models map images and text to the same dimensionality (256-d) for fair comparison
- **Contrastive learning**: Symmetric InfoNCE loss (same as CLIP) treats each (image, text) pair in the batch as a positive and all others as negatives
- **Hard negative mining** (Model 3): Adds a margin-based loss term focused on the most confusing in-batch negatives
- **Progressive freezing**: Models 2 & 3 freeze most pretrained layers, training only projections + top transformer layers

## Dataset

[Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) — CC BY 4.0

> Collins et al., "ABO: Dataset and Benchmarks for Real-World 3D Object Understanding," CVPR 2022.

147,702 product listings with 398,212 catalog images. This project uses the downscaled images and product metadata subset filtered to ~20 categories.
