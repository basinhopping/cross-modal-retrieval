#!/bin/bash
# ============================================================
# Run the full cross-modal retrieval pipeline
#
# Usage:
#   bash scripts/run_all.sh /path/to/abo
#
# This script runs everything sequentially:
#   1. Download ABO data
#   2. Preprocess
#   3. Train Model 1 (Custom Dual Encoder)
#   4. Train Model 2 (Fine-tuned CLIP)
#   5. Train Model 3 (ViT + DistilBERT)
#   6. Evaluate all models on test set
#
# For cluster use with SLURM, submit individual jobs instead:
#   sbatch scripts/train_slurm.sh dual_encoder
#   sbatch scripts/train_slurm.sh clip_finetuned
#   sbatch scripts/train_slurm.sh vit_distilbert
# ============================================================

set -e

DATA_DIR="${1:?Usage: bash scripts/run_all.sh /path/to/abo}"
PROCESSED_DIR="${DATA_DIR}/processed"
IMAGES_DIR="${DATA_DIR}/images/small"

echo "============================================"
echo "Cross-Modal Product Retrieval — Full Pipeline"
echo "Data directory: ${DATA_DIR}"
echo "============================================"
echo ""

# --- Step 1: Download ---
if [ ! -d "${DATA_DIR}/images/small" ]; then
    echo "[Step 1/6] Downloading ABO data..."
    bash scripts/download_abo.sh "${DATA_DIR}"
else
    echo "[Step 1/6] Data already downloaded, skipping."
fi

# --- Step 2: Preprocess ---
if [ ! -f "${PROCESSED_DIR}/train.json" ]; then
    echo ""
    echo "[Step 2/6] Preprocessing..."
    python scripts/preprocess.py \
        --data-dir "${DATA_DIR}" \
        --output-dir "${PROCESSED_DIR}" \
        --min-samples-per-category 100
else
    echo "[Step 2/6] Already preprocessed, skipping."
fi

# --- Step 3: Train Model 1 ---
echo ""
echo "[Step 3/6] Training Model 1: Custom Dual Encoder..."
python train.py \
    --config configs/default.yaml \
    --data-dir "${PROCESSED_DIR}" \
    --images-dir "${IMAGES_DIR}" \
    --model dual_encoder \
    --epochs 30 \
    --batch-size 128 \
    --lr 3e-4 \
    --save-dir checkpoints/dual_encoder

# --- Step 4: Train Model 2 ---
echo ""
echo "[Step 4/6] Training Model 2: Fine-tuned CLIP..."
python train.py \
    --config configs/default.yaml \
    --data-dir "${PROCESSED_DIR}" \
    --images-dir "${IMAGES_DIR}" \
    --model clip_finetuned \
    --epochs 20 \
    --batch-size 64 \
    --lr 1e-4 \
    --save-dir checkpoints/clip_finetuned

# --- Step 5: Train Model 3 ---
echo ""
echo "[Step 5/6] Training Model 3: ViT + DistilBERT..."
python train.py \
    --config configs/default.yaml \
    --data-dir "${PROCESSED_DIR}" \
    --images-dir "${IMAGES_DIR}" \
    --model vit_distilbert \
    --epochs 20 \
    --batch-size 48 \
    --lr 2e-4 \
    --save-dir checkpoints/vit_distilbert

# --- Step 6: Evaluate all ---
echo ""
echo "[Step 6/6] Evaluating all models on test set..."

for MODEL in dual_encoder clip_finetuned vit_distilbert; do
    CKPT="checkpoints/${MODEL}/best_model.pt"
    if [ -f "${CKPT}" ]; then
        echo ""
        echo "--- Evaluating ${MODEL} ---"
        python evaluate.py \
            --checkpoint "${CKPT}" \
            --data-dir "${PROCESSED_DIR}" \
            --images-dir "${IMAGES_DIR}" \
            --split test
    else
        echo "WARNING: No checkpoint for ${MODEL}, skipping."
    fi
done

echo ""
echo "============================================"
echo "Pipeline complete!"
echo ""
echo "Results saved in each checkpoint directory:"
echo "  checkpoints/dual_encoder/eval_test_results.json"
echo "  checkpoints/clip_finetuned/eval_test_results.json"
echo "  checkpoints/vit_distilbert/eval_test_results.json"
echo ""
echo "Next: Open notebooks/04_comparison_analysis.ipynb"
echo "============================================"
