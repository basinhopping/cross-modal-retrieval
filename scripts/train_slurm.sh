#!/bin/bash
#SBATCH --job-name=retrieval-train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=gpu                    # <-- UPDATE: check your cluster's GPU partition name
#SBATCH --gres=gpu:1                       # Request 1 GPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# SLURM Job Script for Cross-Modal Retrieval Training
#
# Usage:
#   sbatch scripts/train_slurm.sh dual_encoder
#   sbatch scripts/train_slurm.sh clip_finetuned
#   sbatch scripts/train_slurm.sh vit_distilbert
#
# Check status:  squeue -u $USER
# Cancel:        scancel <job_id>
# View output:   tail -f logs/retrieval-train_<job_id>.out

set -e

# Config
MODEL="${1:-dual_encoder}"              # Model type from command line arg
DATA_DIR="/path/to/abo"                 # <-- UPDATE THIS
PROCESSED_DIR="${DATA_DIR}/processed"
IMAGES_DIR="${DATA_DIR}/images/small"
CONFIG="configs/default.yaml"

# Model-specific training settings
case $MODEL in
    dual_encoder)
        EPOCHS=30
        BATCH_SIZE=128
        LR=3e-4
        ;;
    clip_finetuned)
        EPOCHS=20
        BATCH_SIZE=64
        LR=1e-4
        ;;
    vit_distilbert)
        EPOCHS=20
        BATCH_SIZE=48
        LR=2e-4
        ;;
    *)
        echo "Unknown model: $MODEL"
        echo "Usage: sbatch scripts/train_slurm.sh {dual_encoder|clip_finetuned|vit_distilbert}"
        exit 1
        ;;
esac

# Setup
mkdir -p logs
mkdir -p checkpoints/${MODEL}

# Activate environment (uncomment whichever you use)
# source activate retrieval
# conda activate retrieval
# source ~/envs/retrieval/bin/activate

echo "Job ID:    $SLURM_JOB_ID"
echo "Model:     $MODEL"
echo "Node:      $SLURMD_NODENAME"
echo "GPUs:      $CUDA_VISIBLE_DEVICES"
echo "Epochs:    $EPOCHS"
echo "Batch:     $BATCH_SIZE"
echo "LR:        $LR"

# Show GPU info
nvidia-smi

# --- Run Training ---
python train.py \
    --config $CONFIG \
    --data-dir $PROCESSED_DIR \
    --images-dir $IMAGES_DIR \
    --model $MODEL \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --save-dir checkpoints/${MODEL}

echo "Training complete for $MODEL"
echo "Checkpoints: checkpoints/${MODEL}/"

