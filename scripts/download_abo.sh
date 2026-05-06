#!/bin/bash
# Download ABO dataset via HTTPS (no AWS CLI needed)
# Usage: bash scripts/download_abo.sh /path/to/data/dir

set -e

DATA_DIR="${1:?Usage: bash scripts/download_abo.sh /path/to/data/dir}"
BASE_URL="https://amazon-berkeley-objects.s3.amazonaws.com/archives"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "Downloading ABO Dataset to: $DATA_DIR"

# --- 1. Product listings metadata (~83 MB) ---
echo ""
echo "[1/2] Downloading product listings metadata..."
if [ ! -f "abo-listings.tar" ]; then
    wget -q --show-progress "${BASE_URL}/abo-listings.tar"
else
    echo "  -> abo-listings.tar already exists, skipping."
fi

echo "  -> Extracting listings..."
tar xf abo-listings.tar
echo "  -> Done."

# --- 2. Downscaled catalog images (~3 GB, max 256px) ---
echo ""
echo "[2/2] Downloading downscaled catalog images (~3 GB)..."
if [ ! -f "abo-images-small.tar" ]; then
    wget -q --show-progress "${BASE_URL}/abo-images-small.tar"
else
    echo "  -> abo-images-small.tar already exists, skipping."
fi

echo "  -> Extracting images (this may take a few minutes)..."
tar xf abo-images-small.tar
echo "  -> Done."

# --- Summary ---
echo ""
echo "Download complete"
echo ""
echo "Directory structure:"
echo "  $DATA_DIR/"
echo "  ├── listings/metadata/     # JSON metadata files"
echo "  ├── images/"
echo "  │   ├── metadata/          # Image ID -> path CSV"
echo "  │   └── small/             # Downscaled images (max 256px)"
echo "  ├── abo-listings.tar"
echo "  └── abo-images-small.tar"
echo ""
echo "Next: python scripts/preprocess.py --data-dir $DATA_DIR --output-dir $DATA_DIR/processed"
