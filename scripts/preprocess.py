"""
Preprocess ABO dataset: filter to top categories, join metadata to images,
create train/val/test splits with paired (image_path, text) entries.

Usage:
    python scripts/preprocess.py \
        --data-dir /path/to/abo \
        --output-dir /path/to/abo/processed \
        --min-samples-per-category 100
"""

import argparse
import csv
import json
import gzip
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def load_listings(data_dir: str) -> list[dict]:
    """Load all product listings from gzipped JSON files.

    ABO metadata can be either a JSON array per file or JSONL (one JSON
    object per line). This handles both formats.
    """
    listings_dir = Path(data_dir) / "listings" / "metadata"
    all_listings = []

    for fpath in sorted(listings_dir.glob("listings_*.json.gz")):
        print(f"  Loading {fpath.name}...")
        with gzip.open(fpath, "rt", encoding="utf-8") as f:
            content = f.read().strip()
            # Try JSON array first
            try:
                items = json.loads(content)
                if isinstance(items, list):
                    all_listings.extend(items)
                else:
                    all_listings.append(items)
            except json.JSONDecodeError:
                # Fall back to JSONL (one JSON object per line)
                for line in content.splitlines():
                    line = line.strip()
                    if line:
                        try:
                            all_listings.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue

    print(f"  Total listings loaded: {len(all_listings)}")
    return all_listings


def load_image_metadata(data_dir: str) -> dict[str, str]:
    """Load image_id -> path mapping from CSV metadata."""
    images_meta_dir = Path(data_dir) / "images" / "metadata"
    image_map = {}

    for fpath in sorted(images_meta_dir.glob("images.csv*")):
        print(f"  Loading {fpath.name}...")
        # Handle both .csv and .csv.gz
        opener = gzip.open if fpath.suffix == ".gz" else open
        with opener(fpath, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_map[row["image_id"]] = row["path"]

    print(f"  Total images in metadata: {len(image_map)}")
    return image_map


def extract_en_text(field: list[dict] | None) -> str:
    """Extract English text from a multilingual field."""
    if not field:
        return ""
    for entry in field:
        if entry.get("language_tag", "").startswith("en"):
            return entry.get("value", "")
    # Fallback: return first available
    return field[0].get("value", "") if field else ""


def build_text_description(item: dict) -> str:
    """Build a single text description from product metadata fields."""
    parts = []

    # Product name (title)
    name = extract_en_text(item.get("item_name"))
    if name:
        parts.append(name)

    # Product type
    product_types = item.get("product_type", [])
    if product_types:
        ptype = product_types[0].get("value", "")
        if ptype:
            parts.append(ptype.replace("_", " ").lower())

    # Color
    color = extract_en_text(item.get("color"))
    if color:
        parts.append(color)

    # Material
    material = extract_en_text(item.get("material"))
    if material:
        parts.append(material)

    # Brand
    brand = extract_en_text(item.get("brand"))
    if brand:
        parts.append(brand)

    return " | ".join(parts)


def get_product_type(item: dict) -> str | None:
    """Extract the primary product_type for an item."""
    product_types = item.get("product_type", [])
    if not product_types:
        return None
    return product_types[0].get("value", "").upper().strip()


def preprocess(data_dir: str, output_dir: str, min_samples: int, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    print("=" * 60)
    print("ABO Preprocessing")
    print("=" * 60)

    # --- Load raw data ---
    print("\n[1/5] Loading product listings...")
    listings = load_listings(data_dir)

    print("\n[2/5] Loading image metadata...")
    image_map = load_image_metadata(data_dir)

    # --- Filter to items with images and product_type ---
    print("\n[3/5] Filtering and joining...")
    samples = []
    category_counts = Counter()

    for item in listings:
        ptype = get_product_type(item)
        if not ptype:
            continue

        main_image_id = item.get("main_image_id")
        if not main_image_id or main_image_id not in image_map:
            continue

        # Check image file actually exists on disk
        img_rel_path = image_map[main_image_id]
        img_full_path = Path(data_dir) / "images" / "small" / img_rel_path
        if not img_full_path.exists():
            continue

        text = build_text_description(item)
        if not text:
            continue

        category_counts[ptype] += 1
        samples.append({
            "item_id": item["item_id"],
            "image_path": str(img_rel_path),  # relative to images/small/
            "text": text,
            "product_type": ptype,
        })

    print(f"  Items with image + type + text: {len(samples)}")
    print(f"  Unique product types: {len(category_counts)}")

    # Select top categories
    print("\n[4/5] Selecting categories...")
    eligible = {
        cat: count for cat, count in category_counts.items()
        if count >= min_samples
    }
    # Sort by count descending
    top_categories = sorted(eligible, key=eligible.get, reverse=True)  # no cap

    print(f"  Categories with >= {min_samples} samples: {len(eligible)}")
    print(f"  Selected top {len(top_categories)} categories:")
    for cat in top_categories:
        print(f"    {cat}: {eligible[cat]} samples")

    # Filter samples to selected categories
    samples = [s for s in samples if s["product_type"] in top_categories]
    print(f"\n  Final dataset size: {len(samples)}")

    # Create splits
    print("\n[5/5] Creating train/val/test splits (80/10/10)...")
    # Stratified split by category
    by_category = defaultdict(list)
    for s in samples:
        by_category[s["product_type"]].append(s)

    train, val, test = [], [], []
    for cat, cat_samples in by_category.items():
        random.shuffle(cat_samples)
        n = len(cat_samples)
        n_val = max(1, int(0.1 * n))
        n_test = max(1, int(0.1 * n))
        n_train = n - n_val - n_test

        train.extend(cat_samples[:n_train])
        val.extend(cat_samples[n_train:n_train + n_val])
        test.extend(cat_samples[n_train + n_val:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    print(f"  Train: {len(train)}")
    print(f"  Val:   {len(val)}")
    print(f"  Test:  {len(test)}")

    # Save
    os.makedirs(output_dir, exist_ok=True)

    # Save category mapping
    cat2idx = {cat: i for i, cat in enumerate(sorted(top_categories))}
    with open(Path(output_dir) / "categories.json", "w") as f:
        json.dump(cat2idx, f, indent=2)

    # Save splits
    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        fpath = Path(output_dir) / f"{split_name}.json"
        with open(fpath, "w") as f:
            json.dump(split_data, f, indent=2)
        print(f"  Saved {fpath}")

    print(f"\n{'=' * 60}")
    print(f"Preprocessing complete! Output: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess ABO dataset")
    parser.add_argument("--data-dir", required=True, help="Root ABO data directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for processed data")
    parser.add_argument("--min-samples-per-category", type=int, default=100,
                        help="Minimum samples for a category to be included")
    args = parser.parse_args()

    preprocess(args.data_dir, args.output_dir, args.min_samples_per_category)
