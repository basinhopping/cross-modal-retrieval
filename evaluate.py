"""
Evaluate a trained cross-modal retrieval model on test set.

Usage:
    python evaluate.py \
        --checkpoint checkpoints/dual_encoder/best_model.pt \
        --data-dir processed/ \
        --images-dir images/small/
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import ABORetrievalDataset, collate_fn_simple
from src.data.tokenizer import SimpleTokenizer
from src.models.dual_encoder import DualEncoder
from src.models.clip_finetuned import CLIPFineTuned, CLIPTokenizerWrapper, collate_fn_clip
from src.models.vit_distilbert import (
    ViTDistilBERTRetrieval, DistilBERTTokenizerWrapper, collate_fn_vit_bert,
)
from src.evaluation.metrics import full_evaluation


def _normalize_config(cfg: dict) -> dict:
    """Normalize checkpoint config to expected nested format.

    Handles both the nested yaml config (from train.py) and flat dicts
    (from notebook checkpoints).
    """
    # Already nested — has the expected structure
    if "model" in cfg and "data" in cfg and isinstance(cfg["model"], dict):
        # Fill in defaults for any missing keys
        cfg["data"].setdefault("img_size", 224)
        cfg["data"].setdefault("max_text_len", 64)
        cfg["data"].setdefault("num_workers", 4)
        cfg["eval"] = cfg.get("eval", {"k_values": [1, 5, 10]})
        cfg["model"].setdefault("embed_dim", 256)
        return cfg

    # Flat dict (from notebooks) — wrap into expected structure
    return {
        "model": {
            "embed_dim": cfg.get("embed_dim", 256),
            "clip_unfreeze_layers": cfg.get("unfreeze_layers", cfg.get("clip_unfreeze_layers", 0)),
            "vit_freeze_layers": cfg.get("vit_freeze_layers", 8),
            "bert_freeze_layers": cfg.get("bert_freeze_layers", 4),
        },
        "data": {
            "img_size": cfg.get("img_size", 224),
            "max_text_len": cfg.get("max_text_len", 64),
            "num_workers": cfg.get("num_workers", 4),
        },
        "training": cfg,
        "eval": {"k_values": cfg.get("k_values", [1, 5, 10])},
    }


def load_model_and_tokenizer(checkpoint_path: str, device: torch.device):
    """Load a checkpoint and return model, tokenizer, collate_fn, model_type, config."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = _normalize_config(ckpt["config"])
    model_type = ckpt["model_type"]

    if model_type == "dual_encoder":
        tokenizer_path = Path(checkpoint_path).parent / "tokenizer.json"
        tokenizer = SimpleTokenizer.load(str(tokenizer_path))
        model = DualEncoder(
            vocab_size=ckpt.get("vocab_size", tokenizer.vocab_size),
            embed_dim=cfg["model"]["embed_dim"],
        )
        collate = collate_fn_simple

    elif model_type == "clip_finetuned":
        tokenizer = CLIPTokenizerWrapper(max_len=77)
        model = CLIPFineTuned(
            embed_dim=cfg["model"]["embed_dim"],
            freeze_backbone=True,
            unfreeze_layers=cfg["model"].get("clip_unfreeze_layers", 0),
        )
        collate = collate_fn_clip

    elif model_type == "vit_distilbert":
        tokenizer = DistilBERTTokenizerWrapper(max_len=cfg["data"]["max_text_len"])
        model = ViTDistilBERTRetrieval(
            embed_dim=cfg["model"]["embed_dim"],
            freeze_vit_layers=cfg["model"].get("vit_freeze_layers", 8),
            freeze_bert_layers=cfg["model"].get("bert_freeze_layers", 4),
        )
        collate = collate_fn_vit_bert

    else:
        raise ValueError(f"Unknown model_type in checkpoint: {model_type}")

    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, tokenizer, collate, model_type, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load
    model, tokenizer, collate, model_type, cfg = load_model_and_tokenizer(
        args.checkpoint, device
    )
    print(f"Model: {model_type} | Split: {args.split}")

    # Use correct transforms per model
    if model_type == "clip_finetuned":
        transform = ABORetrievalDataset.clip_transform(cfg["data"]["img_size"], train=False)
    else:
        transform = ABORetrievalDataset.default_transform(cfg["data"]["img_size"])

    # Dataset
    dataset = ABORetrievalDataset(
        split_path=str(Path(args.data_dir) / f"{args.split}.json"),
        images_root=args.images_dir,
        categories_path=str(Path(args.data_dir) / "categories.json"),
        tokenizer=tokenizer,
        transform=transform,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=cfg["data"]["num_workers"], pin_memory=True, collate_fn=collate,
    )
    print(f"Samples: {len(dataset)}")

    # Evaluate
    results = full_evaluation(
        model, loader, device,
        k_values=cfg["eval"]["k_values"],
        model_type=model_type,
    )

    # Save
    out_path = Path(args.checkpoint).parent / f"eval_{args.split}_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
