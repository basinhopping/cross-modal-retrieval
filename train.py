"""
Unified training script for cross-modal product retrieval.

Supports:
  --model dual_encoder    (Model 1: Custom CNN + Text MLP)
  --model clip_finetuned  (Model 2: Fine-tuned CLIP ViT-B/32)
  --model vit_distilbert  (Model 3: ViT + DistilBERT + Hard Negatives)

Usage:
    python train.py --model dual_encoder    --data-dir processed/ --images-dir images/small/
    python train.py --model clip_finetuned  --data-dir processed/ --images-dir images/small/
    python train.py --model vit_distilbert  --data-dir processed/ --images-dir images/small/
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

# Data
from src.data.dataset import ABORetrievalDataset, collate_fn_simple
from src.data.tokenizer import SimpleTokenizer

# Models
from src.models.dual_encoder import DualEncoder
from src.models.clip_finetuned import CLIPFineTuned, CLIPTokenizerWrapper, collate_fn_clip
from src.models.vit_distilbert import (
    ViTDistilBERTRetrieval, DistilBERTTokenizerWrapper, collate_fn_vit_bert,
)

# Losses
from src.losses.contrastive import InfoNCELoss, InfoNCEWithHardNegatives

# Evaluation
from src.evaluation.metrics import full_evaluation


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_lr_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    """Linear warmup + cosine decay."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_data(args, cfg, model_type: str):
    """
    Build tokenizer, datasets, and dataloaders for the given model type.

    Returns:
        tokenizer, train_loader, val_loader, collate_fn_name
    """
    data_dir = Path(args.data_dir)
    images_dir = Path(args.images_dir)
    bs = cfg["training"]["batch_size"]
    nw = cfg["data"]["num_workers"]
    img_size = cfg["data"]["img_size"]

    if model_type == "dual_encoder":
        # Simple word-level tokenizer
        tokenizer = SimpleTokenizer(max_len=cfg["data"]["max_text_len"])
        with open(data_dir / "train.json") as f:
            train_texts = [s["text"] for s in json.load(f)]
        tokenizer.build_vocab(
            train_texts,
            min_freq=cfg["data"]["min_word_freq"],
            max_vocab=cfg["data"]["max_vocab_size"],
        )
        collate = collate_fn_simple

    elif model_type == "clip_finetuned":
        tokenizer = CLIPTokenizerWrapper(max_len=77)
        collate = collate_fn_clip

    elif model_type == "vit_distilbert":
        tokenizer = DistilBERTTokenizerWrapper(max_len=cfg["data"]["max_text_len"])
        collate = collate_fn_vit_bert

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Choose transforms based on model
    if model_type == "clip_finetuned":
        train_tf = ABORetrievalDataset.clip_transform(img_size, train=True)
        val_tf = ABORetrievalDataset.clip_transform(img_size, train=False)
    else:
        train_tf = ABORetrievalDataset.train_transform(img_size)
        val_tf = ABORetrievalDataset.default_transform(img_size)

    train_dataset = ABORetrievalDataset(
        split_path=str(data_dir / "train.json"),
        images_root=str(images_dir),
        categories_path=str(data_dir / "categories.json"),
        tokenizer=tokenizer,
        transform=train_tf,
    )
    val_dataset = ABORetrievalDataset(
        split_path=str(data_dir / "val.json"),
        images_root=str(images_dir),
        categories_path=str(data_dir / "categories.json"),
        tokenizer=tokenizer,
        transform=val_tf,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=bs, shuffle=True,
        num_workers=nw, pin_memory=True, drop_last=True, collate_fn=collate,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=True, collate_fn=collate,
    )

    return tokenizer, train_loader, val_loader


def build_model(model_type: str, cfg: dict, tokenizer=None) -> nn.Module:
    """Build the specified model."""
    embed_dim = cfg["model"]["embed_dim"]

    if model_type == "dual_encoder":
        return DualEncoder(
            vocab_size=tokenizer.vocab_size,
            embed_dim=embed_dim,
        )

    elif model_type == "clip_finetuned":
        unfreeze = cfg["model"].get("clip_unfreeze_layers", 0)
        return CLIPFineTuned(
            embed_dim=embed_dim,
            freeze_backbone=True,
            unfreeze_layers=unfreeze,
        )

    elif model_type == "vit_distilbert":
        return ViTDistilBERTRetrieval(
            embed_dim=embed_dim,
            freeze_vit_layers=cfg["model"].get("vit_freeze_layers", 8),
            freeze_bert_layers=cfg["model"].get("bert_freeze_layers", 4),
        )

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def build_criterion(model_type: str, cfg: dict) -> nn.Module:
    """Build the loss function."""
    if model_type == "vit_distilbert":
        return InfoNCEWithHardNegatives(
            temperature=cfg["training"]["temperature"],
            learnable_temp=cfg["training"]["learnable_temp"],
            hard_negative_weight=cfg["training"].get("hard_neg_weight", 0.5),
        )
    else:
        return InfoNCELoss(
            temperature=cfg["training"]["temperature"],
            learnable_temp=cfg["training"]["learnable_temp"],
        )


def train_step(model, criterion, batch, model_type, device):
    """Single forward + loss computation. Returns loss_dict."""
    if model_type == "dual_encoder":
        images, text_tokens, _ = batch
        images = images.to(device)
        text_tokens = text_tokens.to(device)
        img_emb, txt_emb = model(images, text_tokens)
    else:
        images, input_ids, attention_mask, _ = batch
        images = images.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        img_emb, txt_emb = model(images, input_ids, attention_mask)

    return criterion(img_emb, txt_emb)


def train_one_epoch(model, criterion, loader, optimizer, device, epoch,
                     model_type, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    num_batches = 0
    start = time.time()

    for batch_idx, batch in enumerate(loader):
        loss_dict = train_step(model, criterion, batch, model_type, device)
        loss = loss_dict["loss"]

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % 50 == 0:
            print(
                f"  [Epoch {epoch}] Batch {batch_idx+1}/{len(loader)} | "
                f"Loss: {total_loss/num_batches:.4f} | "
                f"Temp: {loss_dict['temperature']:.4f}"
            )

    return {
        "train_loss": total_loss / num_batches,
        "epoch_time": time.time() - start,
    }


def main():
    parser = argparse.ArgumentParser(description="Train cross-modal retrieval model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-dir", required=True, help="Path to processed/ directory")
    parser.add_argument("--images-dir", required=True, help="Path to images/small/ directory")
    parser.add_argument("--model", default="dual_encoder",
                        choices=["dual_encoder", "clip_finetuned", "vit_distilbert"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()

    # --- Config ---
    cfg = load_config(args.config)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr:
        cfg["training"]["lr"] = args.lr

    # Model-specific defaults
    if args.model == "clip_finetuned":
        cfg["training"].setdefault("lr", 1e-4)  # lower LR for fine-tuning
    elif args.model == "vit_distilbert":
        cfg["training"].setdefault("lr", 2e-4)

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # --- Save dir ---
    save_dir = Path(args.save_dir) if args.save_dir else Path(f"checkpoints/{args.model}")
    save_dir.mkdir(parents=True, exist_ok=True)

    # --- Data ---
    print(f"\nBuilding data pipeline for: {args.model}")
    tokenizer, train_loader, val_loader = build_data(args, cfg, args.model)
    print(f"Train: {len(train_loader.dataset)} samples, {len(train_loader)} batches")
    print(f"Val:   {len(val_loader.dataset)} samples, {len(val_loader)} batches")

    # Save tokenizer (Model 1 only)
    if args.model == "dual_encoder":
        tokenizer.save(str(save_dir / "tokenizer.json"))

    # --- Model ---
    print(f"\nBuilding model: {args.model}")
    model = build_model(args.model, cfg, tokenizer).to(device)
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_trainable:,} trainable / {num_total:,} total")

    # --- Loss & Optimizer ---
    criterion = build_criterion(args.model, cfg).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": cfg["training"]["lr"]},
            {"params": criterion.parameters(), "lr": cfg["training"]["lr"]},
        ],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = get_lr_scheduler(
        optimizer, cfg["training"]["warmup_epochs"], cfg["training"]["epochs"]
    )

    # --- Resume ---
    start_epoch = 0
    best_metric = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", 0.0)
        print(f"Resumed from epoch {start_epoch}, best: {best_metric:.2f}")

    # --- Train ---
    print(f"\n{'='*60}")
    print(f"Training {args.model} for {cfg['training']['epochs']} epochs")
    print(f"{'='*60}\n")

    log_history = []

    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        train_metrics = train_one_epoch(
            model, criterion, train_loader, optimizer, device, epoch,
            args.model, cfg["training"]["grad_clip"],
        )
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"\nEpoch {epoch}/{cfg['training']['epochs']-1} | "
            f"Loss: {train_metrics['train_loss']:.4f} | "
            f"LR: {lr:.2e} | Time: {train_metrics['epoch_time']:.0f}s"
        )

        # Evaluate
        if (epoch + 1) % cfg["eval"]["eval_every"] == 0:
            eval_results = full_evaluation(
                model, val_loader, device,
                k_values=cfg["eval"]["k_values"],
                model_type=args.model,
            )

            current_metric = eval_results["text_to_image"]["R@5"]
            log_entry = {"epoch": epoch, "lr": lr, **train_metrics, "eval": eval_results}
            log_history.append(log_entry)

            # Save best
            if current_metric > best_metric:
                best_metric = current_metric
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_metric": best_metric,
                    "config": cfg,
                    "model_type": args.model,
                    "vocab_size": getattr(tokenizer, "vocab_size", None),
                }, save_dir / "best_model.pt")
                print(f"  -> New best T2I R@5: {best_metric:.2f}%")

        # Periodic checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_metric": best_metric,
                "config": cfg,
                "model_type": args.model,
                "vocab_size": getattr(tokenizer, "vocab_size", None),
            }, save_dir / f"checkpoint_epoch{epoch}.pt")

    # Save log
    with open(save_dir / "training_log.json", "w") as f:
        json.dump(log_history, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Done! Best T2I R@5: {best_metric:.2f}%  |  Saved to: {save_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
