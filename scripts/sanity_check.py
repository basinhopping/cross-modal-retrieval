"""
Sanity check: verify that all models build, run a forward pass,
compute loss, and backward without errors.

Run this BEFORE actual training to catch import/shape/device issues.

Usage:
    python scripts/sanity_check.py
    python scripts/sanity_check.py --with-data /path/to/abo/processed /path/to/abo/images/small
"""

import argparse
import sys
import time

import torch
print(f"PyTorch {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")


def check(name, fn):
    """Run a check and report pass/fail."""
    try:
        start = time.time()
        fn()
        elapsed = time.time() - start
        print(f"  [PASS] {name} ({elapsed:.2f}s)")
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def test_model1():
    print("=" * 50)
    print("Model 1: Custom Dual Encoder")
    print("=" * 50)

    from src.models.dual_encoder import DualEncoder
    from src.losses.contrastive import InfoNCELoss

    model = DualEncoder(vocab_size=5000, embed_dim=256).to(device)
    criterion = InfoNCELoss(temperature=0.07).to(device)

    check("Build model", lambda: None)

    def forward_pass():
        images = torch.randn(4, 3, 224, 224, device=device)
        tokens = torch.randint(0, 5000, (4, 64), device=device)
        img_emb, txt_emb = model(images, tokens)
        assert img_emb.shape == (4, 256), f"Image embed shape: {img_emb.shape}"
        assert txt_emb.shape == (4, 256), f"Text embed shape: {txt_emb.shape}"

    check("Forward pass", forward_pass)

    def loss_backward():
        images = torch.randn(4, 3, 224, 224, device=device)
        tokens = torch.randint(0, 5000, (4, 64), device=device)
        img_emb, txt_emb = model(images, tokens)
        loss_dict = criterion(img_emb, txt_emb)
        loss_dict["loss"].backward()
        assert loss_dict["loss"].item() > 0

    check("Loss + backward", loss_backward)

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {params:,}")
    print()


def test_model2():
    print("=" * 50)
    print("Model 2: Fine-tuned CLIP")
    print("=" * 50)

    from src.models.clip_finetuned import CLIPFineTuned, CLIPTokenizerWrapper
    from src.losses.contrastive import InfoNCELoss

    def build():
        return CLIPFineTuned(embed_dim=256, freeze_backbone=True, unfreeze_layers=0).to(device)

    model = None

    def do_build():
        nonlocal model
        model = build()
    check("Build model + download weights", do_build)

    if model is None:
        print("  [SKIP] Forward/backward (model build failed)")
        return

    criterion = InfoNCELoss(temperature=0.07).to(device)

    def forward_pass():
        images = torch.randn(2, 3, 224, 224, device=device)
        input_ids = torch.randint(0, 49408, (2, 77), device=device)
        attn_mask = torch.ones(2, 77, dtype=torch.long, device=device)
        img_emb, txt_emb = model(images, input_ids, attn_mask)
        assert img_emb.shape == (2, 256)
        assert txt_emb.shape == (2, 256)

    check("Forward pass", forward_pass)

    def loss_backward():
        images = torch.randn(2, 3, 224, 224, device=device)
        input_ids = torch.randint(0, 49408, (2, 77), device=device)
        attn_mask = torch.ones(2, 77, dtype=torch.long, device=device)
        img_emb, txt_emb = model(images, input_ids, attn_mask)
        loss_dict = criterion(img_emb, txt_emb)
        loss_dict["loss"].backward()

    check("Loss + backward", loss_backward)

    def test_tokenizer():
        tok = CLIPTokenizerWrapper(max_len=77)
        result = tok.encode("a red wooden chair with metal legs")
        assert "input_ids" in result
        assert "attention_mask" in result
        assert result["input_ids"].shape[0] == 77

    check("CLIP tokenizer", test_tokenizer)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    print()


def test_model3():
    print("=" * 50)
    print("Model 3: ViT + DistilBERT")
    print("=" * 50)

    from src.models.vit_distilbert import ViTDistilBERTRetrieval, DistilBERTTokenizerWrapper
    from src.losses.contrastive import InfoNCEWithHardNegatives

    model = None

    def do_build():
        nonlocal model
        model = ViTDistilBERTRetrieval(
            embed_dim=256, freeze_vit_layers=8, freeze_bert_layers=4,
        ).to(device)
    check("Build model + download weights", do_build)

    if model is None:
        print("  [SKIP] Forward/backward (model build failed)")
        return

    criterion = InfoNCEWithHardNegatives(temperature=0.07, hard_negative_weight=0.5).to(device)

    def forward_pass():
        images = torch.randn(2, 3, 224, 224, device=device)
        input_ids = torch.randint(0, 30522, (2, 64), device=device)
        attn_mask = torch.ones(2, 64, dtype=torch.long, device=device)
        img_emb, txt_emb = model(images, input_ids, attn_mask)
        assert img_emb.shape == (2, 256)
        assert txt_emb.shape == (2, 256)

    check("Forward pass", forward_pass)

    def loss_backward():
        images = torch.randn(2, 3, 224, 224, device=device)
        input_ids = torch.randint(0, 30522, (2, 64), device=device)
        attn_mask = torch.ones(2, 64, dtype=torch.long, device=device)
        img_emb, txt_emb = model(images, input_ids, attn_mask)
        loss_dict = criterion(img_emb, txt_emb)
        loss_dict["loss"].backward()
        assert "hard_neg_loss" in loss_dict

    check("Loss + backward (with hard negatives)", loss_backward)

    def test_attention():
        images = torch.randn(1, 3, 224, 224, device=device)
        input_ids = torch.randint(0, 30522, (1, 64), device=device)
        attn_mask = torch.ones(1, 64, dtype=torch.long, device=device)
        out = model.forward_with_attention(images, input_ids, attn_mask)
        assert "vit_attentions" in out
        assert "bert_attentions" in out
        assert len(out["vit_attentions"]) == 12  # 12 ViT layers

    check("Forward with attention (for explainability)", test_attention)

    def test_tokenizer():
        tok = DistilBERTTokenizerWrapper(max_len=64)
        result = tok.encode("a red wooden chair with metal legs")
        assert "input_ids" in result
        assert result["input_ids"].shape[0] == 64

    check("DistilBERT tokenizer", test_tokenizer)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    print()


def test_data_pipeline(data_dir, images_dir):
    print("=" * 50)
    print("Data Pipeline")
    print("=" * 50)

    from src.data.dataset import ABORetrievalDataset, collate_fn_simple
    from src.data.tokenizer import SimpleTokenizer
    from torch.utils.data import DataLoader
    import json

    def test_tokenizer():
        tok = SimpleTokenizer(max_len=64)
        with open(f"{data_dir}/train.json") as f:
            texts = [s["text"] for s in json.load(f)]
        tok.build_vocab(texts, min_freq=2, max_vocab=10000)
        ids = tok.encode("a red wooden chair")
        assert len(ids) == 64
        return tok

    tok = None
    def do_tok():
        nonlocal tok
        tok = test_tokenizer()
    check("Build tokenizer from train data", do_tok)

    if tok is None:
        return

    def test_dataset():
        ds = ABORetrievalDataset(
            split_path=f"{data_dir}/train.json",
            images_root=images_dir,
            categories_path=f"{data_dir}/categories.json",
            tokenizer=tok,
        )
        img, tokens, cat = ds[0]
        assert img.shape == (3, 224, 224), f"Image shape: {img.shape}"
        assert tokens.shape == (64,), f"Token shape: {tokens.shape}"
        print(f"    Dataset size: {len(ds)}")
        return ds

    ds = None
    def do_ds():
        nonlocal ds
        ds = test_dataset()
    check("Load dataset + sample item", do_ds)

    if ds is None:
        return

    def test_dataloader():
        loader = DataLoader(ds, batch_size=8, shuffle=True,
                            num_workers=0, collate_fn=collate_fn_simple)
        batch = next(iter(loader))
        imgs, toks, cats = batch
        assert imgs.shape == (8, 3, 224, 224)
        assert toks.shape == (8, 64)

    check("DataLoader batch", test_dataloader)
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-data", nargs=2, metavar=("PROCESSED_DIR", "IMAGES_DIR"),
                        help="Also test data pipeline with real data")
    args = parser.parse_args()

    print()
    all_passed = True

    # Test all models
    test_model1()

    # Models 2 & 3 require downloading pretrained weights on first run
    try:
        test_model2()
    except Exception as e:
        print(f"  [SKIP] Model 2: {e} (may need internet for first download)")
        print()

    try:
        test_model3()
    except Exception as e:
        print(f"  [SKIP] Model 3: {e} (may need internet for first download)")
        print()

    # Optional: test with real data
    if args.with_data:
        test_data_pipeline(args.with_data[0], args.with_data[1])

    print("=" * 50)
    print("Sanity check complete!")
    print("If all checks passed, you're ready to train.")
    print("=" * 50)


if __name__ == "__main__":
    main()
