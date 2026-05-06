"""
PyTorch Dataset for ABO cross-modal retrieval.

Returns (image_tensor, text_token_ids, category_idx) tuples.
Supports different tokenization backends for different models.
"""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class ABORetrievalDataset(Dataset):
    """
    ABO dataset for cross-modal retrieval.

    Args:
        split_path:   Path to train.json / val.json / test.json
        images_root:  Path to images/small/ directory
        categories_path: Path to categories.json
        tokenizer:    A tokenizer with an `encode(text) -> list[int]` method.
                      For Model 1: SimpleTokenizer
                      For Model 2: CLIP tokenizer (wrapped)
                      For Model 3: DistilBERT tokenizer (wrapped)
        transform:    torchvision transform for images (default: standard ImageNet normalization)
    """

    def __init__(
        self,
        split_path: str,
        images_root: str,
        categories_path: str,
        tokenizer=None,
        transform=None,
    ):
        with open(split_path) as f:
            self.samples = json.load(f)

        with open(categories_path) as f:
            self.cat2idx = json.load(f)

        self.images_root = Path(images_root)
        self.tokenizer = tokenizer

        self.transform = transform or self.default_transform()

    @staticmethod
    def default_transform(img_size: int = 224):
        """Standard ImageNet-style preprocessing."""
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @staticmethod
    def train_transform(img_size: int = 224):
        """Training augmentations."""
        return transforms.Compose([
            transforms.Resize((int(img_size * 1.1), int(img_size * 1.1))),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @staticmethod
    def clip_transform(img_size: int = 224, train: bool = False):
        """CLIP-specific normalization (different from ImageNet)."""
        aug = []
        if train:
            aug += [
                transforms.Resize((int(img_size * 1.1), int(img_size * 1.1))),
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(),
            ]
        else:
            aug += [transforms.Resize((img_size, img_size))]
        aug += [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
        return transforms.Compose(aug)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        # --- Image ---
        img_path = self.images_root / sample["image_path"]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # --- Text ---
        text = sample["text"]
        if self.tokenizer is not None:
            encoded = self.tokenizer.encode(text)
            # SimpleTokenizer returns list[int]; CLIP/DistilBERT wrappers return dict
            if isinstance(encoded, dict):
                text_tokens = encoded  # dict with input_ids and attention_mask tensors
            else:
                text_tokens = torch.tensor(encoded, dtype=torch.long)
        else:
            text_tokens = text

        # --- Category ---
        cat_idx = self.cat2idx.get(sample["product_type"], -1)

        return image, text_tokens, cat_idx

    def get_all_texts(self) -> list[str]:
        """Return all text descriptions (for building tokenizer vocab)."""
        return [s["text"] for s in self.samples]


def collate_fn_simple(batch):
    """Default collate for SimpleTokenizer (everything is already tensors)."""
    images, text_tokens, cat_idxs = zip(*batch)
    images = torch.stack(images)
    text_tokens = torch.stack(text_tokens)
    cat_idxs = torch.tensor(cat_idxs, dtype=torch.long)
    return images, text_tokens, cat_idxs
