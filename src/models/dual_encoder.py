"""
Model 1: Custom Dual-Encoder

- Image encoder: CNN built from scratch (no pretrained weights)
- Text encoder: Embedding layer + MLP
- Both project into a shared embedding space for contrastive learning

This is the baseline model. Intentionally simple architecture to
demonstrate learning cross-modal alignment from scratch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> optional MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CustomCNNEncoder(nn.Module):
    """
    Simple CNN image encoder built from scratch.

    Architecture: 5 conv blocks with increasing channels, global average
    pooling, then a projection MLP to the shared embedding dimension.

    Input: (B, 3, 224, 224)
    Output: (B, embed_dim)
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()

        # Feature extractor: 224 -> 112 -> 56 -> 28 -> 14 -> 7
        self.features = nn.Sequential(
            ConvBlock(3, 64),       # 224 -> 112
            ConvBlock(64, 128),     # 112 -> 56
            ConvBlock(128, 256),    # 56  -> 28
            ConvBlock(256, 512),    # 28  -> 14
            ConvBlock(512, 512),    # 14  -> 7
        )

        self.pool = nn.AdaptiveAvgPool2d(1)  # 7x7 -> 1x1

        # Projection to shared embedding space
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)          # (B, 512)
        x = self.projector(x)                 # (B, embed_dim)
        return x


class TextMLPEncoder(nn.Module):
    """
    Simple text encoder: Embedding + mean pooling + MLP projection.

    Input: (B, max_len) integer token IDs
    Output: (B, embed_dim)
    """

    def __init__(
        self,
        vocab_size: int,
        word_embed_dim: int = 128,
        hidden_dim: int = 512,
        embed_dim: int = 256,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, word_embed_dim, padding_idx=padding_idx
        )
        self.projector = nn.Sequential(
            nn.Linear(word_embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: (B, max_len)
        embeds = self.embedding(token_ids)     # (B, max_len, word_embed_dim)

        # Mean pooling over non-padding tokens
        mask = (token_ids != 0).unsqueeze(-1).float()  # (B, max_len, 1)
        pooled = (embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)

        return self.projector(pooled)          # (B, embed_dim)


class DualEncoder(nn.Module):
    """
    Model 1: Full dual-encoder combining image CNN and text MLP.

    Forward pass returns normalized embeddings from both modalities.
    """

    def __init__(self, vocab_size: int, embed_dim: int = 256):
        super().__init__()
        self.image_encoder = CustomCNNEncoder(embed_dim=embed_dim)
        self.text_encoder = TextMLPEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
        )
        self.embed_dim = embed_dim

    def forward(
        self,
        images: torch.Tensor,
        text_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images:      (B, 3, 224, 224)
            text_tokens: (B, max_len)

        Returns:
            image_embeds: (B, embed_dim) L2-normalized
            text_embeds:  (B, embed_dim) L2-normalized
        """
        image_embeds = self.image_encoder(images)
        text_embeds = self.text_encoder(text_tokens)

        # Normalize (loss also normalizes, but useful for inference)
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        return image_embeds, text_embeds

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images only (for retrieval at inference)."""
        return F.normalize(self.image_encoder(images), dim=-1)

    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        """Encode text only (for retrieval at inference)."""
        return F.normalize(self.text_encoder(text_tokens), dim=-1)
