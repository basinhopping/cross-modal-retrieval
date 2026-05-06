"""
Model 2: Fine-tuned CLIP

Fine-tunes OpenAI's CLIP (ViT-B/32) on ABO product data.
Strategy:
  - Freeze all CLIP backbone layers initially
  - Train only the final projection layers
  - Optionally unfreeze top-N transformer layers based on val performance

Uses HuggingFace transformers CLIPModel for clean access to submodules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


class CLIPFineTuned(nn.Module):
    """
    Fine-tuned CLIP for product retrieval.

    Loads pretrained CLIP ViT-B/32, freezes backbone, and adds trainable
    projection heads that map into a shared embedding space.

    Args:
        embed_dim:       Output embedding dimensionality
        clip_model_name: HuggingFace CLIP model identifier
        freeze_backbone: If True, freeze all CLIP layers except projections
        unfreeze_layers: Number of top vision/text transformer layers to unfreeze
    """

    def __init__(
        self,
        embed_dim: int = 256,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        freeze_backbone: bool = True,
        unfreeze_layers: int = 0,
    ):
        super().__init__()

        self.clip = CLIPModel.from_pretrained(clip_model_name)
        self.clip_hidden_dim = self.clip.config.projection_dim  # 512 for ViT-B/32

        # Custom projection heads (these always train)
        self.image_projection = nn.Sequential(
            nn.Linear(self.clip_hidden_dim, self.clip_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.clip_hidden_dim, embed_dim),
        )

        self.text_projection = nn.Sequential(
            nn.Linear(self.clip_hidden_dim, self.clip_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.clip_hidden_dim, embed_dim),
        )

        self.embed_dim = embed_dim

        if freeze_backbone:
            self._freeze_backbone()
        if unfreeze_layers > 0:
            self._unfreeze_top_layers(unfreeze_layers)

    def _freeze_backbone(self):
        """Freeze all CLIP parameters."""
        for param in self.clip.parameters():
            param.requires_grad = False

    def _unfreeze_top_layers(self, n_layers: int):
        """Unfreeze the top N transformer layers of both vision and text encoders."""
        vision_layers = self.clip.vision_model.encoder.layers
        for layer in vision_layers[-n_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

        text_layers = self.clip.text_model.encoder.layers
        for layer in text_layers[-n_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

        # Also unfreeze final layernorms
        for param in self.clip.vision_model.post_layernorm.parameters():
            param.requires_grad = True
        for param in self.clip.text_model.final_layer_norm.parameters():
            param.requires_grad = True

        print(f"Unfroze top {n_layers} transformer layers in vision and text encoders")

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pixel_values:  (B, 3, 224, 224) preprocessed images
            input_ids:     (B, max_len) tokenized text
            attention_mask: (B, max_len) attention mask

        Returns:
            image_embeds: (B, embed_dim) L2-normalized
            text_embeds:  (B, embed_dim) L2-normalized
        """
        clip_image_feats = self.clip.get_image_features(pixel_values=pixel_values)
        clip_text_feats = self.clip.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask,
        )

        image_embeds = F.normalize(self.image_projection(clip_image_feats), dim=-1)
        text_embeds = F.normalize(self.text_projection(clip_text_feats), dim=-1)

        return image_embeds, text_embeds

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        clip_feats = self.clip.get_image_features(pixel_values=pixel_values)
        return F.normalize(self.image_projection(clip_feats), dim=-1)

    def encode_text(self, input_ids: torch.Tensor,
                     attention_mask: torch.Tensor) -> torch.Tensor:
        clip_feats = self.clip.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask,
        )
        return F.normalize(self.text_projection(clip_feats), dim=-1)


class CLIPTokenizerWrapper:
    """
    Wraps HuggingFace CLIP tokenizer to match the interface expected by
    our Dataset class.  Returns a dict with input_ids and attention_mask.
    """

    def __init__(self, clip_model_name: str = "openai/clip-vit-base-patch32",
                 max_len: int = 77):
        self.processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.max_len = max_len

    def encode(self, text: str) -> dict:
        encoded = self.processor.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }


def collate_fn_clip(batch):
    """Custom collate for CLIP model (handles dict-based tokenizer output)."""
    images, text_dicts, cat_idxs = zip(*batch)

    images = torch.stack(images)
    input_ids = torch.stack([t["input_ids"] for t in text_dicts])
    attention_mask = torch.stack([t["attention_mask"] for t in text_dicts])
    cat_idxs = torch.tensor(cat_idxs, dtype=torch.long)

    return images, input_ids, attention_mask, cat_idxs
