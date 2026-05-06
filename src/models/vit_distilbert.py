"""
Model 3: ViT + DistilBERT + Explainability

Pairs a Vision Transformer (ViT) image encoder with a fine-tuned DistilBERT
text encoder. Trained with InfoNCE + hard negative mining.

Key differentiators from Model 2:
  - Separate (non-CLIP) pretrained encoders, independently fine-tuned
  - Harder contrastive objective with semi-hard negative mining
  - Explainability via attention rollout (ViT) and Grad-CAM

Architecture:
  Image:  ViT-B/16 (google/vit-base-patch16-224) -> projection MLP -> embed_dim
  Text:   DistilBERT (distilbert-base-uncased) -> [CLS] pooling -> projection MLP -> embed_dim
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, DistilBertModel, DistilBertTokenizer


class ViTDistilBERTRetrieval(nn.Module):
    """
    Model 3: ViT image encoder + DistilBERT text encoder for cross-modal retrieval.

    Args:
        embed_dim:       Shared embedding dimensionality
        vit_model_name:  HuggingFace ViT model identifier
        bert_model_name: HuggingFace DistilBERT model identifier
        freeze_vit_layers: Number of ViT layers to freeze (from bottom). -1 = freeze all.
        freeze_bert_layers: Number of DistilBERT layers to freeze. -1 = freeze all.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        vit_model_name: str = "google/vit-base-patch16-224",
        bert_model_name: str = "distilbert-base-uncased",
        freeze_vit_layers: int = 8,     # freeze bottom 8 of 12 ViT layers
        freeze_bert_layers: int = 4,    # freeze bottom 4 of 6 DistilBERT layers
    ):
        super().__init__()

        # --- Image encoder: ViT ---
        self.vit = ViTModel.from_pretrained(vit_model_name)
        vit_hidden = self.vit.config.hidden_size  # 768

        # --- Text encoder: DistilBERT ---
        self.bert = DistilBertModel.from_pretrained(bert_model_name)
        bert_hidden = self.bert.config.hidden_size  # 768

        # --- Projection heads ---
        self.image_projection = nn.Sequential(
            nn.Linear(vit_hidden, vit_hidden),
            nn.GELU(),
            nn.LayerNorm(vit_hidden),
            nn.Dropout(0.1),
            nn.Linear(vit_hidden, embed_dim),
        )

        self.text_projection = nn.Sequential(
            nn.Linear(bert_hidden, bert_hidden),
            nn.GELU(),
            nn.LayerNorm(bert_hidden),
            nn.Dropout(0.1),
            nn.Linear(bert_hidden, embed_dim),
        )

        self.embed_dim = embed_dim

        # Freeze strategies
        self._freeze_vit_layers(freeze_vit_layers)
        self._freeze_bert_layers(freeze_bert_layers)

    def _freeze_vit_layers(self, n_layers: int):
        """Freeze the bottom n_layers of ViT. -1 = freeze all."""
        # Always freeze embeddings
        for param in self.vit.embeddings.parameters():
            param.requires_grad = False

        if n_layers == -1:
            for param in self.vit.parameters():
                param.requires_grad = False
        elif n_layers > 0:
            for layer in self.vit.encoder.layer[:n_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

    def _freeze_bert_layers(self, n_layers: int):
        """Freeze the bottom n_layers of DistilBERT. -1 = freeze all."""
        # Always freeze embeddings
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

        if n_layers == -1:
            for param in self.bert.parameters():
                param.requires_grad = False
        elif n_layers > 0:
            for layer in self.bert.transformer.layer[:n_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            pixel_values:  (B, 3, 224, 224)
            input_ids:     (B, max_len)
            attention_mask: (B, max_len)

        Returns:
            image_embeds: (B, embed_dim) L2-normalized
            text_embeds:  (B, embed_dim) L2-normalized
        """
        # Image: ViT [CLS] token
        vit_out = self.vit(pixel_values=pixel_values)
        image_feats = vit_out.last_hidden_state[:, 0, :]  # [CLS] token -> (B, 768)

        # Text: DistilBERT [CLS] token
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_feats = bert_out.last_hidden_state[:, 0, :]  # [CLS] token -> (B, 768)

        # Project
        image_embeds = F.normalize(self.image_projection(image_feats), dim=-1)
        text_embeds = F.normalize(self.text_projection(text_feats), dim=-1)

        return image_embeds, text_embeds

    def forward_with_attention(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict:
        """
        Forward pass that also returns attention weights for explainability.

        Returns dict with image_embeds, text_embeds, vit_attentions, bert_attentions.
        """
        vit_out = self.vit(pixel_values=pixel_values, output_attentions=True)
        image_feats = vit_out.last_hidden_state[:, 0, :]

        bert_out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        text_feats = bert_out.last_hidden_state[:, 0, :]

        image_embeds = F.normalize(self.image_projection(image_feats), dim=-1)
        text_embeds = F.normalize(self.text_projection(text_feats), dim=-1)

        return {
            "image_embeds": image_embeds,
            "text_embeds": text_embeds,
            "vit_attentions": vit_out.attentions,      # tuple of (B, heads, seq, seq)
            "bert_attentions": bert_out.attentions,     # tuple of (B, heads, seq, seq)
            "vit_hidden_states": vit_out.last_hidden_state,
        }

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vit_out = self.vit(pixel_values=pixel_values)
        image_feats = vit_out.last_hidden_state[:, 0, :]
        return F.normalize(self.image_projection(image_feats), dim=-1)

    def encode_text(self, input_ids: torch.Tensor,
                     attention_mask: torch.Tensor) -> torch.Tensor:
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_feats = bert_out.last_hidden_state[:, 0, :]
        return F.normalize(self.text_projection(text_feats), dim=-1)


class DistilBERTTokenizerWrapper:
    """
    Wraps DistilBERT tokenizer for compatibility with our Dataset class.
    Returns dict with input_ids and attention_mask.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased", max_len: int = 64):
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.max_len = max_len

    def encode(self, text: str) -> dict:
        encoded = self.tokenizer(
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


def collate_fn_vit_bert(batch):
    """Custom collate for ViT+DistilBERT model."""
    images, text_dicts, cat_idxs = zip(*batch)

    images = torch.stack(images)
    input_ids = torch.stack([t["input_ids"] for t in text_dicts])
    attention_mask = torch.stack([t["attention_mask"] for t in text_dicts])
    cat_idxs = torch.tensor(cat_idxs, dtype=torch.long)

    return images, input_ids, attention_mask, cat_idxs
