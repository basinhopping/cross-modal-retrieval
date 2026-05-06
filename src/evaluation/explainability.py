"""
Explainability utilities for Model 3.

Provides:
  - Attention Rollout: Aggregates ViT self-attention across layers to produce
    a single attention map showing which image patches matter most.
  - Grad-CAM for ViT: Gradient-weighted class activation maps adapted for
    Vision Transformers (uses gradients w.r.t. the last attention layer).
  - Text Token Importance: Visualizes which text tokens are most important
    for retrieval by analyzing DistilBERT attention patterns.

References:
  - Abnar & Zuidema, "Quantifying Attention Flow in Transformers" (2020)
  - Chefer et al., "Transformer Interpretability Beyond Attention Visualization" (2021)
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from torchvision import transforms


# Attention Rollout (ViT)

def attention_rollout(
    attentions: tuple[torch.Tensor],
    head_fusion: str = "mean",
    discard_ratio: float = 0.0,
) -> np.ndarray:
    """
    Compute attention rollout from a sequence of ViT attention maps.

    Aggregates attention across all layers by multiplying attention matrices,
    accounting for residual connections (I + A at each layer).

    Args:
        attentions:    Tuple of (B, num_heads, seq_len, seq_len) from ViT.
                       Expects B=1 (single image).
        head_fusion:   How to combine attention heads: 'mean', 'max', or 'min'
        discard_ratio: Fraction of lowest attention values to zero out per layer

    Returns:
        rollout_map: (H_patches, W_patches) numpy array of attention values
                     for the [CLS] token attending to each spatial patch.
    """
    # Process attention maps
    result = None

    for attention in attentions:
        # attention: (1, heads, seq_len, seq_len) — take batch element 0
        attn = attention[0]  # (heads, seq_len, seq_len)

        # Fuse heads
        if head_fusion == "mean":
            attn_fused = attn.mean(dim=0)
        elif head_fusion == "max":
            attn_fused = attn.max(dim=0).values
        elif head_fusion == "min":
            attn_fused = attn.min(dim=0).values
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion}")

        # Optional: discard low-attention values
        if discard_ratio > 0:
            flat = attn_fused.view(-1)
            threshold = flat.quantile(discard_ratio)
            attn_fused = attn_fused.masked_fill(attn_fused < threshold, 0)

        # Add identity for residual connection: A' = 0.5 * I + 0.5 * A
        seq_len = attn_fused.size(0)
        I = torch.eye(seq_len, device=attn_fused.device)
        attn_fused = 0.5 * attn_fused + 0.5 * I

        # Re-normalize rows to sum to 1
        attn_fused = attn_fused / attn_fused.sum(dim=-1, keepdim=True)

        # Accumulate via matrix multiplication
        if result is None:
            result = attn_fused
        else:
            result = attn_fused @ result

    # Extract [CLS] token's attention to all patches
    # result[0, :] = CLS token attending to [CLS, patch_1, ..., patch_N]
    cls_attention = result[0, 1:]  # skip CLS->CLS, keep CLS->patches

    # Reshape to spatial grid
    num_patches = cls_attention.shape[0]
    grid_size = int(num_patches ** 0.5)
    rollout_map = cls_attention.detach().cpu().numpy().reshape(grid_size, grid_size)

    # Normalize to [0, 1]
    rollout_map = (rollout_map - rollout_map.min()) / (rollout_map.max() - rollout_map.min() + 1e-8)

    return rollout_map


# Grad-CAM for ViT

def grad_cam_vit(
    model,
    pixel_values: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target: str = "similarity",
) -> np.ndarray:
    """
    Compute Grad-CAM for a ViT-based model.

    Uses the gradient of the cross-modal similarity w.r.t. the last ViT
    layer's output to produce a spatial importance map.

    Args:
        model:          ViTDistilBERTRetrieval model
        pixel_values:   (1, 3, 224, 224) single image
        input_ids:      (1, max_len) single text
        attention_mask:  (1, max_len)
        target:         What to take gradients of. 'similarity' = cosine sim.

    Returns:
        grad_cam_map: (H_patches, W_patches) numpy array, normalized [0, 1]
    """
    model.eval()

    # Register hook on the last ViT layer
    activations = {}
    gradients = {}

    def forward_hook(module, input, output):
        activations["last_layer"] = output[0]  # hidden states

    def backward_hook(module, grad_input, grad_output):
        gradients["last_layer"] = grad_output[0]

    # Hook into the last encoder layer
    last_layer = model.vit.encoder.layer[-1]
    fwd_handle = last_layer.register_forward_hook(forward_hook)
    bwd_handle = last_layer.register_full_backward_hook(backward_hook)

    try:
        # Forward pass
        model.zero_grad()
        pixel_values.requires_grad_(True)

        vit_out = model.vit(pixel_values=pixel_values)
        image_feats = vit_out.last_hidden_state[:, 0, :]
        image_embeds = F.normalize(model.image_projection(image_feats), dim=-1)

        with torch.no_grad():
            bert_out = model.bert(input_ids=input_ids, attention_mask=attention_mask)
            text_feats = bert_out.last_hidden_state[:, 0, :]
            text_embeds = F.normalize(model.text_projection(text_feats), dim=-1)

        # Compute similarity as the target scalar
        similarity = (image_embeds * text_embeds).sum()

        # Backward
        similarity.backward()

        # Compute Grad-CAM
        acts = activations["last_layer"]    # (1, seq_len, hidden_dim)
        grads = gradients["last_layer"]     # (1, seq_len, hidden_dim)

        # Global average pooling of gradients (importance weights)
        weights = grads.mean(dim=-1, keepdim=True)  # (1, seq_len, 1)

        # Weighted sum of activations
        cam = (weights * acts).sum(dim=-1)  # (1, seq_len)
        cam = F.relu(cam)  # only positive contributions

        # Remove CLS token, reshape to spatial grid
        cam = cam[0, 1:]  # (num_patches,)
        num_patches = cam.shape[0]
        grid_size = int(num_patches ** 0.5)
        cam = cam.detach().cpu().numpy().reshape(grid_size, grid_size)

        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    return cam

# Text Token Importance

def text_token_importance(
    attentions: tuple[torch.Tensor],
    attention_mask: torch.Tensor,
    tokenizer,
    input_ids: torch.Tensor,
) -> list[tuple[str, float]]:
    """
    Compute per-token importance scores from DistilBERT attention.

    Uses the [CLS] token's attention to other tokens, averaged across
    all layers and heads, as a proxy for token importance.

    Args:
        attentions:     Tuple of (1, heads, seq_len, seq_len) from DistilBERT
        attention_mask:  (1, seq_len)
        tokenizer:      DistilBERT tokenizer for decoding
        input_ids:      (1, seq_len)

    Returns:
        List of (token_str, importance_score) tuples, sorted by importance
    """
    # Average [CLS] attention across all layers and heads
    cls_attentions = []
    for attn in attentions:
        # attn: (1, heads, seq_len, seq_len)
        # [CLS] is token 0 -> attn[:, :, 0, :] = CLS attending to all tokens
        cls_attn = attn[0, :, 0, :].mean(dim=0)  # (seq_len,)
        cls_attentions.append(cls_attn)

    avg_cls_attn = torch.stack(cls_attentions).mean(dim=0)  # (seq_len,)

    # Mask out padding
    mask = attention_mask[0].bool()
    avg_cls_attn = avg_cls_attn * mask.float()

    # Decode tokens
    tokens = tokenizer.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    scores = avg_cls_attn.detach().cpu().numpy()

    # Build (token, score) pairs, skip [CLS], [SEP], [PAD]
    results = []
    for tok, score in zip(tokens, scores):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        results.append((tok, float(score)))

    # Normalize scores
    if results:
        max_score = max(s for _, s in results)
        results = [(t, s / (max_score + 1e-8)) for t, s in results]

    return sorted(results, key=lambda x: x[1], reverse=True)

# Visualization helpers

def _unnormalize_image(img_tensor: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet normalization and convert to displayable numpy array."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img_tensor.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img


def visualize_attention_rollout(
    image_tensor: torch.Tensor,
    attentions: tuple[torch.Tensor],
    title: str = "Attention Rollout",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Overlay attention rollout heatmap on the original image.

    Args:
        image_tensor: (3, 224, 224) normalized image tensor
        attentions:   ViT attention tuple
        title:        Plot title
        save_path:    If provided, save figure to this path
    """
    rollout = attention_rollout(attentions)

    # Upscale rollout to image size
    rollout_resized = np.array(
        Image.fromarray((rollout * 255).astype(np.uint8)).resize(
            (224, 224), Image.BICUBIC
        )
    ) / 255.0

    img = _unnormalize_image(image_tensor)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(rollout, cmap="hot", interpolation="nearest")
    axes[1].set_title("Attention Rollout")
    axes[1].axis("off")

    # Overlay
    axes[2].imshow(img)
    axes[2].imshow(rollout_resized, cmap="jet", alpha=0.5)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def visualize_grad_cam(
    image_tensor: torch.Tensor,
    grad_cam_map: np.ndarray,
    title: str = "Grad-CAM",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Overlay Grad-CAM heatmap on the original image.
    """
    cam_resized = np.array(
        Image.fromarray((grad_cam_map * 255).astype(np.uint8)).resize(
            (224, 224), Image.BICUBIC
        )
    ) / 255.0

    img = _unnormalize_image(image_tensor)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(grad_cam_map, cmap="hot", interpolation="nearest")
    axes[1].set_title("Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(img)
    axes[2].imshow(cam_resized, cmap="jet", alpha=0.5)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def visualize_text_importance(
    token_scores: list[tuple[str, float]],
    title: str = "Text Token Importance",
    top_k: int = 15,
    save_path: str | None = None,
) -> plt.Figure:
    """
    Bar chart of text token importance scores.
    """
    top_tokens = token_scores[:top_k]
    tokens = [t for t, _ in top_tokens]
    scores = [s for _, s in top_tokens]

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = cm.YlOrRd(np.array(scores))
    ax.barh(range(len(tokens)), scores, color=colors)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score (normalized)")
    ax.set_title(title)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def full_explainability_panel(
    model,
    image_tensor: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    text_tokenizer,
    query_text: str = "",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Generate a combined explainability panel for a single query:
    - Attention rollout
    - Grad-CAM
    - Text token importance

    Args:
        model:          ViTDistilBERTRetrieval model (on correct device)
        image_tensor:   (1, 3, 224, 224) preprocessed image
        input_ids:      (1, max_len) tokenized text
        attention_mask:  (1, max_len)
        text_tokenizer: DistilBERTTokenizerWrapper for decoding
        query_text:     Original text for title display
        save_path:      If provided, save figure
    """
    model.eval()

    # Get attention weights
    with torch.enable_grad():
        cam = grad_cam_vit(model, image_tensor, input_ids, attention_mask)

    with torch.no_grad():
        output = model.forward_with_attention(image_tensor, input_ids, attention_mask)

    rollout = attention_rollout(output["vit_attentions"])
    token_scores = text_token_importance(
        output["bert_attentions"], attention_mask, text_tokenizer, input_ids
    )

    # Build panel
    fig = plt.figure(figsize=(18, 8))

    img = _unnormalize_image(image_tensor[0])

    # Row 1: Image explainability
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(img)
    ax1.set_title("Original Image", fontsize=11)
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 3, 2)
    rollout_resized = np.array(
        Image.fromarray((rollout * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)
    ) / 255.0
    ax2.imshow(img)
    ax2.imshow(rollout_resized, cmap="jet", alpha=0.5)
    ax2.set_title("Attention Rollout", fontsize=11)
    ax2.axis("off")

    ax3 = fig.add_subplot(2, 3, 3)
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)
    ) / 255.0
    ax3.imshow(img)
    ax3.imshow(cam_resized, cmap="jet", alpha=0.5)
    ax3.set_title("Grad-CAM", fontsize=11)
    ax3.axis("off")

    # Row 2: Text importance + similarity
    ax4 = fig.add_subplot(2, 1, 2)
    top_tokens = token_scores[:12]
    tokens = [t for t, _ in top_tokens]
    scores = [s for _, s in top_tokens]
    colors = cm.YlOrRd(np.array(scores))
    ax4.barh(range(len(tokens)), scores, color=colors)
    ax4.set_yticks(range(len(tokens)))
    ax4.set_yticklabels(tokens, fontsize=10)
    ax4.invert_yaxis()
    ax4.set_xlabel("Importance Score")
    ax4.set_title("Text Token Importance (DistilBERT Attention)", fontsize=11)

    # Compute similarity
    sim = (output["image_embeds"] * output["text_embeds"]).sum().item()
    title = f'Query: "{query_text[:80]}..." | Cosine Similarity: {sim:.4f}'
    plt.suptitle(title, fontsize=12, y=1.02)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
