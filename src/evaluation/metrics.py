"""
Evaluation metrics for cross-modal retrieval.

Computes Recall@K for text-to-image and image-to-image retrieval.
Supports all three model architectures via a unified encoding interface.
"""

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def encode_dataset(model, dataloader: DataLoader, device: torch.device,
                   model_type: str = "dual_encoder"):
    """
    Encode all samples in a dataloader into image and text embedding matrices.

    Args:
        model:      The retrieval model
        dataloader: DataLoader for the split to encode
        device:     torch device
        model_type: 'dual_encoder' | 'clip_finetuned' | 'vit_distilbert'

    Returns:
        image_embeds: (N, D) numpy array
        text_embeds:  (N, D) numpy array
        categories:   (N,) numpy array of category indices
    """
    model.eval()

    all_image_embeds = []
    all_text_embeds = []
    all_categories = []

    for batch in tqdm(dataloader, desc="Encoding"):
        if model_type == "dual_encoder":
            images, text_tokens, cat_idxs = batch
            images = images.to(device)
            text_tokens = text_tokens.to(device)
            img_emb, txt_emb = model(images, text_tokens)
        else:
            # CLIP and ViT+DistilBERT use (images, input_ids, attention_mask, cat_idxs)
            images, input_ids, attention_mask, cat_idxs = batch
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            img_emb, txt_emb = model(images, input_ids, attention_mask)

        all_image_embeds.append(img_emb.cpu())
        all_text_embeds.append(txt_emb.cpu())
        all_categories.append(cat_idxs)

    image_embeds = torch.cat(all_image_embeds).numpy()
    text_embeds = torch.cat(all_text_embeds).numpy()
    categories = torch.cat(all_categories).numpy()

    return image_embeds, text_embeds, categories


def compute_recall_at_k(
    query_embeds: np.ndarray,
    gallery_embeds: np.ndarray,
    k_values: list[int] = [1, 5, 10],
    exclude_self: bool = False,
) -> dict[str, float]:
    """
    Compute Recall@K where the correct match for query[i] is gallery[i].

    Args:
        query_embeds:   (N, D) query modality embeddings
        gallery_embeds: (N, D) gallery modality embeddings
        k_values:       List of K values
        exclude_self:   If True, exclude the diagonal (for I2I where query=gallery)

    Returns:
        Dict mapping 'R@1', 'R@5', etc. to recall percentages
    """
    n = query_embeds.shape[0]

    # Normalize
    query_norm = query_embeds / (np.linalg.norm(query_embeds, axis=1, keepdims=True) + 1e-8)
    gallery_norm = gallery_embeds / (np.linalg.norm(gallery_embeds, axis=1, keepdims=True) + 1e-8)

    max_k = max(k_values)
    results = {f"R@{k}": 0.0 for k in k_values}

    # Compute in chunks to avoid OOM on large test sets
    chunk_size = 512

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = query_norm[start:end]       # (chunk_sz, D)
        sim = chunk @ gallery_norm.T        # (chunk_sz, N)

        if exclude_self:
            # Zero out self-similarity so self isn't top-1
            for i_local in range(end - start):
                sim[i_local, start + i_local] = -1.0

        # Sort once per query (descending similarity)
        sorted_indices = np.argsort(-sim, axis=1)  # (chunk_sz, N)

        for i_local in range(end - start):
            i_global = start + i_local
            # Find rank of the correct match
            ranked = sorted_indices[i_local]
            for k in k_values:
                safe_k = min(k, n - (1 if exclude_self else 0))
                if i_global in ranked[:safe_k]:
                    results[f"R@{k}"] += 1.0

    for k in k_values:
        results[f"R@{k}"] = 100.0 * results[f"R@{k}"] / n

    return results


def compute_median_rank(
    query_embeds: np.ndarray,
    gallery_embeds: np.ndarray,
    exclude_self: bool = False,
) -> float:
    """Compute median rank of the correct match across all queries."""
    n = query_embeds.shape[0]
    query_norm = query_embeds / (np.linalg.norm(query_embeds, axis=1, keepdims=True) + 1e-8)
    gallery_norm = gallery_embeds / (np.linalg.norm(gallery_embeds, axis=1, keepdims=True) + 1e-8)

    ranks = []
    chunk_size = 256
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = query_norm[start:end] @ gallery_norm.T
        if exclude_self:
            for i_local in range(end - start):
                sim[i_local, start + i_local] = -1.0
        for i_local in range(end - start):
            i_global = start + i_local
            # Rank = number of items with higher similarity + 1
            rank = (sim[i_local] > sim[i_local, i_global]).sum() + 1
            ranks.append(rank)

    return float(np.median(ranks))


def full_evaluation(
    model,
    dataloader: DataLoader,
    device: torch.device,
    k_values: list[int] = [1, 5, 10],
    model_type: str = "dual_encoder",
) -> dict[str, dict[str, float]]:
    """
    Run full evaluation: text-to-image and image-to-image retrieval.

    Returns:
        {
            'text_to_image': {'R@1': ..., 'R@5': ..., 'R@10': ..., 'MedR': ...},
            'image_to_image': {'R@1': ..., 'R@5': ..., 'R@10': ..., 'MedR': ...},
        }
    """
    image_embeds, text_embeds, categories = encode_dataset(
        model, dataloader, device, model_type
    )

    # Text-to-Image
    t2i = compute_recall_at_k(text_embeds, image_embeds, k_values)
    t2i["MedR"] = compute_median_rank(text_embeds, image_embeds)

    # Image-to-Image (exclude self so R@1 isn't trivially 100%)
    i2i = compute_recall_at_k(image_embeds, image_embeds, k_values, exclude_self=True)
    i2i["MedR"] = compute_median_rank(image_embeds, image_embeds, exclude_self=True)

    print("\n--- Retrieval Results ---")
    print("Text-to-Image:")
    for k, v in t2i.items():
        print(f"  {k}: {v:.2f}{'%' if k.startswith('R') else ''}")
    print("Image-to-Image:")
    for k, v in i2i.items():
        print(f"  {k}: {v:.2f}{'%' if k.startswith('R') else ''}")

    return {"text_to_image": t2i, "image_to_image": i2i}
