"""
Contrastive losses for cross-modal retrieval.

InfoNCE (symmetric) is used for all three models. Model 3 adds
hard negative mining on top.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """
    Symmetric InfoNCE (NT-Xent) loss for cross-modal contrastive learning.

    Given a batch of N (image_embedding, text_embedding) pairs, treats the
    diagonal as positive pairs and all off-diagonal entries as negatives.

    This is the same loss used by CLIP.

    Args:
        temperature: Learnable or fixed temperature scaling parameter.
        learnable_temp: If True, temperature is a learnable parameter.
    """

    def __init__(self, temperature: float = 0.07, learnable_temp: bool = True):
        super().__init__()
        if learnable_temp:
            self.temperature = nn.Parameter(torch.tensor(temperature).log())
        else:
            self.register_buffer("temperature", torch.tensor(temperature).log())

    def forward(
        self,
        image_embeds: torch.Tensor,   # (B, D)
        text_embeds: torch.Tensor,    # (B, D)
    ) -> dict[str, torch.Tensor]:
        """
        Compute symmetric InfoNCE loss.

        Returns a dict with 'loss', 'i2t_loss', 't2i_loss', and 'temperature'.
        """
        # Normalize embeddings
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        # Temperature (exponentiate if learnable log-temperature)
        temp = self.temperature.exp().clamp(min=1e-4, max=100.0)

        # Cosine similarity matrix: (B, B)
        logits = image_embeds @ text_embeds.T / temp

        # Labels: diagonal is the positive pair
        batch_size = logits.size(0)
        labels = torch.arange(batch_size, device=logits.device)

        # Symmetric cross-entropy
        loss_i2t = F.cross_entropy(logits, labels)        # image -> text
        loss_t2i = F.cross_entropy(logits.T, labels)      # text -> image
        loss = (loss_i2t + loss_t2i) / 2.0

        return {
            "loss": loss,
            "i2t_loss": loss_i2t,
            "t2i_loss": loss_t2i,
            "temperature": temp.item(),
        }


class InfoNCEWithHardNegatives(InfoNCELoss):
    """
    InfoNCE loss with semi-hard negative mining (for Model 3).

    Adds extra negative pairs from the hardest in-batch negatives
    to sharpen the contrastive signal.
    """

    def __init__(self, temperature: float = 0.07, learnable_temp: bool = True,
                 hard_negative_weight: float = 0.5):
        super().__init__(temperature, learnable_temp)
        self.hard_negative_weight = hard_negative_weight

    def forward(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Standard InfoNCE
        result = super().forward(image_embeds, text_embeds)

        # Additionally compute hard-negative focused loss:
        # For each anchor, upweight the loss contribution from the
        # hardest negative (highest similarity non-match)
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)
        temp = self.temperature.exp().clamp(min=1e-4, max=100.0)

        sim = image_embeds @ text_embeds.T / temp
        batch_size = sim.size(0)

        # Mask out positives
        mask = ~torch.eye(batch_size, dtype=torch.bool, device=sim.device)

        # Hardest negative for each image query
        hard_neg_sim_i2t = sim.masked_fill(~mask, float("-inf")).max(dim=1).values
        # Hardest negative for each text query
        hard_neg_sim_t2i = sim.T.masked_fill(~mask, float("-inf")).max(dim=1).values

        # Positive similarities
        pos_sim = sim.diag()

        # Margin-style hard negative loss: push positives above hardest negatives
        hard_loss_i2t = F.relu(hard_neg_sim_i2t - pos_sim + 0.2).mean()
        hard_loss_t2i = F.relu(hard_neg_sim_t2i - pos_sim + 0.2).mean()
        hard_loss = (hard_loss_i2t + hard_loss_t2i) / 2.0

        total_loss = result["loss"] + self.hard_negative_weight * hard_loss
        result["loss"] = total_loss
        result["hard_neg_loss"] = hard_loss

        return result
