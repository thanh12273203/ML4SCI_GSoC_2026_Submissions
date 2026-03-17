from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LLMJEPALoss(nn.Module):
    """
    Joint autoregressive and JEPA alignment loss for the causal symbolic model.

    Parameters
    ----------
    lambda_jepa: float
        Weight applied to the JEPA alignment term.
    jepa_distance: str
        Distance used to align predictor and target embeddings. Supported
        values are `'cosine'` and `'mse'`.
    ignore_index: int
        Label value ignored by the autoregressive loss.
    eps: float
        Numerical stability term used by cosine normalization.

    .. References::
        Hai Huang, Yann LeCun, and Randall Balestriero.
        [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252).
        *arXiv preprint arXiv:2509.14252*, 2025.
    """
    def __init__(
        self,
        lambda_jepa: float = 1.0,
        jepa_distance: str = 'cosine',
        ignore_index: int = -100,
        eps: float = 1e-8
    ) -> None:
        super().__init__()
        if jepa_distance not in {'cosine', 'mse'}:
            raise ValueError("jepa_distance must be either 'cosine' or 'mse'.")

        self.lambda_jepa = lambda_jepa
        self.jepa_distance = jepa_distance
        self.ignore_index = ignore_index
        self.eps = eps

    def _compute_autoregressive_loss(
        self,
        logits: Tensor,
        labels: Tensor,
        formula_loss_mask: Optional[Tensor] = None
    ) -> Tensor:
        if logits.dim() != 3:
            raise ValueError("logits must have shape (batch_size, seq_len, vocab_size).")
        if labels.dim() != 2:
            raise ValueError("labels must have shape (batch_size, seq_len).")
        if logits.shape[:2] != labels.shape:
            raise ValueError("logits and labels must agree on batch and sequence dimensions.")

        masked_labels = labels.clone()
        if formula_loss_mask is not None:
            if formula_loss_mask.shape != labels.shape:
                raise ValueError("formula_loss_mask must match labels shape.")

            masked_labels = masked_labels.masked_fill(~formula_loss_mask.bool(), self.ignore_index)

        if not torch.any(masked_labels.ne(self.ignore_index)):
            raise ValueError("At least one supervised token is required to compute autoregressive loss.")

        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            masked_labels.reshape(-1),
            ignore_index=self.ignore_index
        )

    def _compute_jepa_loss(
        self,
        predictor_embedding: Tensor,
        target_embedding: Tensor
    ) -> Tensor:
        if predictor_embedding.shape != target_embedding.shape:
            raise ValueError("predictor_embedding and target_embedding must have the same shape.")
        if predictor_embedding.dim() != 2:
            raise ValueError("JEPA embeddings must have shape (batch_size, embed_dim).")

        if self.jepa_distance == 'mse':
            return F.mse_loss(predictor_embedding, target_embedding)

        predictor_unit = F.normalize(predictor_embedding, p=2, dim=-1, eps=self.eps)
        target_unit = F.normalize(target_embedding, p=2, dim=-1, eps=self.eps)
        cosine_similarity = (predictor_unit * target_unit).sum(dim=-1)
        return 1.0 - cosine_similarity.mean()

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        formula_loss_mask: Optional[Tensor] = None,
        predictor_embedding: Optional[Tensor] = None,
        target_embedding: Optional[Tensor] = None,
        task_mode: str = 'jepa'
    ) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
        if task_mode not in {'jepa', 'symreg'}:
            raise ValueError("task_mode must be either 'jepa' or 'symreg'.")

        ar_loss = self._compute_autoregressive_loss(
            logits=logits,
            labels=labels,
            formula_loss_mask=formula_loss_mask
        )

        if task_mode == 'symreg':
            return ar_loss

        if predictor_embedding is None or target_embedding is None:
            raise ValueError("predictor_embedding and target_embedding are required in JEPA mode.")

        jepa_loss = self._compute_jepa_loss(
            predictor_embedding=predictor_embedding,
            target_embedding=target_embedding
        )
        total_loss = ar_loss + self.lambda_jepa * jepa_loss
        return total_loss, ar_loss, jepa_loss
