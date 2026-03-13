from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn

from .embeddings import TokenEmbedding
from .feedforward import Feedforward
from .positional_encoding import SinusoidalPositionalEncoding
from ..configs import TransformerConfig


def build_causal_attention_mask(
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32
) -> Tensor:
    causal_mask = torch.full(
        (seq_len, seq_len),
        fill_value=float('-inf'),
        dtype=dtype,
        device=device
    )
    return torch.triu(causal_mask, diagonal=1)


def _normalize_padding_mask(
    input_ids: Tensor,
    attention_mask: Optional[Tensor],
    pad_token_id: int
) -> Tensor:
    if attention_mask is None:
        return input_ids.eq(pad_token_id)
    if attention_mask.dtype == torch.bool:
        return ~attention_mask
    
    return attention_mask.eq(0)


def _expand_key_padding_mask(
    padding_mask: Optional[Tensor],
    dtype: torch.dtype
) -> Optional[Tensor]:
    if padding_mask is None:
        return None
    additive_padding_mask = torch.zeros(
        padding_mask.shape,
        dtype=dtype,
        device=padding_mask.device
    )
    return additive_padding_mask.masked_fill(padding_mask, float('-inf'))


def build_block_additive_attention_mask(
    input_ids: Tensor,
    pred_token_id: int,
    attention_mask: Optional[Tensor] = None,
    pad_token_id: int = 0,
    num_heads: int = 1,
    dtype: torch.dtype = torch.float32
) -> Tensor:
    """
    Build a JEPA block additive mask for packed dual-view sequences.

    Parameters
    ----------
    input_ids: Tensor
        Packed token ids of shape `(batch_size, seq_len)`.
    pred_token_id: int
        Token id corresponding to `[PRED]`.
    attention_mask: Tensor, optional
        Valid-token mask where non-zero or `True` means the token is present.
    pad_token_id: int, optional
        Padding token id used when `attention_mask` is not provided.
    num_heads: int, optional
        Number of attention heads. The mask is repeated per head when needed.
    dtype: torch.dtype, optional
        Floating dtype for the additive mask.

    Returns
    -------
    Tensor
        Additive mask of shape `(batch_size * num_heads, seq_len, seq_len)`.
    """
    if pred_token_id is None:
        raise ValueError("pred_token_id must be provided to build the JEPA block mask.")

    batch_size, seq_len = input_ids.shape
    padding_mask = _normalize_padding_mask(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pad_token_id=pad_token_id
    )
    causal_mask = build_causal_attention_mask(
        seq_len=seq_len,
        device=input_ids.device,
        dtype=dtype
    )

    batch_masks = []
    for batch_index in range(batch_size):
        valid_positions = (~padding_mask[batch_index]).nonzero(as_tuple=False).flatten()
        if valid_positions.numel() == 0:
            raise ValueError("Each packed sequence must contain at least one valid token.")

        pred_positions = (
            (input_ids[batch_index] == pred_token_id) & (~padding_mask[batch_index])
        ).nonzero(as_tuple=False).flatten()
        if pred_positions.numel() != 1:
            raise ValueError("Each packed sequence must contain exactly one [PRED] token.")

        pred_position = int(pred_positions.item())
        last_valid_position = int(valid_positions[-1].item())
        batch_mask = causal_mask.clone()

        if pred_position + 1 <= last_valid_position:
            batch_mask[pred_position + 1:last_valid_position + 1, :pred_position + 1] = float('-inf')

        batch_masks.append(batch_mask)

    stacked_mask = torch.stack(batch_masks, dim=0)
    if num_heads > 1:
        stacked_mask = stacked_mask.repeat_interleave(num_heads, dim=0)

    return stacked_mask


class CausalTransformerBlock(nn.Module):
    """
    Transformer decoder-only block with causal self-attention.

    Parameters
    ----------
    embed_dim: int
        Hidden size of the transformer.
    num_heads: int
        Number of self-attention heads.
    feedforward_dim: int
        Hidden size of the feedforward network.
    dropout: float
        Dropout probability.
    """
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.layer_norm1 = nn.LayerNorm(normalized_shape=embed_dim)
        self.feedforward = Feedforward(
            embed_dim=embed_dim,
            feedforward_dim=feedforward_dim,
            dropout=dropout
        )
        self.dropout2 = nn.Dropout(dropout)
        self.layer_norm2 = nn.LayerNorm(normalized_shape=embed_dim)

    def forward(
        self,
        x: Tensor,
        padding_mask: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None
    ) -> Tensor:
        additive_padding_mask = _expand_key_padding_mask(
            padding_mask=padding_mask,
            dtype=x.dtype
        )

        residual = x
        attention_output, _ = self.self_attention(
            x,
            x,
            x,
            key_padding_mask=additive_padding_mask,
            attn_mask=attention_mask,
            need_weights=False
        )
        x = residual + self.dropout1(attention_output)
        x = self.layer_norm1(x)

        residual = x
        x = self.feedforward(x)
        x = residual + self.dropout2(x)
        x = self.layer_norm2(x)
        return x


class CausalTransformerBackbone(nn.Module):
    def __init__(
        self,
        num_layers: int = 6,
        embed_dim: int = 256,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            CausalTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                feedforward_dim=feedforward_dim,
                dropout=dropout
            ) for _ in range(num_layers)
        ])
        self.final_layer_norm = nn.LayerNorm(normalized_shape=embed_dim)

    def forward(
        self,
        x: Tensor,
        padding_mask: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None
    ) -> Tensor:
        for layer in self.layers:
            x = layer(
                x=x,
                padding_mask=padding_mask,
                attention_mask=attention_mask
            )

        return self.final_layer_norm(x)


class LLMJEPATransformer(nn.Module):
    """
    Causal transformer model for symbolic regression and JEPA pretraining.

    Parameters
    ----------
    config: TransformerConfig, optional
        Configuration object containing model hyperparameters. If not provided, default values will be used.
    vocab_size: int, optional
        Size of the vocabulary.
    num_layers: int, optional
        Number of layers in the causal transformer.
    num_heads: int, optional
        Number of attention heads.
    embed_dim: int, optional
        Dimensionality of the embedding space.
    dropout: float, optional
        Dropout rate.
    max_seq_len: int, optional
        Maximum sequence length.
    pad_token_id: int, optional
        Token ID used for padding sequences.
    pred_token_id: int, optional
        Token ID used for the prediction token in JEPA mode.
    task_mode: str, optional
        Mode of operation, either 'symreg' or 'jepa'.
          - `jepa`: The model is in JEPA pretraining mode.
          - `symreg`: The model is in symbolic regression mode.

    .. References::
        Hai Huang, Yann LeCun, and Randall Balestriero.
        [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252).
        *arXiv preprint arXiv:2509.14252*, 2025.

        Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Åukasz Kaiser, and Illia Polosukhin.
        [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
        *Advances in Neural Information Processing Systems*, 30, 2017.
    """
    def __init__(
        self,
        config: Optional[TransformerConfig] = None,
        # Parameters below can override config if supplied explicitly
        vocab_size: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        pred_token_id: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        num_layers: Optional[int] = None,
        num_heads: Optional[int] = None,
        embed_dim: Optional[int] = None,
        dropout: Optional[float] = None,
        task_mode: Optional[str] = None
    ) -> None:
        super().__init__()

        if config is not None:
            self.vocab_size = vocab_size if vocab_size is not None else config.vocab_size
            self.pad_token_id = pad_token_id if pad_token_id is not None else config.pad_token_id
            self.pred_token_id = pred_token_id if pred_token_id is not None else config.pred_token_id
            self.max_seq_len = max_seq_len if max_seq_len is not None else config.max_seq_len
            self.num_layers = num_layers if num_layers is not None else config.num_layers
            self.num_heads = num_heads if num_heads is not None else config.num_heads
            self.embed_dim = embed_dim if embed_dim is not None else config.embed_dim
            self.dropout = dropout if dropout is not None else config.dropout
            self.task_mode = task_mode if task_mode is not None else config.task_mode
        else:
            self.vocab_size = vocab_size if vocab_size is not None else 160
            self.pad_token_id = pad_token_id if pad_token_id is not None else 0
            self.pred_token_id = pred_token_id if pred_token_id is not None else None
            self.max_seq_len = max_seq_len if max_seq_len is not None else 512
            self.num_layers = num_layers if num_layers is not None else 6
            self.num_heads = num_heads if num_heads is not None else 8
            self.embed_dim = embed_dim if embed_dim is not None else 256
            self.dropout = dropout if dropout is not None else 0.1
            self.task_mode = task_mode if task_mode is not None else 'symreg'

        if self.embed_dim % self.num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        if self.task_mode not in {'symreg', 'jepa'}:
            raise ValueError("task_mode must be either 'symreg' or 'jepa'.")

        self.embedding = TokenEmbedding(self.vocab_size, self.embed_dim)
        self.encoding = SinusoidalPositionalEncoding(
            self.embed_dim,
            max_len=self.max_seq_len,
            dropout=self.dropout
        )
        self.backbone = CausalTransformerBackbone(
            num_layers=self.num_layers,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            feedforward_dim=self.embed_dim * 4,
            dropout=self.dropout
        )
        self.fc = nn.Linear(self.embed_dim, self.vocab_size)

    def _prepare_attention_mask(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor],
        additive_attention_mask: Optional[Tensor],
        task_mode: str
    ) -> Tensor:
        sequence_length = input_ids.size(1)
        causal_mask = build_causal_attention_mask(
            sequence_length=sequence_length,
            device=input_ids.device,
            dtype=torch.float32
        )

        if task_mode == 'jepa':
            if self.pred_token_id is None:
                raise ValueError("pred_token_id must be configured for JEPA mode.")
            if additive_attention_mask is None:
                additive_attention_mask = build_block_additive_attention_mask(
                    input_ids=input_ids,
                    pred_token_id=self.pred_token_id,
                    attention_mask=attention_mask,
                    pad_token_id=self.pad_token_id,
                    num_heads=self.num_heads,
                    dtype=torch.float32
                )

        if additive_attention_mask is None:
            return causal_mask

        if additive_attention_mask.dim() == 2:
            return causal_mask + additive_attention_mask

        if additive_attention_mask.dim() != 3:
            raise ValueError("additive_attention_mask must have rank 2 or 3.")

        batch_size = input_ids.size(0)
        causal_batch_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1)
        if additive_attention_mask.size(0) == batch_size:
            combined_mask = causal_batch_mask + additive_attention_mask
            return combined_mask.repeat_interleave(self.num_heads, dim=0)
        if additive_attention_mask.size(0) == batch_size * self.num_heads:
            repeated_causal_mask = causal_batch_mask.repeat_interleave(self.num_heads, dim=0)
            return repeated_causal_mask + additive_attention_mask

        raise ValueError("additive_attention_mask batch dimension is incompatible with the configured number of heads.")

    def _extract_jepa_embeddings(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        padding_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        if self.pred_token_id is None:
            raise ValueError("pred_token_id must be configured for JEPA mode.")

        batch_size = input_ids.size(0)
        valid_mask = ~padding_mask
        pred_mask = (input_ids == self.pred_token_id) & valid_mask
        pred_counts = pred_mask.sum(dim=1)
        if not torch.all(pred_counts == 1):
            raise ValueError("Each JEPA input must contain exactly one [PRED] token.")

        batch_indices = torch.arange(batch_size, device=input_ids.device)
        predictor_positions = pred_mask.float().argmax(dim=1)
        predictor_embedding = hidden_states[batch_indices, predictor_positions]

        valid_positions = torch.arange(
            input_ids.size(1),
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, -1)
        valid_positions = valid_positions.masked_fill(~valid_mask, -1)
        target_positions = valid_positions.max(dim=1).values
        if torch.any(target_positions <= predictor_positions):
            raise ValueError("JEPA packed inputs must place formula tokens after [PRED].")

        target_embedding = hidden_states[batch_indices, target_positions]
        return predictor_embedding, target_embedding

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        additive_attention_mask: Optional[Tensor] = None
    ) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
        padding_mask = _normalize_padding_mask(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pad_token_id=self.pad_token_id
        )
        combined_attention_mask = self._prepare_attention_mask(
            input_ids=input_ids,
            attention_mask=attention_mask,
            additive_attention_mask=additive_attention_mask,
            task_mode=self.task_mode
        )

        hidden_states = self.embedding(input_ids)
        hidden_states = self.encoding(hidden_states)
        hidden_states = self.backbone(
            x=hidden_states,
            padding_mask=padding_mask,
            attention_mask=combined_attention_mask
        )
        logits = self.fc(hidden_states)

        if self.task_mode == 'jepa':
            predictor_embedding, target_embedding = self._extract_jepa_embeddings(
                hidden_states=hidden_states,
                input_ids=input_ids,
                padding_mask=padding_mask
            )
            return logits, predictor_embedding, target_embedding

        return logits
