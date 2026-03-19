from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn

from ..configs import TransformerConfig
from .embeddings import TokenEmbedding
from .feedforward import Feedforward
from .positional_encoding import SinusoidalPositionalEncoding


def build_block_additive_attn_mask(
    input_ids: Tensor,
    pred_token_id: int,
    attn_mask: Optional[Tensor] = None,
    pad_token_id: int = 0,
    num_heads: int = 1,
    dtype: torch.dtype = torch.float32
) -> Tensor:
    if pred_token_id is None:
        raise ValueError("pred_token_id must be provided to build the JEPA block mask.")

    key_padding_mask, causal_attn_mask = prepare_attn_masks(
        input_ids=input_ids,
        pad_token_id=pad_token_id,
        attn_mask=attn_mask,
        num_heads=num_heads,
        dtype=dtype
    )

    batch_size, seq_len = input_ids.shape
    if causal_attn_mask.dim() == 2:
        causal_attn_mask = causal_attn_mask.unsqueeze(0).expand(batch_size, -1, -1)
    else:
        causal_attn_mask = causal_attn_mask.view(batch_size, num_heads, seq_len, seq_len)[:, 0]

    batch_masks = []
    for batch_index in range(batch_size):
        valid_positions = (~key_padding_mask[batch_index]).nonzero(as_tuple=False).flatten()
        if valid_positions.numel() == 0:
            raise ValueError("Each packed sequence must contain at least one valid token.")

        pred_positions = (
            (input_ids[batch_index] == pred_token_id) & (~key_padding_mask[batch_index])
        ).nonzero(as_tuple=False).flatten()
        if pred_positions.numel() != 1:
            raise ValueError("Each packed sequence must contain exactly one [PRED] token.")

        pred_position = int(pred_positions.item())
        last_valid_position = int(valid_positions[-1].item())
        batch_attn_mask = causal_attn_mask[batch_index].clone()

        if pred_position + 1 <= last_valid_position:
            batch_attn_mask[pred_position + 1:last_valid_position + 1, :pred_position + 1] = float('-inf')

        batch_masks.append(batch_attn_mask)

    stacked_attn_mask = torch.stack(batch_masks, dim=0)
    if num_heads > 1:
        stacked_attn_mask = stacked_attn_mask.repeat_interleave(num_heads, dim=0)

    return stacked_attn_mask


def prepare_attn_masks(
    input_ids: Tensor,
    pad_token_id: int,
    additive_attn_mask: Optional[Tensor] = None,
    attn_mask: Optional[Tensor] = None,
    num_heads: int = 1,
    dtype: torch.dtype = torch.float32
) -> Tuple[Tensor, Tensor]:
    if attn_mask is None:
        key_padding_mask = input_ids.eq(pad_token_id)
    elif attn_mask.dtype == torch.bool:
        key_padding_mask = ~attn_mask
    else:
        key_padding_mask = attn_mask.eq(0)

    batch_size, seq_len = input_ids.shape
    causal_attn_mask = torch.full(
        (seq_len, seq_len),
        fill_value=float('-inf'),
        dtype=dtype,
        device=input_ids.device
    )
    causal_attn_mask = torch.triu(causal_attn_mask, diagonal=1)

    if additive_attn_mask is None:
        return key_padding_mask, causal_attn_mask

    if additive_attn_mask.dim() == 2:
        return key_padding_mask, causal_attn_mask + additive_attn_mask

    if additive_attn_mask.dim() != 3:
        raise ValueError("additive_attn_mask must have rank 2 or 3.")

    causal_batch_attn_mask = causal_attn_mask.unsqueeze(0).expand(batch_size, -1, -1)
    if additive_attn_mask.size(0) == batch_size:
        combined_attn_mask = causal_batch_attn_mask + additive_attn_mask
        return key_padding_mask, combined_attn_mask.repeat_interleave(num_heads, dim=0)

    if additive_attn_mask.size(0) == batch_size * num_heads:
        repeated_causal_attn_mask = causal_batch_attn_mask.repeat_interleave(num_heads, dim=0)
        return key_padding_mask, repeated_causal_attn_mask + additive_attn_mask

    raise ValueError("additive_attn_mask batch dimension is incompatible with the configured number of heads.")


class CausalTransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        dropout: float = 0.1
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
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
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None
    ) -> Tensor:
        additive_key_padding_mask = None
        if key_padding_mask is not None:
            additive_key_padding_mask = torch.zeros(
                key_padding_mask.shape,
                dtype=x.dtype,
                device=key_padding_mask.device
            )
            additive_key_padding_mask = additive_key_padding_mask.masked_fill(
                key_padding_mask,
                float('-inf')
            )

        residual = x
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=additive_key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False
        )
        x = self.dropout1(x)
        x = residual + x
        x = self.layer_norm1(x)

        residual = x
        x = self.feedforward(x)
        x = self.dropout2(x)
        x = residual + x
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
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            CausalTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                feedforward_dim=feedforward_dim,
                dropout=dropout
            ) for _ in range(num_layers)
        ])

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None
    ) -> Tensor:
        for layer in self.layers:
            x = layer(
                x=x,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask
            )

        return x


class LLMJEPATransformer(nn.Module):
    """
    Causal transformer model for symbolic regression and JEPA pretraining.

    Parameters
    ----------
    config: TransformerConfig, optional
        Configuration object containing model hyperparameters. If not provided, default values will be used.
    vocab_size: int, optional
        Size of the vocabulary.
    pad_token_id: int, optional
        Token ID used for padding sequences.
    pred_token_id: int, optional
        Token ID used for the prediction token in JEPA mode.
    max_seq_len: int, optional
        Maximum sequence length.
    num_layers: int, optional
        Number of layers in the causal transformer.
    num_heads: int, optional
        Number of attention heads.
    embed_dim: int, optional
        Dimensionality of the embedding space.
    dropout: float, optional
        Dropout rate.
    task_mode: str, optional
        Mode of operation, either 'symreg' or 'jepa'.
          - `jepa`: The model is in JEPA pretraining mode.
          - `symreg`: The model is in symbolic regression mode.

    .. References::
        Hai Huang, Yann LeCun, and Randall Balestriero.
        [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252).
        *arXiv preprint arXiv:2509.14252*, 2025.

        Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ã…Âukasz Kaiser, and Illia Polosukhin.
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
    ):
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
            self.vocab_size = vocab_size if vocab_size is not None else 161
            self.pad_token_id = pad_token_id if pad_token_id is not None else 0
            self.pred_token_id = pred_token_id if pred_token_id is not None else None
            self.max_seq_len = max_seq_len if max_seq_len is not None else 2000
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

    def _encode(
        self,
        input_ids: Tensor,
        attn_mask: Optional[Tensor] = None,
        additive_attn_mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        key_padding_mask, combined_attn_mask = prepare_attn_masks(
            input_ids=input_ids,
            pad_token_id=self.pad_token_id,
            additive_attn_mask=additive_attn_mask,
            attn_mask=attn_mask,
            num_heads=self.num_heads,
            dtype=torch.float32
        )

        hidden_states = self.embedding(input_ids)
        hidden_states = self.encoding(hidden_states)
        hidden_states = self.backbone(
            x=hidden_states,
            key_padding_mask=key_padding_mask,
            attn_mask=combined_attn_mask
        )
        return hidden_states, key_padding_mask

    def _extract_jepa_embeddings(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        key_padding_mask: Tensor
    ) -> Tuple[Tensor, Tensor]:
        if self.pred_token_id is None:
            raise ValueError("pred_token_id must be configured for JEPA mode.")

        batch_size = input_ids.size(0)
        valid_mask = ~key_padding_mask
        pred_mask = (input_ids == self.pred_token_id) & valid_mask
        pred_counts = pred_mask.sum(dim=1)
        if not torch.all(pred_counts == 1):
            raise ValueError("Each JEPA input must contain exactly one [PRED] token.")

        batch_indices = torch.arange(batch_size, device=input_ids.device)
        predictor_positions = pred_mask.float().argmax(dim=1)
        predictor_embedding = hidden_states[batch_indices, predictor_positions]

        token_positions = torch.arange(
            input_ids.size(1),
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, -1)
        last_valid_positions = token_positions.masked_fill(~valid_mask, -1).max(dim=1).values

        formula_token_mask = valid_mask & (token_positions > predictor_positions.unsqueeze(1))

        # The shared vocab currently places <EOS> at id 2. Exclude it only when it
        # appears as the terminal valid token so the target embedding stays on the
        # final formula token instead of the packed-sequence terminator.
        eos_token_id = 2
        trailing_eos_mask = input_ids[batch_indices, last_valid_positions].eq(eos_token_id)
        if torch.any(trailing_eos_mask):
            formula_token_mask[batch_indices[trailing_eos_mask], last_valid_positions[trailing_eos_mask]] = False

        formula_positions = token_positions.masked_fill(~formula_token_mask, -1)
        target_positions = formula_positions.max(dim=1).values
        if torch.any(target_positions < 0):
            raise ValueError("JEPA packed inputs must contain at least one valid formula token after [PRED] once padding and an optional trailing <EOS> are excluded.")

        target_embedding = hidden_states[batch_indices, target_positions]
        return predictor_embedding, target_embedding

    def forward(
        self,
        input_ids: Tensor,
        attn_mask: Optional[Tensor] = None,
        additive_attn_mask: Optional[Tensor] = None
    ) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
        if self.task_mode == 'jepa' and additive_attn_mask is None:
            raise ValueError("additive_attn_mask must be provided in JEPA mode.")

        if self.task_mode == 'jepa':
            lm_hidden_states, _ = self._encode(
                input_ids=input_ids,
                attn_mask=attn_mask,
                additive_attn_mask=None
            )
            logits = self.fc(lm_hidden_states)

            jepa_hidden_states, jepa_key_padding_mask = self._encode(
                input_ids=input_ids,
                attn_mask=attn_mask,
                additive_attn_mask=additive_attn_mask
            )
            predictor_embedding, target_embedding = self._extract_jepa_embeddings(
                hidden_states=jepa_hidden_states,
                input_ids=input_ids,
                key_padding_mask=jepa_key_padding_mask
            )
            return logits, predictor_embedding, target_embedding

        hidden_states, _ = self._encode(
            input_ids=input_ids,
            attn_mask=attn_mask,
            additive_attn_mask=additive_attn_mask
        )
        logits = self.fc(hidden_states)
        return logits
