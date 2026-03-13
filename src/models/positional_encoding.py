import math

import torch
from torch import Tensor, nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_len: int, dropout: float) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim)
        )
        positional_encoding = torch.zeros(max_len, embed_dim, dtype=torch.float32)
        positional_encoding[:, 0::2] = torch.sin(position * div_term)
        positional_encoding[:, 1::2] = torch.cos(position * div_term)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'positional_encoding',
            positional_encoding.unsqueeze(0),
            persistent=False
        )

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.size(1)
        if seq_len > self.positional_encoding.size(1):
            raise ValueError("Sequence length exceeds configured positional encoding length.")

        x += self.positional_encoding[:, :seq_len]
        x = self.dropout(x)
        return x