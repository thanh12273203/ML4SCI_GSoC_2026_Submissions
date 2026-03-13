from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class TransformerConfig:
    vocab_size: int = 160
    pad_token_id: int = 0
    pred_token_id: Optional[int] = None
    max_seq_len: int = 512
    num_layers: int = 6
    num_heads: int = 8
    embed_dim: int = 256
    feedforward_dim: int = 1024
    dropout: float = 0.1
    task_mode: str = 'symreg'

    @classmethod
    def from_dict(cls, d: Dict):
        return cls(**d)
