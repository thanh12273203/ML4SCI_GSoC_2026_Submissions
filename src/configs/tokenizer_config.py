import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict


@dataclass
class TokenizerConfig:
    max_variables: int = 10
    num_samples_per_equation: int = 64
    random_seed: int = 0
    num_bins: int = 64
    binning_strategy: str = 'quantile'
    use_shared_bins: bool = True
    keep_zero_token: bool = False
    int_range: int = 20
    flatten_associative_ops: bool = False
    use_div_as_pow_neg1: bool = True
    output_format: str = 'jsonl_gz'
    artifacts_dir: str = 'artifacts'
    shard_size: int = 10_000
    eps: float = 1e-12
    include_attention_mask: bool = True

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> 'TokenizerConfig':
        valid_keys = {item.name for item in fields(cls)}
        filtered_payload = {
            key: value
            for key, value in payload.items()
            if key in valid_keys
        }
        return cls(**filtered_payload)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def load_json(cls, path: str) -> 'TokenizerConfig':
        config_path = Path(path)
        with config_path.open('r', encoding='utf-8') as handle:
            payload = json.load(handle)
            
        return cls.from_dict(payload)

    def save_json(self, path: str) -> None:
        config_path = Path(path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open('w', encoding='utf-8') as handle:
            json.dump(self.to_dict(), handle, indent=4, sort_keys=True)
