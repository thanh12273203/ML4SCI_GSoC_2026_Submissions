import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ...configs import TokenizerConfig


@dataclass
class EquationRecord:
    equation_id: str
    formula_str: str
    num_variables: int
    variable_names: List[str]
    variable_domains: List[Optional[Tuple[float, float]]]
    data_path: Optional[str] = None
    data_file_id: Optional[str] = None
    row_index: int = -1


def _pick_first_key(row: Dict[str, str], candidates: Sequence[str]) -> Optional[str]:
    for key in candidates:
        if key in row and str(row[key]).strip() != '':
            return row[key]
        
    return None


def _parse_optional_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    
    text = str(value).strip()
    if text == '':
        return None
    
    return float(text)


def load_equation_records(csv_path: str, max_variables: int = 10) -> List[EquationRecord]:
    records = []
    csv_file = Path(csv_path)

    with csv_file.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            equation_id = _pick_first_key(
                row,
                candidates=('equation_id', 'EquationID', 'ID', 'id', 'Filename', 'Number'),
            )
            if equation_id is None:
                equation_id = str(idx)
            else:
                equation_id = str(equation_id).strip()

            formula_str = _pick_first_key(row, candidates=('Formula', 'formula'))
            if formula_str is None:
                row_has_content = any(str(value).strip() for value in row.values() if value is not None)
                if row_has_content:
                    continue

                continue

            inferred_k = 0
            for i in range(1, max_variables + 1):
                if str(row.get(f'v{i}_name', '')).strip():
                    inferred_k = i

            num_var_text = _pick_first_key(row, candidates=('# variables', 'num_variables', 'K'))
            if num_var_text is None:
                declared_k = 0
            else:
                declared_k = int(float(str(num_var_text).strip()))

            num_variables = max(declared_k, inferred_k)

            variable_names = []
            variable_domains = []
            for i in range(1, num_variables + 1):
                name_value = str(row.get(f'v{i}_name', '')).strip()
                var_name = name_value if name_value else f'x{i}'
                variable_names.append(var_name)

                low = _parse_optional_float(row.get(f'v{i}_low'))
                high = _parse_optional_float(row.get(f'v{i}_high'))
                if low is None or high is None:
                    variable_domains.append(None)
                else:
                    variable_domains.append((low, high))

            data_path = _pick_first_key(
                row,
                candidates=('data_path', 'DataPath', 'path', 'file_path'),
            )
            data_file_id = _pick_first_key(
                row,
                candidates=('data_file_id', 'data_file', 'Filename', 'file_id'),
            )

            records.append(
                EquationRecord(
                    equation_id=equation_id,
                    formula_str=str(formula_str).strip(),
                    num_variables=num_variables,
                    variable_names=variable_names,
                    variable_domains=variable_domains,
                    data_path=str(data_path).strip() if data_path else None,
                    data_file_id=str(data_file_id).strip() if data_file_id else None,
                    row_index=idx,
                )
            )

    return records


class Vocab:
    def __init__(self, tokens: Sequence[str]) -> None:
        deduped = list(dict.fromkeys(tokens))
        self._tokens = deduped
        self._token_to_id = {token: idx for idx, token in enumerate(self._tokens)}
        self._id_to_token = {idx: token for token, idx in self._token_to_id.items()}

    @property
    def tokens(self) -> List[str]:
        return list(self._tokens)

    @property
    def size(self) -> int:
        return len(self._tokens)

    def token_to_id(self, token: str) -> int:
        if token not in self._token_to_id:
            raise KeyError(f"Unknown token: {token}")
        
        return self._token_to_id[token]

    def id_to_token(self, idx: int) -> str:
        if idx not in self._id_to_token:
            raise KeyError(f"Unknown token id: {idx}")
        
        return self._id_to_token[idx]

    def encode_tokens(self, tokens: Sequence[str]) -> List[int]:
        return [self.token_to_id(token) for token in tokens]

    def decode_ids(self, ids: Sequence[int]) -> List[str]:
        return [self.id_to_token(idx) for idx in ids]

    def contains(self, token: str) -> bool:
        return token in self._token_to_id

    def unknown_tokens(self, tokens: Iterable[str]) -> List[str]:
        missing = sorted(set(token for token in tokens if token not in self._token_to_id))

        return missing

    def token_counts(self, tokens: Iterable[str]) -> Dict[str, int]:
        counts = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1

        return counts

    def save(self, path: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        vocab_path = Path(path)
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'size': self.size,
            'tokens': self._tokens,
            'token_to_id': self._token_to_id,
            'metadata': metadata or {},
        }
        with vocab_path.open('w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> 'Vocab':
        vocab_path = Path(path)
        with vocab_path.open('r', encoding='utf-8') as handle:
            payload = json.load(handle)

        return cls(tokens=payload['tokens'])

    @classmethod
    def from_config(cls, config: TokenizerConfig, int_range: Optional[int] = None) -> 'Vocab':
        effective_int_range = config.int_range if int_range is None else int_range
        tokens = []

        tokens.extend(['<PAD>', '<BOS>', '<EOS>', '<SEP>', '<MASK>'])
        tokens.extend(['<SAMPLE>', '<SAMPLE_END>', '<Y>'])
        tokens.extend([f'<X{i}>' for i in range(1, config.max_variables + 1)])
        tokens.extend([f'<META_K_{i}>' for i in range(1, config.max_variables + 1)])

        tokens.extend(['ADD', 'MUL', 'POW', 'NEG'])
        tokens.extend(['SQRT', 'EXP', 'LOG', 'SIN', 'COS', 'TAN', 'ASIN', 'ACOS', 'ATAN', 'TANH', 'ABS'])
        tokens.extend(['PI', 'E'])
        tokens.extend([f'X{i}' for i in range(1, config.max_variables + 1)])
        tokens.extend([f'INT_{i}' for i in range(-effective_int_range, effective_int_range + 1)])

        tokens.extend(['ZERO', 'SIGN_POS', 'SIGN_NEG'])

        mantissa_max = 10 ** config.mantissa_digits
        tokens.extend([f'MANT_{i:0{config.mantissa_digits}d}' for i in range(mantissa_max)])
        tokens.extend([f'EXP_{e}' for e in range(-config.max_exponent, config.max_exponent + 1)])

        return cls(tokens)


def compute_int_range_from_report(report: Dict[str, Any], default_range: int) -> int:
    ints = report.get('integers', {})
    min_int = ints.get('min')
    max_int = ints.get('max')
    if min_int is None and max_int is None:
        return default_range

    candidates = [default_range]
    if min_int is not None:
        candidates.append(abs(int(min_int)))
    if max_int is not None:
        candidates.append(abs(int(max_int)))
        
    return max(candidates)
