import gzip
import json
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sympy as sp

from .tokenizer import ExpressionTokenizer, FloatTokenizer
from .vocab import EquationRecord, Vocab, _iter_metadata_rows, load_equation_records
from ...configs import TokenizerConfig


@dataclass(frozen=True)
class _DelimitedFileIndex:
    path: Path
    offsets: np.ndarray
    expected_cols: int


def summarize_metadata_schema(metadata_path: str, max_variables: int = 10) -> Dict[str, Any]:
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    rows = _iter_metadata_rows(str(path))
    columns = list(rows[0].keys()) if rows else []
    records = load_equation_records(metadata_path, max_variables=max_variables)
    summary = {
        'metadata_path': str(path),
        'num_rows': len(rows),
        'num_records': len(records),
        'columns': columns,
        'max_variables_observed': max((record.num_variables for record in records), default=0),
        'has_data_path_column': any(col in columns for col in ('data_path', 'DataPath', 'path')),
        'has_data_file_id_column': any(col in columns for col in ('data_file_id', 'Filename', 'file_id')),
    }
    return summary


def audit_formulas(
    records: Sequence[EquationRecord],
    tokenizer: ExpressionTokenizer,
    fail_on_error: bool = True,
) -> Dict[str, Any]:
    node_types = set()
    functions = set()
    symbols = set()
    integers = []
    has_rational = False
    errors = []

    for record in records:
        try:
            expr = tokenizer.parse_to_sympy(record)
            for node in sp.preorder_traversal(expr):
                node_types.add(type(node).__name__)
                if node.is_Function:
                    functions.add(node.func.__name__)
                if hasattr(node, 'is_Symbol') and node.is_Symbol:
                    symbols.add(str(node))
                if hasattr(node, 'is_Integer') and node.is_Integer:
                    integers.append(int(node))
                if hasattr(node, 'is_Rational') and node.is_Rational and not node.is_Integer:
                    has_rational = True
                    integers.append(int(node.p))
                    integers.append(int(node.q))

            tokenizer.canonicalize(record)
        except Exception as exc:
            errors.append({'equation_id': record.equation_id, 'error': str(exc)})

    int_min = min(integers) if integers else None
    int_max = max(integers) if integers else None
    report = {
        'num_records': len(records),
        'node_types': sorted(node_types),
        'functions': sorted(functions),
        'symbols': sorted(symbols),
        'integers': {'min': int_min, 'max': int_max},
        'has_rational': has_rational,
        'num_errors': len(errors),
        'errors': errors,
    }

    if fail_on_error and errors:
        formatted = ', '.join(
            f"{entry['equation_id']}: {entry['error']}" for entry in errors[:5]
        )
        raise ValueError(f"Formula audit failed with {len(errors)} errors. Sample: {formatted}")
    
    return report


class SampleTableReader:
    def __init__(self, data_root: Optional[str] = None) -> None:
        self.data_root = Path(data_root) if data_root is not None else None
        self._delimited_index_cache = {}

    def resolve_data_file(self, record: EquationRecord) -> Path:
        candidates = []
        if record.data_path:
            raw_path = Path(record.data_path)
            candidates.append(raw_path)
            if self.data_root is not None and not raw_path.is_absolute():
                candidates.append(self.data_root / raw_path)
        if record.data_file_id and self.data_root is not None:
            candidates.append(self.data_root / record.data_file_id)
        if self.data_root is not None:
            candidates.append(self.data_root / record.equation_id)

        expanded = []
        for candidate in candidates:
            expanded.append(candidate)
            if candidate.suffix == '':
                expanded.append(candidate.with_suffix('.csv'))
                expanded.append(candidate.with_suffix('.parquet'))
                expanded.append(candidate.with_suffix('.txt'))

        for candidate in expanded:
            if candidate.exists():
                return candidate
            
        raise FileNotFoundError(
            f"Could not resolve data file for equation {record.equation_id}. "
            f"Tried: {[str(path) for path in expanded]}"
        )

    def get_samples(
        self,
        record: EquationRecord,
        num_samples: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        table_path = self.resolve_data_file(record)
        if table_path.suffix.lower() == '.parquet':
            return self._read_parquet(table_path, record.num_variables, num_samples)
        
        return self._read_delimited(table_path, record.num_variables, num_samples)

    def get_valid_row_references(self, record: EquationRecord) -> np.ndarray:
        table_path = self.resolve_data_file(record)
        if table_path.suffix.lower() == '.parquet':
            frame = pd.read_parquet(table_path)
            return np.arange(len(frame), dtype=np.int64)

        expected_cols = record.num_variables + 1
        file_index = self._get_delimited_index(path=table_path, expected_cols=expected_cols)
        return np.asarray(file_index.offsets, dtype=np.int64)

    def read_rows_by_reference(
        self,
        record: EquationRecord,
        row_references: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        table_path = self.resolve_data_file(record)
        if table_path.suffix.lower() == '.parquet':
            return self._read_parquet_rows(
                path=table_path,
                num_variables=record.num_variables,
                row_indices=row_references,
            )

        return self._read_delimited_offsets(
            path=table_path,
            num_variables=record.num_variables,
            row_offsets=row_references,
        )

    def _read_delimited(
        self,
        path: Path,
        num_variables: int,
        num_samples: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        expected_cols = num_variables + 1
        # Build a one-time line-offset index per file so repeated dataset items
        # can sample rows by seek instead of rescanning the whole table.
        file_index = self._get_delimited_index(path=path, expected_cols=expected_cols)
        if file_index.offsets.size == 0:
            raise ValueError(f"No valid numeric rows found in sample table: {path}")
        
        rows_requested = min(num_samples, int(file_index.offsets.size))
        if rows_requested == int(file_index.offsets.size):
            selected_offsets = [int(offset) for offset in file_index.offsets]
        else:
            selected_indices = random.sample(range(int(file_index.offsets.size)), rows_requested)
            selected_offsets = sorted(int(file_index.offsets[index]) for index in selected_indices)

        return self._read_delimited_offsets(
            path=path,
            num_variables=num_variables,
            row_offsets=selected_offsets,
        )

    def _read_delimited_offsets(
        self,
        path: Path,
        num_variables: int,
        row_offsets: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        expected_cols = num_variables + 1
        if len(row_offsets) == 0:
            raise ValueError(f"No row offsets were provided for sample table: {path}")

        rows = []
        with path.open('r', encoding='utf-8') as handle:
            for row_offset in row_offsets:
                handle.seek(int(row_offset))
                line = handle.readline()
                values = self._parse_delimited_line(line=line, expected_cols=expected_cols)
                if values is None:
                    raise ValueError(
                        f"Indexed row could not be parsed when sampling {path} at offset {row_offset}."
                    )
                rows.append(values)

        table = np.vstack(rows)
        x = table[:, :num_variables].astype(np.float64, copy=False)
        y = table[:, num_variables].astype(np.float64, copy=False)
        return x, y

    def _get_delimited_index(self, path: Path, expected_cols: int) -> _DelimitedFileIndex:
        cache_key = (str(path.resolve()), expected_cols)
        cached_index = self._delimited_index_cache.get(cache_key)
        if cached_index is not None:
            return cached_index

        indexed_file = self._index_delimited_file(path=path, expected_cols=expected_cols)
        self._delimited_index_cache[cache_key] = indexed_file
        return indexed_file

    def _index_delimited_file(self, path: Path, expected_cols: int) -> _DelimitedFileIndex:
        offsets = []
        with path.open('r', encoding='utf-8') as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if line == '':
                    break

                values = self._parse_delimited_line(line=line, expected_cols=expected_cols)
                if values is not None:
                    offsets.append(offset)

        return _DelimitedFileIndex(
            path=path,
            offsets=np.asarray(offsets, dtype=np.int64),
            expected_cols=expected_cols,
        )

    def _parse_delimited_line(self, line: str, expected_cols: int) -> Optional[np.ndarray]:
        stripped_line = line.strip()
        if stripped_line == '':
            return None

        values = np.fromstring(stripped_line, sep=' ', dtype=np.float64)
        if values.size == 0:
            values = np.fromstring(stripped_line, sep=',', dtype=np.float64)
        if values.size < expected_cols:
            return None
        if values.size > expected_cols:
            values = values[:expected_cols]

        return values

    def _read_parquet(
        self,
        path: Path,
        num_variables: int,
        num_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required for parquet loading") from exc

        frame = pd.read_parquet(path)
        if frame.shape[1] < num_variables + 1:
            raise ValueError(
                f"Parquet table has {frame.shape[1]} columns, expected at least {num_variables + 1}: {path}"
            )

        if len(frame) > num_samples:
            sampled_indices = np.random.choice(len(frame), size=num_samples, replace=False)
            frame = frame.iloc[np.sort(sampled_indices)]

        values = frame.iloc[:, : num_variables + 1].to_numpy(dtype=np.float64)
        x = values[:, :num_variables]
        y = values[:, num_variables]
        return x, y

    def _read_parquet_rows(
        self,
        path: Path,
        num_variables: int,
        row_indices: Sequence[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        frame = pd.read_parquet(path)
        if frame.shape[1] < num_variables + 1:
            raise ValueError(
                f"Parquet table has {frame.shape[1]} columns, expected at least {num_variables + 1}: {path}"
            )
        if len(row_indices) == 0:
            raise ValueError(f"No row indices were provided for parquet table: {path}")

        values = frame.iloc[list(row_indices), : num_variables + 1].to_numpy(dtype=np.float64)
        x = values[:, :num_variables]
        y = values[:, num_variables]
        return x, y


class DatasetPacker:
    def __init__(
        self,
        config: TokenizerConfig,
        vocab: Vocab,
        expression_tokenizer: ExpressionTokenizer,
        float_tokenizer: FloatTokenizer,
        sample_reader: SampleTableReader
    ) -> None:
        self.config = config
        self.vocab = vocab
        self.expression_tokenizer = expression_tokenizer
        self.float_tokenizer = float_tokenizer
        self.sample_reader = sample_reader
        self.bos_token = '<BOS>'
        self.eos_token = '<EOS>'
        self.sep_token = '<SEP>'
        self.pred_token = '[PRED]'
        self.bos_token_id = self.vocab.token_to_id(self.bos_token)
        self.eos_token_id = self.vocab.token_to_id(self.eos_token)
        self.sep_token_id = self.vocab.token_to_id(self.sep_token)
        self.pred_token_id = self.vocab.token_to_id(self.pred_token)

    def build_sample_view_tokens(
        self,
        record: EquationRecord,
        x_scaled: np.ndarray,
        y_scaled: np.ndarray,
        numeric_token_histogram: Optional[Dict[str, int]] = None
    ) -> List[str]:
        tokens = ['<BOS>', f'<META_K_{record.num_variables}>']

        for row_idx in range(x_scaled.shape[0]):
            tokens.append('<SAMPLE>')
            for var_idx in range(record.num_variables):
                tokens.append(f'<X{var_idx + 1}>')
                float_tokens = self.float_tokenizer.encode_float(
                    value=float(x_scaled[row_idx, var_idx]),
                    field_name=f'X{var_idx + 1}',
                )
                tokens.extend(float_tokens)
                if numeric_token_histogram is not None:
                    for token in float_tokens:
                        numeric_token_histogram[token] = numeric_token_histogram.get(token, 0) + 1

            tokens.append('<Y>')
            y_tokens = self.float_tokenizer.encode_float(
                value=float(y_scaled[row_idx]),
                field_name='Y',
            )
            tokens.extend(y_tokens)
            if numeric_token_histogram is not None:
                for token in y_tokens:
                    numeric_token_histogram[token] = numeric_token_histogram.get(token, 0) + 1

            tokens.append('<SAMPLE_END>')

        tokens.append('<EOS>')
        return tokens

    def build_sample_tokens(self, sample_view_tokens: Sequence[str]) -> List[str]:
        if (
            len(sample_view_tokens) < 2
            or sample_view_tokens[0] != self.bos_token
            or sample_view_tokens[-1] != self.eos_token
        ):
            raise ValueError("sample_view_tokens must start with <BOS> and end with <EOS>.")

        return list(sample_view_tokens[1:-1])

    def build_jepa_tokens(
        self,
        sample_tokens: Sequence[str],
        formula_tokens: Sequence[str]
    ) -> List[str]:
        if len(formula_tokens) < 2 or formula_tokens[0] != '<BOS>' or formula_tokens[-1] != '<EOS>':
            raise ValueError("formula_tokens must start with <BOS> and end with <EOS>.")

        serialized_formula_tokens = list(formula_tokens[1:])
        return [self.bos_token, *sample_tokens, self.pred_token, *serialized_formula_tokens]

    def build_symreg_tokens(
        self,
        sample_tokens: Sequence[str],
        formula_tokens: Sequence[str]
    ) -> List[str]:
        if len(formula_tokens) < 2 or formula_tokens[0] != '<BOS>' or formula_tokens[-1] != '<EOS>':
            raise ValueError("formula_tokens must start with <BOS> and end with <EOS>.")

        serialized_formula_tokens = list(formula_tokens[1:])
        return [self.bos_token, *sample_tokens, self.sep_token, *serialized_formula_tokens]

    def _validate_packed_tokens(
        self,
        packed_tokens: Sequence[str],
        boundary_token: str,
        task_mode: str
    ) -> int:
        if len(packed_tokens) < 4:
            raise ValueError(f"{task_mode} packed sequence is unexpectedly short.")
        if packed_tokens[0] != self.bos_token:
            raise ValueError(f"{task_mode} packed sequence must start with {self.bos_token}.")
        if packed_tokens[-1] != self.eos_token:
            raise ValueError(f"{task_mode} packed sequence must end with {self.eos_token}.")

        boundary_count = packed_tokens.count(boundary_token)
        if boundary_count != 1:
            raise ValueError(f"{task_mode} packed sequence must contain exactly one {boundary_token} token.")

        boundary_position = packed_tokens.index(boundary_token)
        if boundary_position <= 0:
            raise ValueError(f"{task_mode} packed sequence must place sample tokens before {boundary_token}.")
        if boundary_position >= len(packed_tokens) - 2:
            raise ValueError(f"{task_mode} packed sequence must place formula tokens after {boundary_token}.")

        return boundary_position

    def _build_causal_contract(
        self,
        packed_tokens: Sequence[str],
        boundary_token: str,
        task_mode: str
    ) -> Dict[str, Any]:
        boundary_position = self._validate_packed_tokens(
            packed_tokens=packed_tokens,
            boundary_token=boundary_token,
            task_mode=task_mode,
        )
        input_ids = self.vocab.encode_tokens(packed_tokens)
        attention_mask = [1] * len(input_ids)

        labels = [-100] * len(input_ids)
        formula_loss_mask = [0] * len(input_ids)
        formula_token_mask = [0] * len(input_ids)

        formula_start_position = boundary_position + 1
        formula_end_position = len(input_ids) - 1
        if input_ids[-1] == self.eos_token_id:
            formula_end_position -= 1

        if formula_end_position < formula_start_position:
            raise ValueError(
                f"{task_mode} packed sequence must contain at least one formula token after {boundary_token} once a trailing <EOS> is excluded."
            )

        for position in range(formula_start_position, formula_end_position + 1):
            formula_token_mask[position] = 1

        for position in range(len(input_ids) - 1):
            next_position = position + 1
            next_token_is_formula = formula_start_position <= next_position <= len(input_ids) - 1
            if next_token_is_formula:
                labels[position] = input_ids[next_position]
                formula_loss_mask[position] = 1

        contract = {
            'task_mode': task_mode,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'formula_loss_mask': formula_loss_mask,
            'formula_token_mask': formula_token_mask,
            'formula_start_position': formula_start_position,
            'formula_end_position': formula_end_position,
        }

        if task_mode == 'jepa':
            contract['pred_position'] = boundary_position
        else:
            contract['separator_position'] = boundary_position

        return contract

    def build_example(
        self,
        record: EquationRecord,
        num_samples: int,
        numeric_token_histogram: Optional[Dict[str, int]] = None
    ) -> Dict[str, Any]:
        x_raw, y_raw = self.sample_reader.get_samples(record, num_samples=num_samples)
        return self.build_example_from_arrays(
            record=record,
            x_raw=x_raw,
            y_raw=y_raw,
            numeric_token_histogram=numeric_token_histogram,
        )

    def build_example_from_arrays(
        self,
        record: EquationRecord,
        x_raw: np.ndarray,
        y_raw: np.ndarray,
        numeric_token_histogram: Optional[Dict[str, int]] = None
    ) -> Dict[str, Any]:
        scaling = self.float_tokenizer.build_scaling(record, x=x_raw, y=y_raw)
        x_scaled = self.float_tokenizer.scale_x(x_raw, scaling)
        y_scaled = self.float_tokenizer.scale_y(y_raw, scaling)

        sample_view_tokens = self.build_sample_view_tokens(
            record=record,
            x_scaled=x_scaled,
            y_scaled=y_scaled,
            numeric_token_histogram=numeric_token_histogram,
        )
        sample_tokens = self.build_sample_tokens(sample_view_tokens=sample_view_tokens)
        formula_tokens = self.expression_tokenizer.tokenize(record)
        jepa_tokens = self.build_jepa_tokens(
            sample_tokens=sample_tokens,
            formula_tokens=formula_tokens,
        )
        symreg_tokens = self.build_symreg_tokens(
            sample_tokens=sample_tokens,
            formula_tokens=formula_tokens,
        )
        missing_sample = self.vocab.unknown_tokens(sample_view_tokens)
        missing_formula = self.vocab.unknown_tokens(formula_tokens)
        missing_jepa = self.vocab.unknown_tokens(jepa_tokens)
        missing_symreg = self.vocab.unknown_tokens(symreg_tokens)
        if missing_sample or missing_formula or missing_jepa or missing_symreg:
            raise ValueError(
                f"Unknown tokens for equation {record.equation_id}. "
                f"Sample: {missing_sample[:5]}, Formula: {missing_formula[:5]}, JEPA: {missing_jepa[:5]}, SYMREG: {missing_symreg[:5]}"
            )

        jepa_contract = self._build_causal_contract(
            packed_tokens=jepa_tokens,
            boundary_token=self.pred_token,
            task_mode='jepa',
        )
        symreg_contract = self._build_causal_contract(
            packed_tokens=symreg_tokens,
            boundary_token=self.sep_token,
            task_mode='symreg',
        )

        variable_map = {name: f"X{i}" for i, name in enumerate(record.variable_names, start=1)}
        example = {
            'equation_id': record.equation_id,
            'num_variables': record.num_variables,
            'variable_name_map': variable_map,
            'scaling': scaling,
            'jepa': jepa_contract,
            'symreg': symreg_contract,
        }

        return example

    def pack_records(
        self,
        records: Sequence[EquationRecord],
        output_dir: str,
        num_samples: Optional[int] = None,
        shard_size: Optional[int] = None,
        max_equations: Optional[int] = None
    ) -> Dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        num_samples = num_samples if num_samples is not None else self.config.num_samples_per_equation
        shard_size = shard_size if shard_size is not None else self.config.shard_size

        selected_records = list(records)
        if max_equations is not None:
            selected_records = selected_records[:max_equations]

        shard = []
        shard_index = 0

        jepa_lengths = []
        symreg_lengths = []
        numeric_token_histogram = {}
        scaling_summary = {}

        for record in selected_records:
            example = self.build_example(
                record=record,
                num_samples=num_samples,
                numeric_token_histogram=numeric_token_histogram,
            )
            shard.append(example)
            jepa_lengths.append(len(example['jepa']['input_ids']))
            symreg_lengths.append(len(example['symreg']['input_ids']))
            scaling_summary[record.equation_id] = example['scaling']

            if len(shard) >= shard_size:
                self._write_shard(shard, output_path, shard_index)
                shard_index += 1
                shard = []

        if shard:
            self._write_shard(shard, output_path, shard_index)
            shard_index += 1

        stats = {
            'num_examples': len(selected_records),
            'num_shards': shard_index,
            'jepa_input_length': _distribution_stats(jepa_lengths),
            'symreg_input_length': _distribution_stats(symreg_lengths),
            'numeric_token_histogram': dict(sorted(numeric_token_histogram.items())),
            'scaling_summary': scaling_summary,
        }
        return stats

    def _write_shard(self, shard: Sequence[Dict[str, Any]], output_dir: Path, shard_index: int) -> None:
        if self.config.output_format == 'jsonl_gz':
            shard_path = output_dir / f'shard_{shard_index:04d}.jsonl.gz'
            with gzip.open(shard_path, 'wt', encoding='utf-8') as handle:
                for example in shard:
                    handle.write(json.dumps(example) + '\n')

            return

        if self.config.output_format == 'pt':
            try:
                import torch
            except ImportError as exc:
                raise ImportError("torch is required for pt output format") from exc
            
            shard_path = output_dir / f'shard_{shard_index:04d}.pt'
            torch.save(list(shard), shard_path)
            return

        raise ValueError(f"Unsupported output format: {self.config.output_format}")


def get_git_commit_hash() -> Optional[str]:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    
    commit = result.stdout.strip()
    return commit or None


def save_reproducibility_artifacts(
    config: TokenizerConfig,
    logs_dir: str,
    formula_audit_report: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)

    config.save_json(str(logs_path / 'tokenizer_config.json'))
    with (logs_path / 'formula_audit_report.json').open('w', encoding='utf-8') as handle:
        json.dump(formula_audit_report, handle, indent=4, sort_keys=True)

    payload = {
        'git_commit_hash': get_git_commit_hash(),
        'config': asdict(config),
        'extra': extra or {},
    }
    with (logs_path / 'run_metadata.json').open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=4, sort_keys=True)


def _distribution_stats(values: Sequence[int]) -> Dict[str, float]:
    if not values:
        return {'count': 0, 'min': 0, 'max': 0, 'mean': 0.0}
    
    arr = np.asarray(values, dtype=np.float64)
    return {
        'count': int(arr.size),
        'min': int(np.min(arr)),
        'max': int(np.max(arr)),
        'mean': float(np.mean(arr)),
    }
