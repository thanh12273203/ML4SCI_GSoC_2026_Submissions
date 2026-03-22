import json
import random
import shutil
import subprocess
from dataclasses import asdict, dataclass
from hashlib import sha256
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


def materialize_row_splits(
    metadata_path: str,
    source_data_dir: str,
    output_root_dir: str,
    split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
    max_variables: int = 10,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Materialize row-level train/val/test splits on disk.

    Parameters
    ----------
    metadata_path: str
        Path to the metadata workbook or CSV.
    source_data_dir: str
        Directory containing the original equation files.
    output_root_dir: str
        Directory under which `train/`, `val/`, and `test/` will be written.
    split_ratio: Tuple[float, float, float]
        Train, validation, and test ratios.
    seed: int
        Base random seed used for deterministic row splitting.
    max_variables: int
        Maximum number of variables allowed when loading metadata records.
    overwrite: bool
        Whether to delete and recreate an existing split directory.

    Returns
    -------
    Dict[str, Any]
        Manifest describing the materialized split directories and per-file row
        counts.
    """
    _validate_split_ratio(split_ratio)

    source_root = Path(source_data_dir)
    if not source_root.exists():
        raise FileNotFoundError(f"source_data_dir does not exist: {source_root}")
    if not source_root.is_dir():
        raise NotADirectoryError(f"source_data_dir is not a directory: {source_root}")

    output_root = Path(output_root_dir)
    split_dirs = {
        'train': output_root / 'train',
        'val': output_root / 'val',
        'test': output_root / 'test',
    }
    manifest_path = output_root / 'split_manifest.json'

    if output_root.exists():
        if overwrite:
            shutil.rmtree(output_root)
        elif all(path.is_dir() for path in split_dirs.values()):
            if manifest_path.exists():
                with manifest_path.open('r', encoding='utf-8') as handle:
                    return json.load(handle)

            for split_dir in split_dirs.values():
                for child_path in split_dir.iterdir():
                    if child_path.is_file():
                        child_path.unlink()
                    elif child_path.is_dir():
                        shutil.rmtree(child_path)
        else:
            raise ValueError(
                f"output_root_dir already exists but does not contain a complete split layout: {output_root}"
            )

    output_root.mkdir(parents=True, exist_ok=True)
    for split_dir in split_dirs.values():
        split_dir.mkdir(parents=True, exist_ok=True)

    sample_reader = SampleTableReader(data_root=str(source_root))
    all_records = load_equation_records(metadata_path, max_variables=max_variables)
    split_file_counts = []
    seen_output_names = set()

    for record in all_records:
        try:
            source_path = sample_reader.resolve_data_file(record)
        except FileNotFoundError:
            continue

        output_name = source_path.name
        if output_name in seen_output_names:
            raise ValueError(
                f"Duplicate resolved filename detected while materializing splits: {output_name}"
            )
        seen_output_names.add(output_name)

        row_references = np.asarray(
            sample_reader.get_valid_row_references(record),
            dtype=np.int64,
        )
        split_indices = _split_row_references(
            row_references=row_references,
            split_ratio=split_ratio,
            seed=_stable_split_seed(seed=seed, identifier=record.equation_id),
        )

        output_paths = {
            split_name: split_dir / output_name
            for split_name, split_dir in split_dirs.items()
        }
        if source_path.suffix.lower() == '.parquet':
            _write_split_parquet_files(
                source_path=source_path,
                output_paths=output_paths,
                split_indices=split_indices,
            )
        else:
            _write_split_delimited_files(
                source_path=source_path,
                output_paths=output_paths,
                split_row_offsets=split_indices,
            )

        split_file_counts.append(
            {
                'equation_id': record.equation_id,
                'source_file': str(source_path),
                'output_name': output_name,
                'original_row_count': int(row_references.size),
                'train_row_count': int(split_indices['train'].size),
                'val_row_count': int(split_indices['val'].size),
                'test_row_count': int(split_indices['test'].size),
            }
        )

    data_files = {
        path.resolve()
        for path in source_root.iterdir()
        if path.is_file()
    }
    matched_source_files = {Path(entry['source_file']).resolve() for entry in split_file_counts}
    unknown_files = sorted(str(path) for path in data_files - matched_source_files)
    if unknown_files:
        raise ValueError(
            f"source_data_dir contains files that do not map to metadata records: {unknown_files}"
        )

    manifest = {
        'metadata_path': str(Path(metadata_path)),
        'source_data_dir': str(source_root),
        'output_root_dir': str(output_root),
        'split_ratio': list(split_ratio),
        'seed': int(seed),
        'splits': {name: str(path) for name, path in split_dirs.items()},
        'files': split_file_counts,
    }
    with manifest_path.open('w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=4, sort_keys=True)

    return manifest


def _validate_split_ratio(split_ratio: Tuple[float, float, float]) -> None:
    if len(split_ratio) != 3:
        raise ValueError('split_ratio must contain exactly three values: train, val, test.')
    if any(ratio <= 0.0 for ratio in split_ratio):
        raise ValueError('split_ratio values must all be positive.')

    ratio_sum = float(sum(split_ratio))
    if not np.isclose(ratio_sum, 1.0):
        raise ValueError('split_ratio must sum to 1.0.')


def _compute_split_counts(
    num_rows: int,
    split_ratio: Tuple[float, float, float],
) -> np.ndarray:
    if num_rows < 3:
        raise ValueError('At least 3 valid rows are required to create train/val/test splits.')

    scaled_counts = np.asarray(split_ratio, dtype=np.float64) * num_rows
    split_counts = np.floor(scaled_counts).astype(np.int64)
    fractional_parts = scaled_counts - split_counts

    remainder = int(num_rows - int(split_counts.sum()))
    for index in np.argsort(-fractional_parts)[:remainder]:
        split_counts[int(index)] += 1

    zero_splits = [index for index, count in enumerate(split_counts) if int(count) == 0]
    for split_index in zero_splits:
        donor_index = int(np.argmax(split_counts))
        if int(split_counts[donor_index]) <= 1:
            raise ValueError('Unable to allocate at least one row to every split.')

        split_counts[donor_index] -= 1
        split_counts[split_index] += 1

    return split_counts


def _split_row_references(
    row_references: np.ndarray,
    split_ratio: Tuple[float, float, float],
    seed: int,
) -> Dict[str, np.ndarray]:
    split_counts = _compute_split_counts(
        num_rows=int(row_references.size),
        split_ratio=split_ratio,
    )
    rng = np.random.default_rng(seed)
    shuffled_indices = np.array(row_references, copy=True)
    rng.shuffle(shuffled_indices)

    train_count, val_count, test_count = [int(count) for count in split_counts]
    return {
        'train': shuffled_indices[:train_count],
        'val': shuffled_indices[train_count:train_count + val_count],
        'test': shuffled_indices[train_count + val_count:train_count + val_count + test_count],
    }


def _stable_split_seed(seed: int, identifier: str) -> int:
    digest = sha256(identifier.encode('utf-8')).digest()
    hashed_value = int.from_bytes(digest[:8], byteorder='big', signed=False)
    return int(seed) + hashed_value


def _write_split_delimited_files(
    source_path: Path,
    output_paths: Dict[str, Path],
    split_row_offsets: Dict[str, np.ndarray],
) -> None:
    with source_path.open('r', encoding='utf-8') as source_handle:
        for split_name, output_path in output_paths.items():
            with output_path.open('w', encoding='utf-8') as output_handle:
                for row_offset in split_row_offsets[split_name]:
                    source_handle.seek(int(row_offset))
                    line = source_handle.readline()
                    if line == '':
                        raise ValueError(
                            f"Failed to read row offset {row_offset} from {source_path} while materializing {split_name}."
                        )
                    output_handle.write(line)


def _write_split_parquet_files(
    source_path: Path,
    output_paths: Dict[str, Path],
    split_indices: Dict[str, np.ndarray],
) -> None:
    frame = pd.read_parquet(source_path)
    for split_name, output_path in output_paths.items():
        split_frame = frame.iloc[split_indices[split_name].tolist()]
        split_frame.to_parquet(output_path, index=False)
