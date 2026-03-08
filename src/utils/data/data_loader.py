import csv
import gzip
import json
import random
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp

from .tokenizer import ExpressionTokenizer, FloatTokenizer
from .vocab import EquationRecord, Vocab, load_equation_records
from ...configs import TokenizerConfig


def summarize_csv_schema(csv_path: str, max_variables: int = 10) -> Dict[str, Any]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames or []

    records = load_equation_records(csv_path, max_variables=max_variables)
    summary = {
        'csv_path': str(path),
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
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        table_path = self.resolve_data_file(record)
        if table_path.suffix.lower() == '.parquet':
            return self._read_parquet(table_path, record.num_variables, num_samples, seed)
        
        return self._read_delimited(table_path, record.num_variables, num_samples, seed)

    def _read_delimited(
        self,
        path: Path,
        num_variables: int,
        num_samples: int,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rng = random.Random(seed)
        reservoir = []
        valid_rows = 0
        expected_cols = num_variables + 1

        with path.open('r', encoding='utf-8') as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue

                values = np.fromstring(line, sep=' ', dtype=np.float64)
                if values.size == 0:
                    values = np.fromstring(line, sep=',', dtype=np.float64)
                if values.size < expected_cols:
                    continue
                if values.size > expected_cols:
                    values = values[:expected_cols]

                valid_rows += 1
                if len(reservoir) < num_samples:
                    reservoir.append(values)
                else:
                    swap_idx = rng.randint(0, valid_rows - 1)
                    if swap_idx < num_samples:
                        reservoir[swap_idx] = values

        if not reservoir:
            raise ValueError(f"No valid numeric rows found in sample table: {path}")

        table = np.vstack(reservoir)
        x = table[:, :num_variables].astype(np.float64, copy=False)
        y = table[:, num_variables].astype(np.float64, copy=False)
        return x, y

    def _read_parquet(
        self,
        path: Path,
        num_variables: int,
        num_samples: int,
        seed: int,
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
            frame = frame.sample(n=num_samples, random_state=seed)

        values = frame.iloc[:, : num_variables + 1].to_numpy(dtype=np.float64)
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
        sample_reader: SampleTableReader,
    ) -> None:
        self.config = config
        self.vocab = vocab
        self.expression_tokenizer = expression_tokenizer
        self.float_tokenizer = float_tokenizer
        self.sample_reader = sample_reader

    def build_encoder_tokens(
        self,
        record: EquationRecord,
        x_scaled: np.ndarray,
        y_scaled: np.ndarray,
        numeric_token_histogram: Dict[str, int],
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
                for token in float_tokens:
                    numeric_token_histogram[token] = numeric_token_histogram.get(token, 0) + 1

            tokens.append('<Y>')
            y_tokens = self.float_tokenizer.encode_float(
                value=float(y_scaled[row_idx]),
                field_name='Y',
            )
            tokens.extend(y_tokens)
            for token in y_tokens:
                numeric_token_histogram[token] = numeric_token_histogram.get(token, 0) + 1

            tokens.append('<SAMPLE_END>')

        tokens.append('<EOS>')
        return tokens

    def build_example(
        self,
        record: EquationRecord,
        num_samples: int,
        seed: int,
        numeric_token_histogram: Dict[str, int],
    ) -> Dict[str, Any]:
        x_raw, y_raw = self.sample_reader.get_samples(record, num_samples=num_samples, seed=seed)
        scaling = self.float_tokenizer.build_scaling(record, x=x_raw, y=y_raw)
        x_scaled = self.float_tokenizer.scale_x(x_raw, scaling)
        y_scaled = self.float_tokenizer.scale_y(y_raw, scaling)

        encoder_tokens = self.build_encoder_tokens(
            record=record,
            x_scaled=x_scaled,
            y_scaled=y_scaled,
            numeric_token_histogram=numeric_token_histogram,
        )
        decoder_tokens = self.expression_tokenizer.tokenize(record)
        missing_encoder = self.vocab.unknown_tokens(encoder_tokens)
        missing_decoder = self.vocab.unknown_tokens(decoder_tokens)
        if missing_encoder or missing_decoder:
            raise ValueError(
                f"Unknown tokens for equation {record.equation_id}. "
                f"Encoder: {missing_encoder[:5]}, Decoder: {missing_decoder[:5]}"
            )

        encoder_input_ids = self.vocab.encode_tokens(encoder_tokens)
        decoder_ids = self.vocab.encode_tokens(decoder_tokens)

        variable_map = {name: f"X{i}" for i, name in enumerate(record.variable_names, start=1)}
        example = {
            'equation_id': record.equation_id,
            'num_variables': record.num_variables,
            'variable_name_map': variable_map,
            'scaling': scaling,
            'encoder_input_ids': encoder_input_ids,
            'decoder_input_ids': decoder_ids[:-1],
            'decoder_target_ids': decoder_ids[1:],
        }
        if self.config.include_attention_mask:
            example['encoder_attention_mask'] = [1] * len(encoder_input_ids)
            example['decoder_attention_mask'] = [1] * len(example['decoder_input_ids'])

        return example

    def pack_records(
        self,
        records: Sequence[EquationRecord],
        output_dir: str,
        num_samples: Optional[int] = None,
        shard_size: Optional[int] = None,
        seed: Optional[int] = None,
        max_equations: Optional[int] = None,
    ) -> Dict[str, Any]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        num_samples = num_samples if num_samples is not None else self.config.num_samples_per_equation
        shard_size = shard_size if shard_size is not None else self.config.shard_size
        seed = seed if seed is not None else self.config.random_seed

        selected_records = list(records)
        if max_equations is not None:
            selected_records = selected_records[:max_equations]

        shard = []
        shard_index = 0

        encoder_lengths = []
        decoder_lengths = []
        numeric_token_histogram = {}
        scaling_summary = {}

        for idx, record in enumerate(selected_records):
            example_seed = seed + idx
            example = self.build_example(
                record=record,
                num_samples=num_samples,
                seed=example_seed,
                numeric_token_histogram=numeric_token_histogram,
            )
            shard.append(example)
            encoder_lengths.append(len(example['encoder_input_ids']))
            decoder_lengths.append(len(example['decoder_target_ids']))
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
            'encoder_length': _distribution_stats(encoder_lengths),
            'decoder_length': _distribution_stats(decoder_lengths),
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
