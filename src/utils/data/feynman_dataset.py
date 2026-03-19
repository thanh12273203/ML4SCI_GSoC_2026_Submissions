from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset

from .data_loader import DatasetPacker, SampleTableReader
from .tokenizer import ExpressionTokenizer, FloatTokenizer
from .vocab import EquationRecord, Vocab, load_equation_records
from ...configs import TokenizerConfig


class FeynmanDataset(Dataset):
    """
    Lazy dataset wrapper over the existing Feynman packing pipeline.

    Parameters
    ----------
    dataset_dir: str
        Directory containing the equation files for this dataset.
    metadata_path: str
        Path to the equation metadata used to resolve records.
    config: TokenizerConfig
        Tokenizer and packing configuration.
    vocab: Vocab
        Shared vocabulary used by the expression and numeric tokenizers.
    task_mode: str
        One of `'jepa'` or `'symreg'`.
    num_samples: int, optional
        Number of numeric rows sampled per packed example in standard or
        deterministic evaluation mode. Defaults to the tokenizer
        configuration.
    records: Sequence[EquationRecord], optional
        Preselected equation records to expose through this dataset. When not
        provided, all records resolvable under `dataset_dir` are used.
    """
    def __init__(
        self,
        dataset_dir: str,
        metadata_path: str,
        config: TokenizerConfig,
        vocab: Vocab,
        task_mode: str = 'jepa',
        num_samples: int = None,
        records: Sequence[EquationRecord] = None
    ):
        if task_mode not in {'jepa', 'symreg'}:
            raise ValueError("task_mode must be either 'jepa' or 'symreg'.")

        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.dataset_dir}")
        if not self.dataset_dir.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {self.dataset_dir}")

        self.metadata_path = str(metadata_path)
        self.config = config
        self.vocab = vocab
        self.task_mode = task_mode
        self.num_samples = (
            config.num_samples_per_equation if num_samples is None else int(num_samples)
        )
        self.sample_reader = SampleTableReader(data_root=str(self.dataset_dir))
        self.packer = DatasetPacker(
            config=config,
            vocab=vocab,
            expression_tokenizer=ExpressionTokenizer(config=config, vocab=vocab),
            float_tokenizer=FloatTokenizer(config=config),
            sample_reader=self.sample_reader
        )

        if records is None:
            all_records = load_equation_records(self.metadata_path, max_variables=config.max_variables)
            matched_records = _match_records_to_data_dir(
                records=all_records,
                data_dir=self.dataset_dir,
                sample_reader=self.sample_reader
            )
        else:
            matched_records = list(records)

        self.records = matched_records
        if len(self.records) == 0:
            raise ValueError(f"Dataset directory does not match any equation files: {self.dataset_dir}")

        self.num_train_files = len(self.records)
        self.rows_per_file = None
        self.files_per_step = None
        self.local_examples_per_step = None
        self.epoch_steps = None
        self._train_batching_enabled = False
        self._deterministic_eval_enabled = False
        self._rank = 0
        self._world_size = 1
        self._epoch_step_record_indices = None
        self._epoch_row_references = None
        self._eval_row_references = None

    def __len__(self) -> int:
        if self._train_batching_enabled:
            return int(self.epoch_steps) * int(self.local_examples_per_step)

        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        if index < 0 or index >= len(self):
            raise IndexError("FeynmanDataset index is out of range.")

        if self._train_batching_enabled:
            step_index = index // int(self.local_examples_per_step)
            local_record_offset = index % int(self.local_examples_per_step)
            cycle_index = step_index // int(self.num_train_files // self.files_per_step)
            record_index = int(self._epoch_step_record_indices[step_index][local_record_offset])
            record = self.records[record_index]
            row_references = self._epoch_row_references[record_index][cycle_index]
            x_raw, y_raw = self.sample_reader.read_rows_by_reference(
                record=record,
                row_references=row_references,
            )
            packed_example = self.packer.build_example_from_arrays(
                record=record,
                x_raw=x_raw,
                y_raw=y_raw,
            )
        elif self._deterministic_eval_enabled:
            record = self.records[index]
            row_references = self._eval_row_references[index]
            x_raw, y_raw = self.sample_reader.read_rows_by_reference(
                record=record,
                row_references=row_references,
            )
            packed_example = self.packer.build_example_from_arrays(
                record=record,
                x_raw=x_raw,
                y_raw=y_raw,
            )
        else:
            record = self.records[index]
            packed_example = self.packer.build_example(
                record=record,
                num_samples=self.num_samples
            )

        task_example = dict(packed_example[self.task_mode])
        task_example.update(
            {
                'equation_id': packed_example['equation_id'],
                'num_variables': packed_example['num_variables'],
                'variable_name_map': packed_example['variable_name_map'],
                'scaling': packed_example['scaling']
            }
        )
        return task_example

    def configure_train_batching(
        self,
        total_rows_per_step: int,
        files_per_step: int,
        world_size: int = 1,
        rank: int = 0
    ) -> None:
        if total_rows_per_step <= 0:
            raise ValueError('total_rows_per_step must be positive.')
        if files_per_step <= 0:
            raise ValueError('files_per_step must be positive.')
        if world_size <= 0:
            raise ValueError('world_size must be positive.')
        if rank < 0 or rank >= world_size:
            raise ValueError("rank must be within [0, world_size).")
        if self.num_train_files == 0:
            raise ValueError("Train batching requires at least one equation file.")
        if files_per_step > self.num_train_files:
            raise ValueError(
                f"files_per_step ({files_per_step}) cannot exceed the number of train files ({self.num_train_files})."
            )
        if total_rows_per_step % files_per_step != 0:
            raise ValueError(
                "total_rows_per_step must be divisible by files_per_step."
            )
        if self.num_train_files % files_per_step != 0:
            raise ValueError(
                "The number of train files must be divisible by files_per_step for train batching."
            )
        if files_per_step % world_size != 0:
            raise ValueError(
                "files_per_step must be divisible by world_size for train batching."
            )

        self.rows_per_file = total_rows_per_step // files_per_step
        if self.rows_per_file <= 0:
            raise ValueError("Train batching requires at least one row per selected file.")

        self.files_per_step = int(files_per_step)
        self._train_batching_enabled = True
        self._deterministic_eval_enabled = False
        self._world_size = world_size
        self._rank = rank
        self.local_examples_per_step = self.files_per_step // world_size
        self.reset_epoch_sampling(epoch=0)

    def reset_epoch_sampling(self, epoch: int = 0) -> None:
        if not self._train_batching_enabled:
            return

        rng = np.random.default_rng(self.config.random_seed + int(epoch))
        row_references_by_record = []
        min_chunks_per_record = None
        for record in self.records:
            row_references = np.asarray(
                self.sample_reader.get_valid_row_references(record),
                dtype=np.int64,
            )
            if row_references.size < int(self.rows_per_file):
                raise ValueError(
                    f"Equation {record.equation_id} has only {row_references.size} valid rows, "
                    f"but balanced batching requires {self.rows_per_file}."
                )

            shuffled_references = np.array(row_references, copy=True)
            rng.shuffle(shuffled_references)
            record_chunk_count = int(shuffled_references.size // int(self.rows_per_file))
            if record_chunk_count == 0:
                raise ValueError(
                    f"Equation {record.equation_id} cannot provide one full chunk of {self.rows_per_file} rows."
                )

            if min_chunks_per_record is None:
                min_chunks_per_record = record_chunk_count
            else:
                min_chunks_per_record = min(min_chunks_per_record, record_chunk_count)

            row_references_by_record.append(shuffled_references)

        if min_chunks_per_record is None or min_chunks_per_record <= 0:
            raise ValueError("Train batching could not build any training steps.")

        steps_per_cycle = self.num_train_files // self.files_per_step
        self.epoch_steps = int(min_chunks_per_record) * int(steps_per_cycle)
        rows_per_file = int(self.rows_per_file)
        self._epoch_row_references = []
        for shuffled_references in row_references_by_record:
            usable_count = int(min_chunks_per_record) * rows_per_file
            trimmed_references = shuffled_references[:usable_count]
            self._epoch_row_references.append(
                trimmed_references.reshape(int(min_chunks_per_record), rows_per_file)
            )

        step_record_indices = []
        local_start = self._rank * self.local_examples_per_step
        local_end = local_start + self.local_examples_per_step
        for _ in range(int(min_chunks_per_record)):
            shuffled_record_indices = rng.permutation(self.num_train_files)
            for offset in range(0, self.num_train_files, self.files_per_step):
                selected_record_indices = shuffled_record_indices[offset:offset + self.files_per_step]
                local_record_indices = selected_record_indices[local_start:local_end]
                step_record_indices.append(local_record_indices.tolist())

        self._epoch_step_record_indices = step_record_indices

    def configure_deterministic_evaluation(
        self,
        num_samples: int = None
    ) -> None:
        resolved_num_samples = self.num_samples if num_samples is None else int(num_samples)
        if resolved_num_samples <= 0:
            raise ValueError('num_samples must be positive for deterministic evaluation.')

        rng = np.random.default_rng(self.config.random_seed)
        self._eval_row_references = []
        for record in self.records:
            row_references = np.asarray(
                self.sample_reader.get_valid_row_references(record),
                dtype=np.int64,
            )
            if row_references.size < resolved_num_samples:
                raise ValueError(
                    f"Equation {record.equation_id} has only {row_references.size} valid rows, "
                    f"but deterministic evaluation requires {resolved_num_samples}."
                )

            shuffled_references = np.array(row_references, copy=True)
            rng.shuffle(shuffled_references)
            self._eval_row_references.append(shuffled_references[:resolved_num_samples])

        self._deterministic_eval_enabled = True
        self._train_batching_enabled = False
        self.files_per_step = None
        self.rows_per_file = None
        self.local_examples_per_step = None
        self.epoch_steps = None
        self._epoch_step_record_indices = None
        self._epoch_row_references = None


def build_datasets(
    metadata_path: str,
    data_dir: str,
    config: TokenizerConfig,
    vocab: Vocab,
    task_mode: str = 'jepa',
    num_samples: int = None,
    split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> Tuple[FeynmanDataset, FeynmanDataset, FeynmanDataset]:
    """
    Build train, validation, and test datasets from one equation-file directory.

    Parameters
    ----------
    metadata_path: str
        Path to the equation metadata.
    data_dir: str
        Directory containing the raw equation files.
    config: TokenizerConfig
        Tokenizer and packing configuration.
    vocab: Vocab
        Shared vocabulary instance.
    task_mode: str
        One of `'jepa'` or `'symreg'`.
    num_samples: int, optional
        Number of sampled numeric rows per packed example for validation and
        test-time packing. Training-time file-subset batching may override the
        per-example row count through the trainer.
    split_ratio: Tuple[float, float, float]
        Train, validation, and test split ratios.

    Returns
    -------
    Tuple[FeynmanDataset, FeynmanDataset, FeynmanDataset]
        Train, validation, and test datasets in that order.
    """
    data_root = Path(data_dir)
    if not data_root.exists():
        raise FileNotFoundError(f"data_dir does not exist: {data_root}")
    if not data_root.is_dir():
        raise NotADirectoryError(f"data_dir is not a directory: {data_root}")

    _validate_split_ratio(split_ratio=split_ratio)

    sample_reader = SampleTableReader(data_root=str(data_root))
    all_records = load_equation_records(metadata_path, max_variables=config.max_variables)
    matched_records = _match_records_to_data_dir(
        records=all_records,
        data_dir=data_root,
        sample_reader=sample_reader
    )
    split_records = _split_records(
        records=matched_records,
        split_ratio=split_ratio,
        seed=config.random_seed
    )

    train_dataset = FeynmanDataset(
        dataset_dir=str(data_root),
        metadata_path=metadata_path,
        config=config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=num_samples,
        records=split_records[0]
    )
    val_dataset = FeynmanDataset(
        dataset_dir=str(data_root),
        metadata_path=metadata_path,
        config=config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=num_samples,
        records=split_records[1]
    )
    test_dataset = FeynmanDataset(
        dataset_dir=str(data_root),
        metadata_path=metadata_path,
        config=config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=num_samples,
        records=split_records[2]
    )

    matched_equation_ids = {
        'train': {record.equation_id for record in train_dataset.records},
        'val': {record.equation_id for record in val_dataset.records},
        'test': {record.equation_id for record in test_dataset.records}
    }
    _validate_non_overlapping_splits(matched_equation_ids=matched_equation_ids)

    return train_dataset, val_dataset, test_dataset


def _match_records_to_data_dir(
    records: Sequence[EquationRecord],
    data_dir: Path,
    sample_reader: SampleTableReader
) -> List[EquationRecord]:
    matched_records = []
    matched_paths = set()
    for record in records:
        try:
            resolved_path = sample_reader.resolve_data_file(record)
        except FileNotFoundError:
            continue

        matched_records.append(record)
        matched_paths.add(resolved_path.resolve())

    data_files = {
        path.resolve()
        for path in data_dir.iterdir()
        if path.is_file()
    }
    unknown_files = sorted(str(path) for path in data_files - matched_paths)
    if unknown_files:
        raise ValueError(
            f"Data directory {data_dir} contains files that do not map to metadata records: {unknown_files}"
        )

    return matched_records


def _validate_split_ratio(split_ratio: Tuple[float, float, float]) -> None:
    if len(split_ratio) != 3:
        raise ValueError('split_ratio must contain exactly three values: train, val, test.')
    if any(ratio <= 0.0 for ratio in split_ratio):
        raise ValueError('split_ratio values must all be positive.')

    ratio_sum = float(sum(split_ratio))
    if not np.isclose(ratio_sum, 1.0):
        raise ValueError('split_ratio must sum to 1.0.')


def _split_records(
    records: Sequence[EquationRecord],
    split_ratio: Tuple[float, float, float],
    seed: int
) -> Tuple[List[EquationRecord], List[EquationRecord], List[EquationRecord]]:
    num_records = len(records)
    if num_records < 3:
        raise ValueError('At least 3 equations are required to build train/val/test splits.')

    scaled_counts = np.asarray(split_ratio, dtype=np.float64) * num_records
    split_counts = np.floor(scaled_counts).astype(np.int64)
    fractional_parts = scaled_counts - split_counts

    remainder = int(num_records - int(split_counts.sum()))
    for index in np.argsort(-fractional_parts)[:remainder]:
        split_counts[int(index)] += 1

    zero_splits = [index for index, count in enumerate(split_counts) if int(count) == 0]
    for split_index in zero_splits:
        donor_index = int(np.argmax(split_counts))
        if int(split_counts[donor_index]) <= 1:
            raise ValueError('Unable to allocate at least one equation to every split.')

        split_counts[donor_index] -= 1
        split_counts[split_index] += 1

    rng = np.random.default_rng(seed)
    shuffled_indices = np.arange(num_records)
    rng.shuffle(shuffled_indices)
    shuffled_records = [records[index] for index in shuffled_indices]

    train_count, val_count, test_count = [int(count) for count in split_counts]
    train_records = shuffled_records[:train_count]
    val_records = shuffled_records[train_count:train_count + val_count]
    test_records = shuffled_records[train_count + val_count:train_count + val_count + test_count]
    return train_records, val_records, test_records


def _validate_non_overlapping_splits(
    matched_equation_ids: Dict[str, set]
) -> None:
    split_pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
    for left_name, right_name in split_pairs:
        overlap = matched_equation_ids[left_name] & matched_equation_ids[right_name]
        if overlap:
            raise ValueError(
                f"Equation-level split overlap detected between {left_name} and {right_name}: {sorted(overlap)}"
            )
