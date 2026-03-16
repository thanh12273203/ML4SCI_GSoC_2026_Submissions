from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from torch.utils.data import Dataset

from .data_loader import DatasetPacker, SampleTableReader
from .tokenizer import ExpressionTokenizer, FloatTokenizer
from .vocab import EquationRecord, Vocab, load_equation_records
from ...configs import TokenizerConfig


class FeynmanDataset(Dataset):
    """
    Lazy dataset wrapper around `DatasetPacker` for causal Feynman examples.

    Parameters
    ----------
    records: Sequence[EquationRecord]
        Equation records assigned to this split.
    packer: DatasetPacker
        Shared packer used as the single source of truth for tokenization and
        packed-example construction.
    task_mode: str
        One of `'jepa'` or `'symreg'`.
    num_samples: Optional[int]
        Number of numeric rows sampled per packed example. Defaults to the
        packer configuration.
    base_seed: int
        Base random seed used to derive deterministic per-item sampling seeds.
    examples_per_equation: int
        Number of independently sampled packed examples exposed for each
        equation file.
    """
    def __init__(
        self,
        records: Sequence[EquationRecord],
        packer: DatasetPacker,
        task_mode: str = 'jepa',
        num_samples: Optional[int] = None,
        base_seed: int = 0,
        examples_per_equation: int = 1
    ) -> None:
        if task_mode not in {'jepa', 'symreg'}:
            raise ValueError("task_mode must be either 'jepa' or 'symreg'.")
        if examples_per_equation < 1:
            raise ValueError("examples_per_equation must be at least 1.")
        if len(records) == 0:
            raise ValueError("FeynmanDataset requires at least one equation record.")

        self.records = list(records)
        self.packer = packer
        self.task_mode = task_mode
        self.num_samples = (
            packer.config.num_samples_per_equation
            if num_samples is None else int(num_samples)
        )
        self.base_seed = int(base_seed)
        self.examples_per_equation = int(examples_per_equation)

    def __len__(self) -> int:
        return len(self.records) * self.examples_per_equation

    def __getitem__(self, index: int) -> Dict[str, object]:
        if index < 0 or index >= len(self):
            raise IndexError("FeynmanDataset index is out of range.")

        record_index = index // self.examples_per_equation
        example_index = index % self.examples_per_equation
        record = self.records[record_index]
        seed = self.base_seed + index

        packed_example = self.packer.build_example(
            record=record,
            num_samples=self.num_samples,
            seed=seed,
            numeric_token_histogram={},
        )
        task_example = dict(packed_example[self.task_mode])
        task_example.update(
            {
                'equation_id': packed_example['equation_id'],
                'num_variables': packed_example['num_variables'],
                'variable_name_map': packed_example['variable_name_map'],
                'scaling': packed_example['scaling'],
                'example_index': example_index,
            }
        )
        return task_example


def build_datasets(
    csv_path: str,
    train_data_root: str,
    val_data_root: str,
    test_data_root: str,
    config: TokenizerConfig,
    vocab: Vocab,
    task_mode: str = 'jepa',
    num_samples: Optional[int] = None,
    examples_per_equation: int = 1,
    base_seed: Optional[int] = None
) -> Tuple[FeynmanDataset, FeynmanDataset, FeynmanDataset]:
    """
    Build train, validation, and test datasets from split directories.

    Parameters
    ----------
    csv_path: str
        Path to the equation metadata CSV.
    train_data_root: str
        Directory containing the training equation files.
    val_data_root: str
        Directory containing the validation equation files.
    test_data_root: str
        Directory containing the test equation files.
    config: TokenizerConfig
        Tokenizer and packing configuration.
    vocab: Vocab
        Shared vocabulary instance.
    task_mode: str
        One of `'jepa'` or `'symreg'`.
    num_samples: Optional[int]
        Number of sampled numeric rows per packed example.
    examples_per_equation: int
        Number of packed examples exposed per equation record.
    base_seed: Optional[int]
        Base random seed. Defaults to `config.random_seed`.

    Returns
    -------
    Tuple[FeynmanDataset, FeynmanDataset, FeynmanDataset]
        Train, validation, and test datasets in that order.
    """

    if task_mode not in {'jepa', 'symreg'}:
        raise ValueError("task_mode must be either 'jepa' or 'symreg'.")
    if examples_per_equation < 1:
        raise ValueError("examples_per_equation must be at least 1.")

    split_roots = {
        'train': Path(train_data_root),
        'val': Path(val_data_root),
        'test': Path(test_data_root),
    }
    for split_name, split_root in split_roots.items():
        if not split_root.exists():
            raise FileNotFoundError(f"{split_name} split directory does not exist: {split_root}")
        if not split_root.is_dir():
            raise NotADirectoryError(f"{split_name} split path is not a directory: {split_root}")

    records = load_equation_records(csv_path, max_variables=config.max_variables)
    if len(records) == 0:
        raise ValueError("No equation records were loaded from the CSV.")

    expression_tokenizer = ExpressionTokenizer(config=config, vocab=vocab)
    split_records = {}
    split_readers = {}
    matched_equation_ids = {}

    for split_name, split_root in split_roots.items():
        split_reader = SampleTableReader(data_root=str(split_root))
        records_for_split = _match_records_to_split(
            records=records,
            split_root=split_root,
            sample_reader=split_reader,
        )
        if len(records_for_split) == 0:
            raise ValueError(f"{split_name} split directory does not match any equation files.")

        split_records[split_name] = records_for_split
        split_readers[split_name] = split_reader
        matched_equation_ids[split_name] = {record.equation_id for record in records_for_split}

    _validate_non_overlapping_splits(matched_equation_ids=matched_equation_ids)

    effective_seed = config.random_seed if base_seed is None else int(base_seed)
    effective_num_samples = (
        config.num_samples_per_equation if num_samples is None else int(num_samples)
    )
    datasets = {}
    split_seed_offsets = {'train': 0, 'val': 1_000_000, 'test': 2_000_000}

    for split_name in ('train', 'val', 'test'):
        packer = DatasetPacker(
            config=config,
            vocab=vocab,
            expression_tokenizer=expression_tokenizer,
            float_tokenizer=FloatTokenizer(config=config),
            sample_reader=split_readers[split_name],
        )
        datasets[split_name] = FeynmanDataset(
            records=split_records[split_name],
            packer=packer,
            task_mode=task_mode,
            num_samples=effective_num_samples,
            base_seed=effective_seed + split_seed_offsets[split_name],
            examples_per_equation=examples_per_equation,
        )

    return datasets['train'], datasets['val'], datasets['test']


def _match_records_to_split(
    records: Sequence[EquationRecord],
    split_root: Path,
    sample_reader: SampleTableReader,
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

    split_files = {
        path.resolve()
        for path in split_root.iterdir()
        if path.is_file()
    }
    unknown_files = sorted(str(path) for path in split_files - matched_paths)
    if unknown_files:
        raise ValueError(
            f"Split directory {split_root} contains files that do not map to CSV records: {unknown_files}"
        )

    return matched_records


def _validate_non_overlapping_splits(
    matched_equation_ids: Dict[str, Set[str]]
) -> None:
    split_pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
    for left_name, right_name in split_pairs:
        overlap = matched_equation_ids[left_name] & matched_equation_ids[right_name]
        if overlap:
            raise ValueError(
                f"Equation-level split overlap detected between {left_name} and {right_name}: {sorted(overlap)}"
            )
