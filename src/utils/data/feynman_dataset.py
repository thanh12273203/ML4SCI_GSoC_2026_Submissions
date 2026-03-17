from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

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
        Directory containing the equation files assigned to this split.
    csv_path: str
        Path to the equation metadata CSV used to resolve records.
    config: TokenizerConfig
        Tokenizer and packing configuration.
    vocab: Vocab
        Shared vocabulary used by the expression and numeric tokenizers.
    task_mode: str
        One of `'jepa'` or `'symreg'`.
    num_samples: Optional[int]
        Number of numeric rows sampled per packed example. Defaults to the
        tokenizer configuration.
    """
    def __init__(
        self,
        dataset_dir: str,
        csv_path: str,
        config: TokenizerConfig,
        vocab: Vocab,
        task_mode: str = 'jepa',
        num_samples: Optional[int] = None
    ):
        if task_mode not in {'jepa', 'symreg'}:
            raise ValueError("task_mode must be either 'jepa' or 'symreg'.")

        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.dataset_dir}")
        if not self.dataset_dir.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {self.dataset_dir}")

        self.csv_path = str(csv_path)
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

        all_records = load_equation_records(self.csv_path, max_variables=config.max_variables)
        self.records = _match_records_to_split(
            records=all_records,
            split_root=self.dataset_dir,
            sample_reader=self.sample_reader
        )
        if len(self.records) == 0:
            raise ValueError(f"Dataset directory does not match any equation files: {self.dataset_dir}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        if index < 0 or index >= len(self):
            raise IndexError("FeynmanDataset index is out of range.")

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


def build_datasets(
    csv_path: str,
    train_data_root: str,
    val_data_root: str,
    test_data_root: str,
    config: TokenizerConfig,
    vocab: Vocab,
    task_mode: str = 'jepa',
    num_samples: Optional[int] = None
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

    Returns
    -------
    Tuple[FeynmanDataset, FeynmanDataset, FeynmanDataset]
        Train, validation, and test datasets in that order.
    """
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

    train_dataset = FeynmanDataset(
        dataset_dir=train_data_root,
        csv_path=csv_path,
        config=config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=num_samples,
    )
    val_dataset = FeynmanDataset(
        dataset_dir=val_data_root,
        csv_path=csv_path,
        config=config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=num_samples,
    )
    test_dataset = FeynmanDataset(
        dataset_dir=test_data_root,
        csv_path=csv_path,
        config=config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=num_samples,
    )

    matched_equation_ids = {
        'train': {record.equation_id for record in train_dataset.records},
        'val': {record.equation_id for record in val_dataset.records},
        'test': {record.equation_id for record in test_dataset.records},
    }
    _validate_non_overlapping_splits(matched_equation_ids=matched_equation_ids)

    return train_dataset, val_dataset, test_dataset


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
