import csv
import json
import shutil
import uuid
from pathlib import Path
from typing import Tuple

from src.configs import TokenizerConfig
from src.utils.data import (
    FeynmanDataset,
    Vocab,
    materialize_row_splits,
)


def _make_test_root() -> Path:
    root = Path('tests') / f'.tmp_dataset_loader_{uuid.uuid4().hex}'
    root.mkdir(parents=True, exist_ok=False)
    return root


def _build_test_vocab(config: TokenizerConfig) -> Vocab:
    return Vocab.from_config(config=config, int_range=config.int_range)


def _write_source_fixture(
    root: Path,
    num_equations: int = 3,
    num_rows: int = 20,
) -> Tuple[Path, Path]:
    data_dir = root / 'source_data'
    data_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    for equation_index in range(num_equations):
        file_id = f'eq_{equation_index}.txt'
        metadata_rows.append(
            {
                'equation_id': f'eq_{equation_index}',
                'Formula': 'x + 1',
                '# variables': '1',
                'v1_name': 'x',
                'v1_low': '-2',
                'v1_high': '2',
                'data_file_id': file_id,
            }
        )
        data_path = data_dir / file_id
        with data_path.open('w', encoding='utf-8') as handle:
            for row_index in range(num_rows):
                x_value = float(equation_index * 100 + row_index)
                y_value = x_value + 1.0
                handle.write(f'{x_value:.3f} {y_value:.3f}\n')

    metadata_path = root / 'equations.csv'
    with metadata_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metadata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metadata_rows)

    return metadata_path, data_dir


def _materialize_fixture(
    root: Path,
    num_equations: int = 3,
    num_rows: int = 20,
) -> Tuple[Path, Path, Path]:
    metadata_path, source_data_dir = _write_source_fixture(
        root=root,
        num_equations=num_equations,
        num_rows=num_rows,
    )
    split_root = root / 'row_splits'
    materialize_row_splits(
        metadata_path=str(metadata_path),
        source_data_dir=str(source_data_dir),
        output_root_dir=str(split_root),
        split_ratio=(0.8, 0.1, 0.1),
        seed=0,
        max_variables=4,
    )
    return metadata_path, source_data_dir, split_root


def test_materialize_row_splits_writes_split_directories_and_manifest() -> None:
    root = _make_test_root()
    try:
        _, source_data_dir, split_root = _materialize_fixture(root=root)
        manifest_path = split_root / 'split_manifest.json'
        assert manifest_path.exists()

        with manifest_path.open('r', encoding='utf-8') as handle:
            manifest = json.load(handle)

        assert manifest['source_data_dir'] == str(source_data_dir)
        assert set(manifest['splits'].keys()) == {'train', 'val', 'test'}
        assert len(manifest['files']) == 3

        for split_name in ('train', 'val', 'test'):
            split_dir = split_root / split_name
            assert split_dir.is_dir()
            assert {path.name for path in split_dir.iterdir()} == {
                'eq_0.txt', 'eq_1.txt', 'eq_2.txt'
            }

        for file_entry in manifest['files']:
            assert file_entry['original_row_count'] == 20
            assert file_entry['train_row_count'] == 16
            assert file_entry['val_row_count'] == 2
            assert file_entry['test_row_count'] == 2
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_materialize_row_splits_preserves_disjoint_row_partitions() -> None:
    root = _make_test_root()
    try:
        _, source_data_dir, split_root = _materialize_fixture(root=root, num_equations=1, num_rows=20)
        source_lines = (source_data_dir / 'eq_0.txt').read_text(encoding='utf-8').splitlines()
        train_lines = (split_root / 'train' / 'eq_0.txt').read_text(encoding='utf-8').splitlines()
        val_lines = (split_root / 'val' / 'eq_0.txt').read_text(encoding='utf-8').splitlines()
        test_lines = (split_root / 'test' / 'eq_0.txt').read_text(encoding='utf-8').splitlines()

        assert len(train_lines) == 16
        assert len(val_lines) == 2
        assert len(test_lines) == 2
        assert set(train_lines).isdisjoint(val_lines)
        assert set(train_lines).isdisjoint(test_lines)
        assert set(val_lines).isdisjoint(test_lines)
        assert set(train_lines) | set(val_lines) | set(test_lines) == set(source_lines)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_materialize_row_splits_rebuilds_existing_split_dirs_without_manifest() -> None:
    root = _make_test_root()
    try:
        metadata_path, source_data_dir = _write_source_fixture(root=root, num_equations=2, num_rows=20)
        split_root = root / 'row_splits'
        for split_name in ('train', 'val', 'test'):
            split_dir = split_root / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            stale_path = split_dir / 'stale.txt'
            stale_path.write_text('stale\n', encoding='utf-8')

        manifest = materialize_row_splits(
            metadata_path=str(metadata_path),
            source_data_dir=str(source_data_dir),
            output_root_dir=str(split_root),
            split_ratio=(0.8, 0.1, 0.1),
            seed=0,
            max_variables=4,
        )

        assert len(manifest['files']) == 2
        for split_name in ('train', 'val', 'test'):
            split_dir = split_root / split_name
            assert not (split_dir / 'stale.txt').exists()
            assert {path.name for path in split_dir.iterdir()} == {'eq_0.txt', 'eq_1.txt'}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_split_directories_construct_consistent_feynman_datasets() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8, random_seed=0)
        vocab = _build_test_vocab(config=config)

        train_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'train'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )
        val_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'val'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )
        test_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'test'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )

        assert all(
            isinstance(dataset, FeynmanDataset)
            for dataset in (train_dataset, val_dataset, test_dataset)
        )
        assert len(train_dataset.records) == 3
        assert len(val_dataset.records) == 3
        assert len(test_dataset.records) == 3
        train_ids = {record.equation_id for record in train_dataset.records}
        val_ids = {record.equation_id for record in val_dataset.records}
        test_ids = {record.equation_id for record in test_dataset.records}
        assert train_ids == val_ids == test_ids == {'eq_0', 'eq_1', 'eq_2'}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_rejects_missing_split_directory() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root)
        shutil.rmtree(split_root / 'val')
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5)
        vocab = _build_test_vocab(config=config)

        try:
            FeynmanDataset(
                dataset_dir=str(split_root / 'val'),
                metadata_path=str(metadata_path),
                config=config,
                vocab=vocab,
                task_mode='jepa',
            )
        except FileNotFoundError as exc:
            assert 'Dataset directory does not exist' in str(exc)
        else:
            raise AssertionError('Expected FileNotFoundError for missing split directory.')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_returns_jepa_contract_from_split_directory() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'train'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )

        example = train_dataset[0]
        tokens = vocab.decode_ids(example['input_ids'])
        pred_index = tokens.index('[PRED]')

        assert example['task_mode'] == 'jepa'
        assert example['pred_position'] == pred_index
        assert tokens[0] == '<BOS>'
        assert tokens[-1] == '<EOS>'
        assert '<SAMPLE>' in tokens[:pred_index]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_returns_symreg_contract_from_split_directory() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'train'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='symreg',
        )

        example = train_dataset[0]
        tokens = vocab.decode_ids(example['input_ids'])
        sep_index = tokens.index('<SEP>')

        assert example['task_mode'] == 'symreg'
        assert example['separator_position'] == sep_index
        assert tokens[0] == '<BOS>'
        assert tokens[-1] == '<EOS>'
        assert '<SAMPLE>' in tokens[:sep_index]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_caches_file_index_for_repeated_sampling() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'train'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )

        sample_reader = train_dataset.packer.sample_reader
        original_indexer = sample_reader._index_delimited_file
        calls = []

        def counted_indexer(path: Path, expected_cols: int):
            calls.append((path.name, expected_cols))
            return original_indexer(path=path, expected_cols=expected_cols)

        sample_reader._index_delimited_file = counted_indexer

        train_dataset[0]
        train_dataset[0]

        assert len(calls) == 1
        assert calls[0][1] == 2
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_train_batching_uses_subset_of_files_per_step() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root, num_equations=4, num_rows=20)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8, random_seed=7)
        vocab = _build_test_vocab(config=config)
        train_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'train'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )

        train_dataset.configure_train_batching(total_rows_per_step=8, files_per_step=2)

        assert train_dataset.files_per_step == 2
        assert train_dataset.rows_per_file == 4
        assert train_dataset.local_examples_per_step == 2
        assert train_dataset.epoch_steps == 8
        assert len(train_dataset) == 16

        for example_index in range(train_dataset.local_examples_per_step):
            example = train_dataset[example_index]
            tokens = vocab.decode_ids(example['input_ids'])
            assert tokens.count('<SAMPLE>') == 4
            assert tokens.count('<SAMPLE_END>') == 4

        first_step_ids = {
            train_dataset[example_index]['equation_id']
            for example_index in range(train_dataset.local_examples_per_step)
        }
        assert len(first_step_ids) == 2
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_train_batching_rejects_invalid_batching_arguments() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root, num_equations=4, num_rows=20)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'train'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )

        try:
            train_dataset.configure_train_batching(total_rows_per_step=10, files_per_step=3)
        except ValueError as exc:
            assert 'divisible by files_per_step' in str(exc)
        else:
            raise AssertionError('Expected ValueError for invalid total_rows_per_step.')

        try:
            train_dataset.configure_train_batching(total_rows_per_step=9, files_per_step=3)
        except ValueError as exc:
            assert 'divisible by files_per_step for train batching' in str(exc)
        else:
            raise AssertionError('Expected ValueError for invalid files_per_step.')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_train_batching_avoids_within_epoch_repetition() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root, num_equations=4, num_rows=20)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8, random_seed=3)
        vocab = _build_test_vocab(config=config)
        train_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'train'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
        )

        train_dataset.configure_train_batching(total_rows_per_step=8, files_per_step=2)
        for record_index, chunk_matrix in enumerate(train_dataset._epoch_row_references):
            flattened_references = chunk_matrix.reshape(-1).tolist()
            assert len(flattened_references) == len(set(flattened_references))
            assert len(flattened_references) == 16

            resolved_path = train_dataset.sample_reader.resolve_data_file(train_dataset.records[record_index])
            assert resolved_path.exists()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_feynman_dataset_deterministic_evaluation_returns_stable_examples() -> None:
    root = _make_test_root()
    try:
        metadata_path, _, split_root = _materialize_fixture(root=root, num_equations=3, num_rows=20)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=2, int_range=8, random_seed=11)
        vocab = _build_test_vocab(config=config)
        eval_dataset = FeynmanDataset(
            dataset_dir=str(split_root / 'val'),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='symreg',
        )

        eval_dataset.configure_deterministic_evaluation(num_samples=2)
        first_example = eval_dataset[0]
        second_example = eval_dataset[0]

        assert first_example['input_ids'] == second_example['input_ids']
        assert first_example['labels'] == second_example['labels']
    finally:
        shutil.rmtree(root, ignore_errors=True)
