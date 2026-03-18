import csv
import gzip
import json
import shutil
import uuid
from pathlib import Path
from typing import Tuple

from src.configs import TokenizerConfig
from src.utils.data import (
    DatasetPacker,
    ExpressionTokenizer,
    FeynmanDataset,
    FloatTokenizer,
    SampleTableReader,
    Vocab,
    build_datasets,
    load_equation_records,
)
from src.utils.data.feynman_dataset import _split_records


METADATA_PATH = Path('data/FeynmanEquations.xlsx')
DATA_ROOT = Path('data/Feynman_with_units')


def _load_jsonl_gz(path: Path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _write_split_fixture(root: Path) -> Tuple[Path, Path]:
    data_dir = root / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            'equation_id': 'eq_train',
            'Formula': 'x + 1',
            '# variables': '1',
            'v1_name': 'x',
            'v1_low': '-2',
            'v1_high': '2',
            'data_file_id': 'eq_train.txt',
        },
        {
            'equation_id': 'eq_val',
            'Formula': 'sin(x)',
            '# variables': '1',
            'v1_name': 'x',
            'v1_low': '-3',
            'v1_high': '3',
            'data_file_id': 'eq_val.txt',
        },
        {
            'equation_id': 'eq_test',
            'Formula': 'x * x',
            '# variables': '1',
            'v1_name': 'x',
            'v1_low': '-4',
            'v1_high': '4',
            'data_file_id': 'eq_test.txt',
        },
    ]

    metadata_path = root / 'equations.csv'
    with metadata_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        data_path = data_dir / row['data_file_id']
        with data_path.open('w', encoding='utf-8') as handle:
            for value in range(24):
                x_value = float(value) / 4.0
                y_value = x_value + 1.0
                handle.write(f'{x_value:.3f} {y_value:.3f}\n')

    return metadata_path, data_dir


def _build_test_vocab(config: TokenizerConfig) -> Vocab:
    return Vocab.from_config(config=config, int_range=config.int_range)


def _write_balanced_fixture(root: Path, num_equations: int = 4, num_rows: int = 12) -> Tuple[Path, Path]:
    data_dir = root / 'balanced_data'
    data_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for equation_index in range(num_equations):
        file_id = f'eq_{equation_index}.txt'
        rows.append(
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

    metadata_path = root / 'balanced_equations.csv'
    with metadata_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return metadata_path, data_dir


def _make_test_root() -> Path:
    root = Path('tests') / f'.tmp_dataset_loader_{uuid.uuid4().hex}'
    root.mkdir(parents=True, exist_ok=False)
    return root


def test_dataset_packer_subset_builds_valid_sequences() -> None:
    config = TokenizerConfig(
        max_variables=10,
        num_samples_per_equation=4,
        int_range=64,
        output_format='jsonl_gz',
        shard_size=2,
    )
    records = load_equation_records(str(METADATA_PATH), max_variables=config.max_variables)[:3]
    vocab = _build_test_vocab(config=config)
    expression_tokenizer = ExpressionTokenizer(config=config, vocab=vocab)
    float_tokenizer = FloatTokenizer(config=config)
    sample_reader = SampleTableReader(data_root=str(DATA_ROOT))
    packer = DatasetPacker(
        config=config,
        vocab=vocab,
        expression_tokenizer=expression_tokenizer,
        float_tokenizer=float_tokenizer,
        sample_reader=sample_reader,
    )

    output_root = Path('tests/.tmp_dataset_packer')
    if output_root.exists():
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    stats = packer.pack_records(
        records=records,
        output_dir=str(output_root / 'shards'),
        num_samples=4,
        shard_size=2,
    )

    shard_files = sorted((output_root / 'shards').glob('shard_*.jsonl.gz'))
    assert stats['num_examples'] == 3
    assert len(shard_files) == 2

    all_examples = []
    for shard_file in shard_files:
        all_examples.extend(list(_load_jsonl_gz(shard_file)))

    assert len(all_examples) == 3

    example = all_examples[0]
    jepa_example = example['jepa']
    symreg_example = example['symreg']
    jepa_tokens = vocab.decode_ids(jepa_example['input_ids'])
    symreg_tokens = vocab.decode_ids(symreg_example['input_ids'])

    assert '[PRED]' in vocab.tokens
    assert jepa_tokens[0] == '<BOS>'
    assert jepa_tokens[-1] == '<EOS>'
    assert jepa_tokens.count('[PRED]') == 1
    pred_index = jepa_tokens.index('[PRED]')
    assert '<SAMPLE>' in jepa_tokens[:pred_index]
    assert '<SAMPLE_END>' in jepa_tokens[:pred_index]
    assert '<Y>' in jepa_tokens[:pred_index]
    assert any(token.startswith('<X') for token in jepa_tokens[:pred_index])
    assert jepa_example['task_mode'] == 'jepa'
    assert jepa_example['pred_position'] == pred_index
    assert len(jepa_example['input_ids']) == len(jepa_example['attention_mask'])
    assert len(jepa_example['input_ids']) == len(jepa_example['labels'])
    assert len(jepa_example['input_ids']) == len(jepa_example['formula_loss_mask'])
    assert len(jepa_example['input_ids']) == len(jepa_example['formula_token_mask'])
    assert sum(jepa_example['formula_token_mask']) >= 1
    assert sum(jepa_example['formula_loss_mask']) >= sum(jepa_example['formula_token_mask'])

    assert symreg_example['task_mode'] == 'symreg'
    assert symreg_tokens[0] == '<BOS>'
    assert symreg_tokens[-1] == '<EOS>'
    assert symreg_tokens.count('<SEP>') == 1
    sep_index = symreg_tokens.index('<SEP>')
    assert '<SAMPLE>' in symreg_tokens[:sep_index]
    assert '<SAMPLE_END>' in symreg_tokens[:sep_index]
    assert '<Y>' in symreg_tokens[:sep_index]
    assert any(token.startswith('<X') for token in symreg_tokens[:sep_index])
    assert len(symreg_example['input_ids']) == len(symreg_example['attention_mask'])
    assert len(symreg_example['input_ids']) == len(symreg_example['labels'])
    assert len(symreg_example['input_ids']) == len(symreg_example['formula_loss_mask'])
    assert len(symreg_example['input_ids']) == len(symreg_example['formula_token_mask'])
    assert symreg_example['separator_position'] == sep_index
    assert sum(symreg_example['formula_token_mask']) >= 1
    assert sum(symreg_example['formula_loss_mask']) >= sum(symreg_example['formula_token_mask'])

    shutil.rmtree(output_root)


def test_build_datasets_constructs_equation_level_splits() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_split_fixture(root)
        config = TokenizerConfig(
            max_variables=4,
            num_samples_per_equation=5,
            int_range=8,
            random_seed=0,
        )
        vocab = _build_test_vocab(config=config)

        train_dataset, val_dataset, test_dataset = build_datasets(
            metadata_path=str(metadata_path),
            data_dir=str(data_dir),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            split_ratio=(0.34, 0.33, 0.33),
        )

        assert all(
            isinstance(dataset, FeynmanDataset)
            for dataset in (train_dataset, val_dataset, test_dataset)
        )
        assert len(train_dataset) == 1
        assert len(val_dataset) == 1
        assert len(test_dataset) == 1
        split_ids = [
            {record.equation_id for record in train_dataset.records},
            {record.equation_id for record in val_dataset.records},
            {record.equation_id for record in test_dataset.records},
        ]
        assert len(split_ids[0] & split_ids[1]) == 0
        assert len(split_ids[0] & split_ids[2]) == 0
        assert len(split_ids[1] & split_ids[2]) == 0
        assert split_ids[0] | split_ids[1] | split_ids[2] == {'eq_train', 'eq_val', 'eq_test'}
    finally:
        shutil.rmtree(root)


def test_build_datasets_rejects_missing_data_directory() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_split_fixture(root)
        shutil.rmtree(data_dir)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5)
        vocab = _build_test_vocab(config=config)

        try:
            build_datasets(
                metadata_path=str(metadata_path),
                data_dir=str(data_dir),
                config=config,
                vocab=vocab,
            )
        except FileNotFoundError as exc:
            assert "data_dir does not exist" in str(exc)
        else:
            raise AssertionError("Expected FileNotFoundError for missing data directory.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_build_datasets_rejects_invalid_split_ratio() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_split_fixture(root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5)
        vocab = _build_test_vocab(config=config)

        try:
            build_datasets(
                metadata_path=str(metadata_path),
                data_dir=str(data_dir),
                config=config,
                vocab=vocab,
                split_ratio=(0.7, 0.3, 0.2),
            )
        except ValueError as exc:
            assert "split_ratio must sum to 1.0" in str(exc)
        else:
            raise AssertionError("Expected ValueError for invalid split_ratio.")
    finally:
        shutil.rmtree(root)


def test_feynman_dataset_returns_jepa_contract() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_split_fixture(root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset, _, _ = build_datasets(
            metadata_path=str(metadata_path),
            data_dir=str(data_dir),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            split_ratio=(0.34, 0.33, 0.33),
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
        shutil.rmtree(root)


def test_feynman_dataset_returns_symreg_contract() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_split_fixture(root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset, _, _ = build_datasets(
            metadata_path=str(metadata_path),
            data_dir=str(data_dir),
            config=config,
            vocab=vocab,
            task_mode='symreg',
            split_ratio=(0.34, 0.33, 0.33),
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
        shutil.rmtree(root)


def test_feynman_dataset_caches_file_index_for_repeated_sampling(monkeypatch) -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_split_fixture(root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset, _, _ = build_datasets(
            metadata_path=str(metadata_path),
            data_dir=str(data_dir),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            split_ratio=(0.34, 0.33, 0.33),
        )

        sample_reader = train_dataset.packer.sample_reader
        original_indexer = sample_reader._index_delimited_file
        calls = []

        def counted_indexer(path: Path, expected_cols: int):
            calls.append((path.name, expected_cols))
            return original_indexer(path=path, expected_cols=expected_cols)

        monkeypatch.setattr(sample_reader, '_index_delimited_file', counted_indexer)

        train_dataset[0]
        train_dataset[0]

        assert len(calls) == 1
        assert calls[0][1] == 2
    finally:
        shutil.rmtree(root)


def test_feynman_dataset_balanced_batching_uses_equal_rows_per_file() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_balanced_fixture(root, num_equations=4, num_rows=12)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8, random_seed=7)
        vocab = _build_test_vocab(config=config)
        records = load_equation_records(str(metadata_path), max_variables=config.max_variables)
        train_dataset = FeynmanDataset(
            dataset_dir=str(data_dir),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            records=records
        )

        train_dataset.configure_balanced_batching(total_rows_per_step=8)

        assert train_dataset.rows_per_file == 2
        assert train_dataset.local_examples_per_step == 4
        assert train_dataset.epoch_steps == 6
        assert len(train_dataset) == 24

        for example_index in range(train_dataset.local_examples_per_step):
            example = train_dataset[example_index]
            tokens = vocab.decode_ids(example['input_ids'])
            assert tokens.count('<SAMPLE>') == 2
            assert tokens.count('<SAMPLE_END>') == 2
    finally:
        shutil.rmtree(root)


def test_feynman_dataset_balanced_batching_rejects_indivisible_total_rows() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_balanced_fixture(root, num_equations=4, num_rows=12)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        records = load_equation_records(str(metadata_path), max_variables=config.max_variables)
        train_dataset = FeynmanDataset(
            dataset_dir=str(data_dir),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            records=records
        )

        try:
            train_dataset.configure_balanced_batching(total_rows_per_step=10)
        except ValueError as exc:
            assert 'divisible by the number of train files' in str(exc)
        else:
            raise AssertionError('Expected ValueError for non-divisible total_rows_per_step.')
    finally:
        shutil.rmtree(root)


def test_feynman_dataset_balanced_batching_avoids_within_epoch_repetition() -> None:
    root = _make_test_root()
    try:
        metadata_path, data_dir = _write_balanced_fixture(root, num_equations=4, num_rows=12)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8, random_seed=3)
        vocab = _build_test_vocab(config=config)
        records = load_equation_records(str(metadata_path), max_variables=config.max_variables)
        train_dataset = FeynmanDataset(
            dataset_dir=str(data_dir),
            metadata_path=str(metadata_path),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            records=records
        )

        train_dataset.configure_balanced_batching(total_rows_per_step=8)
        for record_index, chunk_matrix in enumerate(train_dataset._epoch_row_references):
            flattened_references = chunk_matrix.reshape(-1).tolist()
            assert len(flattened_references) == len(set(flattened_references))
            assert len(flattened_references) == train_dataset.epoch_steps * train_dataset.rows_per_file

            resolved_path = train_dataset.sample_reader.resolve_data_file(train_dataset.records[record_index])
            assert resolved_path.exists()
    finally:
        shutil.rmtree(root)


def test_split_records_preserves_expected_ratio_for_100_equations() -> None:
    train_records, val_records, test_records = _split_records(
        records=list(range(100)),
        split_ratio=(0.8, 0.1, 0.1),
        seed=0
    )

    assert len(train_records) == 80
    assert len(val_records) == 10
    assert len(test_records) == 10


def test_split_records_still_keeps_one_equation_per_split_when_small() -> None:
    train_records, val_records, test_records = _split_records(
        records=list(range(4)),
        split_ratio=(0.8, 0.1, 0.1),
        seed=0
    )

    assert len(train_records) == 2
    assert len(val_records) == 1
    assert len(test_records) == 1
