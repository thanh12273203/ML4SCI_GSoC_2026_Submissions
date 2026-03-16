import csv
import gzip
import json
import shutil
import uuid
from pathlib import Path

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


CSV_PATH = Path('data/FeynmanEquations.csv')
DATA_ROOT = Path('data/Feynman_with_units')


def _load_jsonl_gz(path: Path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _write_split_fixture(root: Path) -> Path:
    split_dirs = {
        'train': root / 'train',
        'val': root / 'val',
        'test': root / 'test',
    }
    for split_dir in split_dirs.values():
        split_dir.mkdir(parents=True, exist_ok=True)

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

    csv_path = root / 'equations.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        split_name = row['equation_id'].split('_', 1)[1]
        data_path = split_dirs[split_name] / row['data_file_id']
        with data_path.open('w', encoding='utf-8') as handle:
            for value in range(24):
                x_value = float(value) / 4.0
                y_value = x_value + 1.0
                handle.write(f'{x_value:.3f} {y_value:.3f}\n')

    return csv_path


def _build_test_vocab(config: TokenizerConfig) -> Vocab:
    return Vocab.from_config(config=config, int_range=config.int_range)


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
    records = load_equation_records(str(CSV_PATH), max_variables=config.max_variables)[:3]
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
        seed=123,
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
        csv_path = _write_split_fixture(root)
        config = TokenizerConfig(
            max_variables=4,
            num_samples_per_equation=5,
            int_range=8,
        )
        vocab = _build_test_vocab(config=config)

        train_dataset, val_dataset, test_dataset = build_datasets(
            csv_path=str(csv_path),
            train_data_root=str(root / 'train'),
            val_data_root=str(root / 'val'),
            test_data_root=str(root / 'test'),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            examples_per_equation=2,
        )

        assert all(
            isinstance(dataset, FeynmanDataset)
            for dataset in (train_dataset, val_dataset, test_dataset)
        )
        assert len(train_dataset) == 2
        assert len(val_dataset) == 2
        assert len(test_dataset) == 2
        assert {record.equation_id for record in train_dataset.records} == {'eq_train'}
        assert {record.equation_id for record in val_dataset.records} == {'eq_val'}
        assert {record.equation_id for record in test_dataset.records} == {'eq_test'}
    finally:
        shutil.rmtree(root)


def test_build_datasets_rejects_missing_split_directory() -> None:
    root = _make_test_root()
    try:
        csv_path = _write_split_fixture(root)
        shutil.rmtree(root / 'test')
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5)
        vocab = _build_test_vocab(config=config)

        try:
            build_datasets(
                csv_path=str(csv_path),
                train_data_root=str(root / 'train'),
                val_data_root=str(root / 'val'),
                test_data_root=str(root / 'test'),
                config=config,
                vocab=vocab,
            )
        except FileNotFoundError as exc:
            assert 'test split directory does not exist' in str(exc)
        else:
            raise AssertionError('Expected FileNotFoundError for missing test split directory.')
    finally:
        shutil.rmtree(root)


def test_build_datasets_rejects_equation_overlap_across_splits() -> None:
    root = _make_test_root()
    try:
        csv_path = _write_split_fixture(root)
        shutil.copy(
            root / 'train' / 'eq_train.txt',
            root / 'val' / 'eq_train.txt',
        )
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5)
        vocab = _build_test_vocab(config=config)

        try:
            build_datasets(
                csv_path=str(csv_path),
                train_data_root=str(root / 'train'),
                val_data_root=str(root / 'val'),
                test_data_root=str(root / 'test'),
                config=config,
                vocab=vocab,
            )
        except ValueError as exc:
            assert 'split overlap detected' in str(exc)
        else:
            raise AssertionError('Expected ValueError for overlapping equation-level splits.')
    finally:
        shutil.rmtree(root)


def test_feynman_dataset_returns_jepa_contract() -> None:
    root = _make_test_root()
    try:
        csv_path = _write_split_fixture(root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset, _, _ = build_datasets(
            csv_path=str(csv_path),
            train_data_root=str(root / 'train'),
            val_data_root=str(root / 'val'),
            test_data_root=str(root / 'test'),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            examples_per_equation=2,
        )

        example = train_dataset[0]
        tokens = vocab.decode_ids(example['input_ids'])
        pred_index = tokens.index('[PRED]')

        assert example['task_mode'] == 'jepa'
        assert example['pred_position'] == pred_index
        assert example['equation_id'] == 'eq_train'
        assert example['example_index'] == 0
        assert tokens[0] == '<BOS>'
        assert tokens[-1] == '<EOS>'
        assert '<SAMPLE>' in tokens[:pred_index]
    finally:
        shutil.rmtree(root)


def test_feynman_dataset_returns_symreg_contract() -> None:
    root = _make_test_root()
    try:
        csv_path = _write_split_fixture(root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset, _, _ = build_datasets(
            csv_path=str(csv_path),
            train_data_root=str(root / 'train'),
            val_data_root=str(root / 'val'),
            test_data_root=str(root / 'test'),
            config=config,
            vocab=vocab,
            task_mode='symreg',
            examples_per_equation=2,
        )

        example = train_dataset[1]
        tokens = vocab.decode_ids(example['input_ids'])
        sep_index = tokens.index('<SEP>')

        assert example['task_mode'] == 'symreg'
        assert example['separator_position'] == sep_index
        assert example['equation_id'] == 'eq_train'
        assert example['example_index'] == 1
        assert tokens[0] == '<BOS>'
        assert tokens[-1] == '<EOS>'
        assert '<SAMPLE>' in tokens[:sep_index]
    finally:
        shutil.rmtree(root)


def test_feynman_dataset_caches_file_index_for_repeated_sampling(monkeypatch) -> None:
    root = _make_test_root()
    try:
        csv_path = _write_split_fixture(root)
        config = TokenizerConfig(max_variables=4, num_samples_per_equation=5, int_range=8)
        vocab = _build_test_vocab(config=config)
        train_dataset, _, _ = build_datasets(
            csv_path=str(csv_path),
            train_data_root=str(root / 'train'),
            val_data_root=str(root / 'val'),
            test_data_root=str(root / 'test'),
            config=config,
            vocab=vocab,
            task_mode='jepa',
            examples_per_equation=2,
        )

        sample_reader = train_dataset.packer.sample_reader
        original_indexer = sample_reader._index_delimited_file
        calls = []

        def counted_indexer(path: Path, expected_cols: int):
            calls.append((path.name, expected_cols))
            return original_indexer(path=path, expected_cols=expected_cols)

        monkeypatch.setattr(sample_reader, '_index_delimited_file', counted_indexer)

        train_dataset[0]
        train_dataset[1]

        assert calls == [('eq_train.txt', 2)]
    finally:
        shutil.rmtree(root)
