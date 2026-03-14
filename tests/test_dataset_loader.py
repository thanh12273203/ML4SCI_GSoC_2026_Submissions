import gzip
import json
import shutil
from pathlib import Path

from src.configs import TokenizerConfig
from src.utils.data import (
    DatasetPacker,
    ExpressionTokenizer,
    FloatTokenizer,
    SampleTableReader,
    Vocab,
    load_equation_records
)


CSV_PATH = Path('data/FeynmanEquations.csv')
DATA_ROOT = Path('data/Feynman_with_units')


def _load_jsonl_gz(path: Path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def test_dataset_packer_subset_builds_valid_sequences():
    config = TokenizerConfig(
        max_variables=10,
        num_samples_per_equation=4,
        int_range=64,
        output_format='jsonl_gz',
        shard_size=2,
    )
    records = load_equation_records(str(CSV_PATH), max_variables=config.max_variables)[:3]
    vocab = Vocab.from_config(config=config, int_range=config.int_range)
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
