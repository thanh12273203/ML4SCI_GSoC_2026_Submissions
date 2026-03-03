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
    encoder_tokens = vocab.decode_ids(example['encoder_input_ids'])
    decoder_input_tokens = vocab.decode_ids(example['decoder_input_ids'])
    decoder_target_tokens = vocab.decode_ids(example['decoder_target_ids'])

    assert encoder_tokens[0] == '<BOS>'
    assert encoder_tokens[-1] == '<EOS>'
    assert '<SAMPLE>' in encoder_tokens
    assert '<SAMPLE_END>' in encoder_tokens
    assert '<Y>' in encoder_tokens
    assert any(token.startswith('<X') for token in encoder_tokens)

    assert decoder_input_tokens[0] == '<BOS>'
    assert decoder_target_tokens[-1] == '<EOS>'
    assert len(decoder_input_tokens) == len(decoder_target_tokens)
    assert example['decoder_input_ids'][1:] == example['decoder_target_ids'][:-1]

    shutil.rmtree(output_root)
