import argparse
import json
from pathlib import Path

from src.configs import TokenizerConfig
from src.utils.data import (
    DatasetPacker,
    ExpressionTokenizer,
    FloatTokenizer,
    SampleTableReader,
    Vocab,
    audit_formulas,
    load_equation_records,
    save_reproducibility_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tokenize AI Feynman samples and pack dataset shards.")
    parser.add_argument('--csv', required=True, help="Path to FeynmanEquations.csv")
    parser.add_argument('--data-root', required=True, help="Root directory for per-equation sample tables")
    parser.add_argument('--logs', default='logs', help="Directory containing vocab.json and output stats")
    parser.add_argument('--num-samples', type=int, default=None, help="Samples per equation")
    parser.add_argument('--seed', type=int, default=None, help="Random seed override")
    parser.add_argument('--output-dir', default='data/shards', help="Shard output directory")
    parser.add_argument('--output-format', choices=('jsonl_gz', 'pt'), default=None, help="Shard format")
    parser.add_argument('--max-equations', type=int, default=None, help="Optional cap for quicker runs")
    parser.add_argument('--shard-size', type=int, default=None, help="Examples per shard")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logs_dir = Path(args.logs)
    config_path = logs_dir / 'tokenizer_config.json'
    if config_path.exists():
        config = TokenizerConfig.load_json(str(config_path))
    else:
        config = TokenizerConfig()

    if args.num_samples is not None:
        config.num_samples_per_equation = args.num_samples
    if args.seed is not None:
        config.random_seed = args.seed
    if args.output_format is not None:
        config.output_format = args.output_format
    if args.shard_size is not None:
        config.shard_size = args.shard_size

    vocab_path = logs_dir / 'vocab.json'
    if not vocab_path.exists():
        raise FileNotFoundError(f"vocab.json not found at {vocab_path}. Run scripts/build_vocab.py first.")
    
    vocab = Vocab.load(str(vocab_path))

    records = load_equation_records(args.csv, max_variables=config.max_variables)
    expression_tokenizer = ExpressionTokenizer(config=config, vocab=vocab)
    float_tokenizer = FloatTokenizer(config=config)
    sample_reader = SampleTableReader(data_root=args.data_root)
    packer = DatasetPacker(
        config=config,
        vocab=vocab,
        expression_tokenizer=expression_tokenizer,
        float_tokenizer=float_tokenizer,
        sample_reader=sample_reader,
    )

    stats = packer.pack_records(
        records=records,
        output_dir=args.output_dir,
        num_samples=config.num_samples_per_equation,
        shard_size=config.shard_size,
        seed=config.random_seed,
        max_equations=args.max_equations,
    )

    stats_path = logs_dir / 'dataset_pack_stats.json'
    logs_dir.mkdir(parents=True, exist_ok=True)
    with stats_path.open('w', encoding='utf-8') as handle:
        json.dump(stats, handle, indent=4, sort_keys=True)

    audit_path = logs_dir / 'formula_audit_report.json'
    if audit_path.exists():
        with audit_path.open('r', encoding='utf-8') as handle:
            audit_report = json.load(handle)
    else:
        audit_report = audit_formulas(records=records, tokenizer=expression_tokenizer, fail_on_error=True)
        with audit_path.open('w', encoding='utf-8') as handle:
            json.dump(audit_report, handle, indent=4, sort_keys=True)

    save_reproducibility_artifacts(
        config=config,
        logs_dir=str(logs_dir),
        formula_audit_report=audit_report,
        extra={'pack_stats': stats, 'output_dir': args.output_dir},
    )

    print(f"Wrote shards to: {Path(args.output_dir)}")
    print(f"Wrote stats to: {stats_path}")
    print(f"Packed examples: {stats['num_examples']}")
    print(f"Number of shards: {stats['num_shards']}")


if __name__ == '__main__':
    main()
