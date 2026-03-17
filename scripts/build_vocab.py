import argparse
import json
from pathlib import Path

from src.configs import TokenizerConfig
from src.utils.data import (
    ExpressionTokenizer,
    Vocab,
    audit_formulas,
    compute_int_range_from_report,
    load_equation_records,
    save_reproducibility_artifacts,
    summarize_metadata_schema
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build tokenizer vocabulary from AI Feynman metadata.")
    parser.add_argument('--metadata-path', required=True, help="Path to the metadata workbook.")
    parser.add_argument('--logs', default='logs', help="Output directory for artifacts")
    parser.add_argument('--config', default=None, help="Optional tokenizer config JSON path")
    parser.add_argument('--max-variables', type=int, default=None, help="Override max variables")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logs_dir = Path(args.logs)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if args.config:
        config = TokenizerConfig.load_json(args.config)
    else:
        config = TokenizerConfig()
    if args.max_variables is not None:
        config.max_variables = args.max_variables

    records = load_equation_records(args.metadata_path, max_variables=config.max_variables)
    schema_summary = summarize_metadata_schema(args.metadata_path, max_variables=config.max_variables)

    expr_tokenizer = ExpressionTokenizer(config=config, vocab=None)
    audit_report = audit_formulas(records=records, tokenizer=expr_tokenizer, fail_on_error=True)

    effective_int_range = compute_int_range_from_report(audit_report, config.int_range)
    config.int_range = effective_int_range
    vocab = Vocab.from_config(config=config, int_range=effective_int_range)

    vocab_metadata = {
        'metadata_path': str(Path(args.metadata_path)),
        'num_records': len(records),
        'effective_int_range': effective_int_range,
        'max_variables': config.max_variables,
    }
    vocab.save(str(logs_dir / 'vocab.json'), metadata=vocab_metadata)

    with (logs_dir / 'metadata_schema_summary.json').open('w', encoding='utf-8') as handle:
        json.dump(schema_summary, handle, indent=4, sort_keys=True)

    save_reproducibility_artifacts(
        config=config,
        logs_dir=str(logs_dir),
        formula_audit_report=audit_report,
        extra={'vocab_size': vocab.size, 'schema_summary': schema_summary},
    )

    print(f"Wrote vocab to: {logs_dir / 'vocab.json'}")
    print(f'Vocab size: {vocab.size}')
    print(f'Auto-selected integer range: +/-{effective_int_range}')
    print(f"Wrote audit report to: {logs_dir / 'formula_audit_report.json'}")


if __name__ == '__main__':
    main()
