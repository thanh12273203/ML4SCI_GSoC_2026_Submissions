import argparse
import json
from pathlib import Path

from src.configs import TokenizerConfig
from src.utils.data import ExpressionTokenizer, audit_formulas, load_equation_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit AI Feynman formulas for tokenizer compatibility.")
    parser.add_argument('--metadata-path', required=True, help="Path to the metadata workbook or CSV.")
    parser.add_argument('--output', default='logs/formula_audit_report.json', help="Output JSON report path")
    parser.add_argument('--max-variables', type=int, default=10, help="Maximum variable count")
    
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TokenizerConfig(max_variables=args.max_variables)
    records = load_equation_records(args.metadata_path, max_variables=config.max_variables)
    tokenizer = ExpressionTokenizer(config=config, vocab=None)
    report = audit_formulas(records=records, tokenizer=tokenizer, fail_on_error=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=4, sort_keys=True)

    print(f"Wrote formula audit report to: {output_path}")
    print(f"Functions: {', '.join(report['functions'])}")
    print(f"Integer range: {report['integers']}")


if __name__ == '__main__':
    main()
