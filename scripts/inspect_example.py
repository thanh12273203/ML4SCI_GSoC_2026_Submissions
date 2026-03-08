import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.utils.data  import Vocab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a packed dataset example by equation_id.")
    parser.add_argument('--logs', required=True, help="Logs directory containing vocab.json")
    parser.add_argument('--equation-id', required=True, help="Equation ID to inspect")
    parser.add_argument('--shards-dir', default=None, help="Optional shard directory override")
    parser.add_argument('--preview-tokens', type=int, default=80, help="How many tokens to preview")

    return parser.parse_args()


def _iter_examples_from_jsonl_gz(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _iter_examples_from_pt(path: Path) -> Iterable[Dict[str, Any]]:
    import torch

    payload = torch.load(path, map_location='cpu')
    for item in payload:
        yield item


def _load_example(shards_dir: Path, equation_id: str) -> Optional[Dict[str, Any]]:
    for shard_path in sorted(shards_dir.glob('shard_*')):
        if shard_path.suffix == '.gz':
            iterator = _iter_examples_from_jsonl_gz(shard_path)
        elif shard_path.suffix == '.pt':
            iterator = _iter_examples_from_pt(shard_path)
        else:
            continue

        for example in iterator:
            if str(example.get('equation_id')) == equation_id:
                return example
            
    return None


def _preview(tokens: List[str], limit: int) -> str:
    if len(tokens) <= limit:
        return ' '.join(tokens)
    
    return ' '.join(tokens[:limit]) + ' ...'


def main() -> None:
    args = parse_args()
    logs_dir = Path(args.logs)
    vocab = Vocab.load(str(logs_dir / 'vocab.json'))

    candidate_shard_dirs = []
    if args.shards_dir:
        candidate_shard_dirs.append(Path(args.shards_dir))

    candidate_shard_dirs.extend([logs_dir / 'shards', Path('data/shards')])

    shards_dir = None
    for candidate in candidate_shard_dirs:
        if candidate.exists():
            shards_dir = candidate
            break

    if shards_dir is None:
        raise FileNotFoundError(f"No shard directory found in: {[str(p) for p in candidate_shard_dirs]}")

    example = _load_example(shards_dir, args.equation_id)
    if example is None:
        raise ValueError(f"Equation id {args.equation_id} not found in shards at {shards_dir}")

    encoder_tokens = vocab.decode_ids(example['encoder_input_ids'])
    decoder_input_tokens = vocab.decode_ids(example['decoder_input_ids'])
    decoder_target_tokens = vocab.decode_ids(example['decoder_target_ids'])

    print(f"Equation ID: {example['equation_id']}")
    print(f"Num variables: {example['num_variables']}")
    print(f"Shard dir: {shards_dir}")
    print(f"Encoder length: {len(encoder_tokens)}")
    print(f"Decoder input length: {len(decoder_input_tokens)}")
    print(f"Decoder target length: {len(decoder_target_tokens)}")
    print(f"Variable map: {json.dumps(example['variable_name_map'], indent=4, sort_keys=True)}")
    print("Scaling:")
    print(json.dumps(example['scaling'], indent=4, sort_keys=True))
    print("Encoder preview:")
    print(_preview(encoder_tokens, args.preview_tokens))
    print("Decoder input preview:")
    print(_preview(decoder_input_tokens, args.preview_tokens))
    print("Decoder target preview:")
    print(_preview(decoder_target_tokens, args.preview_tokens))


if __name__ == '__main__':
    main()
