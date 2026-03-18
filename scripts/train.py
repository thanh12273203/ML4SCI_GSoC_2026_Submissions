import argparse
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Sequence

import torch
import torch.multiprocessing as mp
import yaml

from src.configs import TokenizerConfig, TrainConfig, TransformerConfig
from src.engine import LLMTrainer
from src.models import LLMJEPATransformer
from src.utils import cleanup_ddp, set_seed, setup_ddp
from src.utils.data import (
    ExpressionTokenizer,
    Vocab,
    audit_formulas,
    build_datasets,
    compute_int_range_from_report,
    load_equation_records
)
from src.utils.viz import (
    plot_eval_metrics,
    plot_generation_length_comparison,
    plot_jepa_history,
    plot_symreg_history
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train the causal transformer from a YAML config.')
    parser.add_argument('--seed', type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument('--config-path', type=str, default='./configs/JEPA_pretraining.yaml', help="Path to YAML config.")
    parser.add_argument('--checkpoint-path', type=str, default=None, help="Optional checkpoint to resume trainer state.")
    parser.add_argument('--metadata-path', type=str, default=None, help="Optional override for the equation metadata path.")
    parser.add_argument('--data-root', type=str, default=None, help="Optional override for the raw equation-file directory.")
    return parser.parse_args()


def _load_yaml_config(path: str) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")

    with config_path.open('r', encoding='utf-8') as handle:
        payload = yaml.safe_load(handle)

    if not isinstance(payload, dict):
        raise ValueError("Top-level YAML content must be a mapping.")

    for required_key in ('model', 'data', 'train'):
        if required_key not in payload:
            raise ValueError(f"Missing '{required_key}' section in config: {config_path}")

    return payload


def _load_tokenizer_config(data_config: Dict[str, Any], seed: int) -> TokenizerConfig:
    tokenizer_path = data_config.get('tokenizer_config_path')
    if tokenizer_path:
        resolved_path = Path(tokenizer_path)
        if resolved_path.exists():
            tokenizer_config = TokenizerConfig.load_json(str(resolved_path))
        else:
            tokenizer_config = TokenizerConfig()
    else:
        tokenizer_config = TokenizerConfig()

    tokenizer_overrides = data_config.get('tokenizer', {})
    if tokenizer_overrides:
        merged_config = tokenizer_config.to_dict()
        merged_config.update(tokenizer_overrides)
        tokenizer_config = TokenizerConfig.from_dict(merged_config)

    num_samples = data_config.get('num_samples')
    if num_samples is not None:
        tokenizer_config.num_samples_per_equation = int(num_samples)

    tokenizer_config.random_seed = int(seed)
    return tokenizer_config


def _load_or_build_vocab(
    vocab_path: str,
    tokenizer_config: TokenizerConfig,
    metadata_path: str
) -> Vocab:
    resolved_vocab_path = Path(vocab_path)
    if resolved_vocab_path.exists():
        return Vocab.load(str(resolved_vocab_path))

    records = load_equation_records(metadata_path, max_variables=tokenizer_config.max_variables)
    tokenizer = ExpressionTokenizer(config=tokenizer_config, vocab=None)
    formula_report = audit_formulas(records=records, tokenizer=tokenizer, fail_on_error=True)
    int_range = compute_int_range_from_report(formula_report, tokenizer_config.int_range)
    vocab = Vocab.from_config(tokenizer_config, int_range=int_range)
    vocab.save(str(resolved_vocab_path), metadata={'built_by': 'scripts/train.py'})
    return vocab


def _build_model_config(
    model_config_dict: Dict[str, Any],
    task_mode: str,
    vocab: Vocab
) -> TransformerConfig:
    resolved_model_config = dict(model_config_dict)
    resolved_model_config.update(
        {
            'vocab_size': vocab.size,
            'pad_token_id': vocab.token_to_id('<PAD>'),
            'pred_token_id': vocab.token_to_id('[PRED]'),
            'task_mode': task_mode
        }
    )
    return TransformerConfig.from_dict(resolved_model_config)


def _build_train_config(train_config_dict: Dict[str, Any]) -> TrainConfig:
    valid_keys = {field.name for field in fields(TrainConfig)}
    filtered_config = {
        key: value
        for key, value in train_config_dict.items()
        if key in valid_keys
    }
    return TrainConfig.from_dict(filtered_config)


def _plot_training_outputs(
    trainer: LLMTrainer,
    history: Dict[str, Sequence[float]],
    task_mode: str,
    eval_metrics: Dict[str, float] = None,
    eval_targets: Sequence[Sequence[int]] = None,
    eval_predictions: Sequence[Sequence[int]] = None,
    save_fig: bool = False
) -> None:
    history_path = str(Path(trainer.outputs_dir) / f'{trainer.run_name}_history.png') if save_fig else None
    if task_mode == 'jepa':
        plot_jepa_history(history, save_fig=history_path)
    else:
        plot_symreg_history(history, save_fig=history_path)

    if eval_metrics is not None:
        metrics_path = str(Path(trainer.outputs_dir) / f'{trainer.run_name}_eval_metrics.png') if save_fig else None
        plot_eval_metrics(eval_metrics, save_fig=metrics_path)

    if task_mode == 'symreg' and eval_targets is not None and eval_predictions is not None:
        length_path = str(Path(trainer.outputs_dir) / f'{trainer.run_name}_generation_lengths.png') if save_fig else None
        plot_generation_length_comparison(eval_targets, eval_predictions, save_fig=length_path)


def main(
    rank: int,
    world_size: int,
    seed: int,
    config_path: str,
    checkpoint_path: str = None,
    metadata_path: str = None,
    data_root: str = None
) -> None:
    set_seed(seed)
    if world_size > 1:
        setup_ddp(rank, world_size)

    try:
        config = _load_yaml_config(config_path)
        model_section = dict(config['model'])
        data_section = dict(config['data'])
        train_section = dict(config['train'])

        if metadata_path is not None:
            data_section['metadata_path'] = metadata_path
        if data_root is not None:
            data_section['data_root'] = data_root
        if checkpoint_path is not None:
            train_section['checkpoint_path'] = checkpoint_path

        task_mode = train_section.get('task_mode', 'jepa')
        tokenizer_config = _load_tokenizer_config(data_config=data_section, seed=seed)
        vocab = _load_or_build_vocab(
            vocab_path=str(data_section.get('vocab_path', 'logs/vocab.json')),
            tokenizer_config=tokenizer_config,
            metadata_path=str(data_section['metadata_path'])
        )
        model_config = _build_model_config(
            model_config_dict=model_section,
            task_mode=task_mode,
            vocab=vocab
        )
        train_config = _build_train_config(train_section)
        device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')

        train_dataset, val_dataset, test_dataset = build_datasets(
            metadata_path=str(data_section['metadata_path']),
            data_dir=str(data_section['data_root']),
            config=tokenizer_config,
            vocab=vocab,
            task_mode=task_mode,
            num_samples=data_section.get('num_samples'),
            split_ratio=tuple(data_section.get('split_ratio', (0.8, 0.1, 0.1)))
        )

        model = LLMJEPATransformer(config=model_config).to(device)
        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode=task_mode,
            device=device,
            config=train_config
        )

        resolved_checkpoint_path = train_section.get('checkpoint_path')
        if resolved_checkpoint_path is not None and Path(resolved_checkpoint_path).exists():
            trainer.load_checkpoint(str(resolved_checkpoint_path))

        history, _ = trainer.train()
        eval_metrics = None
        eval_targets = None
        eval_predictions = None

        if rank == 0:
            _plot_training_outputs(
                trainer=trainer,
                history=history,
                task_mode=task_mode,
                eval_metrics=eval_metrics,
                eval_targets=eval_targets,
                eval_predictions=eval_predictions,
                save_fig=bool(train_config.save_fig)
            )
    finally:
        cleanup_ddp()


if __name__ == '__main__':
    args = parse_args()
    world_size = torch.cuda.device_count()
    if world_size > 1:
        mp.spawn(
            main,
            args=(
                world_size,
                args.seed,
                args.config_path,
                args.checkpoint_path,
                args.metadata_path,
                args.data_root
            ),
            nprocs=world_size
        )
    else:
        main(
            rank=0,
            world_size=1,
            seed=args.seed,
            config_path=args.config_path,
            checkpoint_path=args.checkpoint_path,
            metadata_path=args.metadata_path,
            data_root=args.data_root
        )
