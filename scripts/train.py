import argparse
from pathlib import Path
from typing import Dict, Sequence

import torch
import torch.multiprocessing as mp

from src.engine import LLMTrainer
from src.models import LLMJEPATransformer
from src.utils import (
    build_model_config,
    build_train_config,
    cleanup_ddp,
    load_or_build_vocab,
    load_tokenizer_config,
    load_yaml_config,
    set_seed,
    setup_ddp
)
from src.utils.data import FeynmanDataset, materialize_row_splits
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
    parser.add_argument('--split-root', type=str, default=None, help="Optional override for the row-split root directory.")
    return parser.parse_args()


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
    data_root: str = None,
    split_root: str = None
) -> None:
    set_seed(seed)
    if world_size > 1:
        setup_ddp(rank, world_size)

    try:
        config = load_yaml_config(config_path)
        model_section = dict(config['model'])
        data_section = dict(config['data'])
        train_section = dict(config['train'])

        if metadata_path is not None:
            data_section['metadata_path'] = metadata_path
        if data_root is not None:
            data_section['data_root'] = data_root
        if split_root is not None:
            data_section['split_root'] = split_root
        if checkpoint_path is not None:
            train_section['checkpoint_path'] = checkpoint_path

        task_mode = train_section.get('task_mode', 'jepa')
        tokenizer_config = load_tokenizer_config(data_config=data_section, seed=seed)
        vocab = load_or_build_vocab(
            vocab_path=str(data_section.get('vocab_path', 'logs/vocab.json')),
            tokenizer_config=tokenizer_config,
            metadata_path=str(data_section['metadata_path']),
            built_by='scripts/train.py'
        )
        model_config = build_model_config(
            model_config_dict=model_section,
            task_mode=task_mode,
            vocab=vocab
        )
        train_config = build_train_config(train_section)
        device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')
        resolved_data_root = str(data_section['data_root'])
        resolved_split_root = Path(
            data_section.get(
                'split_root',
                Path(resolved_data_root).parent / f'{Path(resolved_data_root).name}_splits'
            )
        )
        materialize_row_splits(
            metadata_path=str(data_section['metadata_path']),
            source_data_dir=resolved_data_root,
            output_root_dir=str(resolved_split_root),
            split_ratio=tuple(data_section.get('split_ratio', (0.8, 0.1, 0.1))),
            seed=tokenizer_config.random_seed,
            max_variables=tokenizer_config.max_variables,
            overwrite=bool(data_section.get('overwrite_splits', False))
        )
        train_dataset = FeynmanDataset(
            dataset_dir=str(resolved_split_root / 'train'),
            metadata_path=str(data_section['metadata_path']),
            config=tokenizer_config,
            vocab=vocab,
            task_mode=task_mode,
            num_samples=data_section.get('num_samples'),
        )
        val_dataset = FeynmanDataset(
            dataset_dir=str(resolved_split_root / 'val'),
            metadata_path=str(data_section['metadata_path']),
            config=tokenizer_config,
            vocab=vocab,
            task_mode=task_mode,
            num_samples=data_section.get('num_samples'),
        )
        test_dataset = FeynmanDataset(
            dataset_dir=str(resolved_split_root / 'test'),
            metadata_path=str(data_section['metadata_path']),
            config=tokenizer_config,
            vocab=vocab,
            task_mode=task_mode,
            num_samples=data_section.get('num_samples'),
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
                args.data_root,
                args.split_root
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
            data_root=args.data_root,
            split_root=args.split_root
        )
