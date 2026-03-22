import argparse
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import sympy as sp
import torch
import torch.multiprocessing as mp

from src.configs import TokenizerConfig, TrainConfig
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
from src.utils.data import (
    ExpressionTokenizer,
    FeynmanDataset,
    Vocab,
    materialize_row_splits,
)
from src.utils.viz import plot_eval_metrics, plot_generation_length_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate the causal transformer from a YAML config.')
    parser.add_argument('--seed', type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument('--config-path', type=str, default='./configs/JEPA_pretraining.yaml', help="Path to YAML config.")
    parser.add_argument('--model-path', type=str, required=True, help="Path to a trainer checkpoint or best-model weights file.")
    parser.add_argument('--task-mode', choices=('jepa', 'symreg'), default=None, help="Optional evaluation-mode override.")
    parser.add_argument('--metadata-path', type=str, default=None, help="Optional override for the equation metadata workbook path.")
    parser.add_argument('--data-root', type=str, default=None, help="Optional override for the raw equation-file directory.")
    parser.add_argument('--split-root', type=str, default=None, help="Optional override for the row-split root directory.")
    return parser.parse_args()


def _build_trainer(
    model_section: Dict[str, Any],
    data_section: Dict[str, Any],
    tokenizer_config: TokenizerConfig,
    vocab: Vocab,
    train_config: TrainConfig,
    task_mode: str,
    device: torch.device
) -> Tuple[LLMTrainer, Any]:
    model_config = build_model_config(
        model_config_dict=model_section,
        task_mode=task_mode,
        vocab=vocab
    )
    split_root = Path(str(data_section['split_root']))
    train_dataset = FeynmanDataset(
        dataset_dir=str(split_root / 'train'),
        metadata_path=str(data_section['metadata_path']),
        config=tokenizer_config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=data_section.get('num_samples'),
    )
    val_dataset = FeynmanDataset(
        dataset_dir=str(split_root / 'val'),
        metadata_path=str(data_section['metadata_path']),
        config=tokenizer_config,
        vocab=vocab,
        task_mode=task_mode,
        num_samples=data_section.get('num_samples'),
    )
    test_dataset = FeynmanDataset(
        dataset_dir=str(split_root / 'test'),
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
    return trainer, test_dataset


def _decode_formula_sequence(
    token_ids: Sequence[int],
    vocab: Vocab,
    expression_tokenizer: ExpressionTokenizer,
    variable_names: Sequence[str]
) -> str:
    formula_tokens = vocab.decode_sequence(
        ids=token_ids,
        stop_tokens=('<EOS>',),
        skip_tokens=('<PAD>',),
        include_stop_token=True
    )
    try:
        expression = expression_tokenizer.decode_to_sympy(formula_tokens)
        variable_mapping = {
            sp.Symbol(f'X{index}'): sp.Symbol(variable_name)
            for index, variable_name in enumerate(variable_names, start=1)
        }
        expression = expression.xreplace(variable_mapping)
        return sp.sstr(expression)
    except Exception:
        return '<invalid generated expression>'


def _load_model_weights(trainer: LLMTrainer, model_path: str) -> None:
    checkpoint = torch.load(model_path, map_location=trainer.device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        trainer.load_checkpoint(model_path)
        return

    trainer.load_best_model(model_path)


def _plot_evaluation_outputs(
    trainer: LLMTrainer,
    metrics: Dict[str, float],
    targets: Sequence[Sequence[int]],
    predictions: Sequence[Sequence[int]],
    task_mode: str,
    save_fig: bool
) -> None:
    metrics_path = str(Path(trainer.outputs_dir) / f'{trainer.run_name}_eval_metrics.png') if save_fig else None
    plot_eval_metrics(metrics, save_fig=metrics_path)

    if task_mode == 'symreg':
        length_path = str(Path(trainer.outputs_dir) / f'{trainer.run_name}_generation_lengths.png') if save_fig else None
        plot_generation_length_comparison(targets, predictions, save_fig=length_path)


def _print_symreg_predictions(
    test_records: Sequence[Any],
    targets: Sequence[Sequence[int]],
    predictions: Sequence[Sequence[int]],
    vocab: Vocab,
    expression_tokenizer: ExpressionTokenizer
) -> None:
    for index, (record, target_ids, prediction_ids) in enumerate(zip(test_records, targets, predictions), start=1):
        target_formula = _decode_formula_sequence(
            target_ids,
            vocab=vocab,
            expression_tokenizer=expression_tokenizer,
            variable_names=record.variable_names
        )
        predicted_formula = _decode_formula_sequence(
            prediction_ids,
            vocab=vocab,
            expression_tokenizer=expression_tokenizer,
            variable_names=record.variable_names
        )
        print(f'[{index}] {record.equation_id}')
        print(f'  true_formula: {record.formula_str}')
        print(f'  target_formula_decoded: {target_formula}')
        print(f'  generated_formula: {predicted_formula}')


def _run_generation_evaluation(
    model_section: Dict[str, Any],
    data_section: Dict[str, Any],
    tokenizer_config: TokenizerConfig,
    vocab: Vocab,
    train_config: TrainConfig,
    device: torch.device,
    model_path: str
) -> Tuple[LLMTrainer, Any, Dict[str, float], Sequence[Sequence[int]], Sequence[Sequence[int]]]:
    generation_trainer, generation_test_dataset = _build_trainer(
        model_section=model_section,
        data_section=data_section,
        tokenizer_config=tokenizer_config,
        vocab=vocab,
        train_config=train_config,
        task_mode='symreg',
        device=device
    )
    _load_model_weights(trainer=generation_trainer, model_path=model_path)
    generation_metrics, generation_targets, generation_predictions = generation_trainer.evaluate()
    return (
        generation_trainer,
        generation_test_dataset,
        generation_metrics,
        generation_targets,
        generation_predictions
    )


@torch.no_grad()
def main(
    rank: int,
    world_size: int,
    seed: int,
    config_path: str,
    model_path: str,
    task_mode_override: str = None,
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

        task_mode = task_mode_override if task_mode_override is not None else train_section.get('task_mode', 'jepa')
        tokenizer_config = load_tokenizer_config(data_config=data_section, seed=seed)
        vocab = load_or_build_vocab(
            vocab_path=str(data_section.get('vocab_path', 'logs/vocab.json')),
            tokenizer_config=tokenizer_config,
            metadata_path=str(data_section['metadata_path']),
            built_by='scripts/evaluate.py'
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
        data_section['split_root'] = str(resolved_split_root)
        materialize_row_splits(
            metadata_path=str(data_section['metadata_path']),
            source_data_dir=resolved_data_root,
            output_root_dir=str(resolved_split_root),
            split_ratio=tuple(data_section.get('split_ratio', (0.8, 0.1, 0.1))),
            seed=tokenizer_config.random_seed,
            max_variables=tokenizer_config.max_variables,
            overwrite=bool(data_section.get('overwrite_splits', False))
        )

        trainer, test_dataset = _build_trainer(
            model_section=model_section,
            data_section=data_section,
            tokenizer_config=tokenizer_config,
            vocab=vocab,
            train_config=train_config,
            task_mode=task_mode,
            device=device
        )

        _load_model_weights(trainer=trainer, model_path=model_path)
        metrics, targets, predictions = trainer.evaluate()

        generation_trainer = trainer
        generation_test_dataset = test_dataset
        generation_metrics = metrics
        generation_targets = targets
        generation_predictions = predictions
        if task_mode != 'symreg':
            (
                generation_trainer,
                generation_test_dataset,
                generation_metrics,
                generation_targets,
                generation_predictions
            ) = _run_generation_evaluation(
                model_section=model_section,
                data_section=data_section,
                tokenizer_config=tokenizer_config,
                vocab=vocab,
                train_config=train_config,
                device=device,
                model_path=model_path
            )

        if rank == 0:
            _plot_evaluation_outputs(
                trainer=trainer,
                metrics=metrics,
                targets=targets,
                predictions=predictions,
                task_mode=task_mode,
                save_fig=bool(train_config.save_fig)
            )

            if task_mode != 'symreg':
                _plot_evaluation_outputs(
                    trainer=generation_trainer,
                    metrics=generation_metrics,
                    targets=generation_targets,
                    predictions=generation_predictions,
                    task_mode='symreg',
                    save_fig=bool(train_config.save_fig)
                )

            expression_tokenizer = ExpressionTokenizer(config=tokenizer_config, vocab=vocab)
            _print_symreg_predictions(
                test_records=generation_test_dataset.records,
                targets=generation_targets.tolist(),
                predictions=generation_predictions.tolist(),
                vocab=vocab,
                expression_tokenizer=expression_tokenizer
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
                args.model_path,
                args.task_mode,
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
            model_path=args.model_path,
            task_mode_override=args.task_mode,
            metadata_path=args.metadata_path,
            data_root=args.data_root,
            split_root=args.split_root
        )
