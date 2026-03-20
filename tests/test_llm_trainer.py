import csv
import shutil
import uuid
from pathlib import Path
from typing import Dict, List
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset

from src.configs import TokenizerConfig, TransformerConfig
from src.engine import LLMTrainer
from src.models import LLMJEPATransformer
from src.utils.data import FeynmanDataset, Vocab, load_equation_records


class PackedExampleDataset(Dataset):
    def __init__(self, examples: List[Dict[str, object]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        return self.examples[index]


class PerfectSymregModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.task_mode = 'symreg'
        self.pad_token_id = 0
        self.pred_token_id = 9
        self.num_heads = 1
        self.max_seq_len = 16
        self.vocab_size = 32

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        logits = torch.full(
            (batch_size, seq_len, self.vocab_size),
            fill_value=-1000.0,
            dtype=torch.float32,
            device=input_ids.device
        )
        logits = logits + self.dummy.view(1, 1, 1) * 0.0

        separator_positions = (input_ids == 3).float().argmax(dim=1)
        for batch_index in range(batch_size):
            separator_position = int(separator_positions[batch_index].item())
            if separator_position < seq_len - 1:
                logits[batch_index, separator_position, 20] = 1000.0
            if separator_position + 1 < seq_len - 1:
                logits[batch_index, separator_position + 1, 21] = 1000.0
            if separator_position + 2 < seq_len - 1:
                logits[batch_index, separator_position + 2, 2] = 1000.0
            logits[batch_index, -1, 20] = 1000.0 if seq_len == separator_position + 1 else logits[batch_index, -1, 20]
            logits[batch_index, -1, 21] = 1000.0 if seq_len == separator_position + 2 else logits[batch_index, -1, 21]
            logits[batch_index, -1, 2] = 1000.0 if seq_len >= separator_position + 3 else logits[batch_index, -1, 2]

        return logits


class BatchSensitiveSymregModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.task_mode = 'symreg'
        self.pad_token_id = 0
        self.pred_token_id = 9
        self.num_heads = 1
        self.max_seq_len = 16
        self.vocab_size = 32

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        logits = torch.full(
            (batch_size, seq_len, self.vocab_size),
            fill_value=-6.0,
            dtype=torch.float32,
            device=input_ids.device
        )
        logits = logits + self.dummy.view(1, 1, 1) * 0.0

        for batch_index in range(batch_size):
            control_token = int(input_ids[batch_index, 1].item())
            base_logit = 6.0 if control_token < 12 else 1.5
            next_position = seq_len - 1
            if next_position == 3:
                logits[batch_index, next_position, 20] = base_logit
            elif next_position == 4:
                logits[batch_index, next_position, 21] = base_logit
            elif next_position >= 5:
                logits[batch_index, next_position, 2] = base_logit

        return logits


class StopAfterFirstValidation:
    def __init__(self) -> None:
        self.should_stop = False
        self._num_events = 0

    def on_train_begin(self, trainer: LLMTrainer) -> None:
        return None

    def on_epoch_begin(self, epoch: int, trainer: LLMTrainer) -> None:
        return None

    def on_epoch_end(self, epoch: int, trainer: LLMTrainer, logs: Dict[str, float]) -> None:
        self._num_events += 1
        if self._num_events >= 1:
            self.should_stop = True

    def on_train_end(self, trainer: LLMTrainer) -> None:
        return None


def _build_symreg_example(length_offset: int = 0) -> Dict[str, object]:
    input_ids = [1, 10 + length_offset, 11 + length_offset, 3, 20, 21, 2]
    return {
        'task_mode': 'symreg',
        'input_ids': input_ids,
        'attention_mask': [1] * len(input_ids),
        'labels': [-100, -100, -100, 20, 21, 2, -100],
        'formula_loss_mask': [0, 0, 0, 1, 1, 1, 0],
        'formula_token_mask': [0, 0, 0, 0, 1, 1, 0],
        'formula_start_position': 4,
        'formula_end_position': 5,
        'separator_position': 3,
        'equation_id': f'symreg_{length_offset}',
        'num_variables': 2,
        'variable_name_map': {'x': 'X1', 'y': 'X2'},
        'scaling': {'x': {}, 'y': {}}
    }


def _build_jepa_example(length_offset: int = 0, pad_formula: bool = False) -> Dict[str, object]:
    input_ids = [1, 10 + length_offset, 11 + length_offset, 9, 20 + length_offset, 21 + length_offset, 2]
    if pad_formula:
        input_ids.insert(-1, 22 + length_offset)

    labels = [-100] * len(input_ids)
    formula_loss_mask = [0] * len(input_ids)
    for position in range(3, len(input_ids) - 1):
        labels[position] = input_ids[position + 1]
        formula_loss_mask[position] = 1

    formula_token_mask = [0] * len(input_ids)
    for position in range(4, len(input_ids) - 1):
        formula_token_mask[position] = 1

    return {
        'task_mode': 'jepa',
        'input_ids': input_ids,
        'attention_mask': [1] * len(input_ids),
        'labels': labels,
        'formula_loss_mask': formula_loss_mask,
        'formula_token_mask': formula_token_mask,
        'formula_start_position': 4,
        'formula_end_position': len(input_ids) - 2,
        'pred_position': 3,
        'equation_id': f'jepa_{length_offset}',
        'num_variables': 2,
        'variable_name_map': {'x': 'X1', 'y': 'X2'},
        'scaling': {'x': {}, 'y': {}}
    }


def _build_logging_dir() -> Path:
    logging_dir = Path('tests') / f'.tmp_llm_trainer_{uuid.uuid4().hex}'
    logging_dir.mkdir(parents=True, exist_ok=True)
    return logging_dir


def _write_feynman_fixture(root: Path, num_equations: int = 8, num_rows: int = 4) -> Path:
    data_dir = root / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = []
    for equation_index in range(num_equations):
        file_id = f'eq_{equation_index}.txt'
        metadata_rows.append(
            {
                'equation_id': f'eq_{equation_index}',
                'Formula': 'x + 1',
                '# variables': '1',
                'v1_name': 'x',
                'v1_low': '-2',
                'v1_high': '2',
                'data_file_id': file_id,
            }
        )
        with (data_dir / file_id).open('w', encoding='utf-8') as handle:
            for row_index in range(num_rows):
                x_value = float(equation_index * 10 + row_index)
                y_value = x_value + 1.0
                handle.write(f'{x_value:.3f} {y_value:.3f}\n')

    metadata_path = root / 'equations.csv'
    with metadata_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metadata_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metadata_rows)

    return metadata_path


def test_llm_trainer_runs_symreg_training_and_evaluation() -> None:
    logging_dir = _build_logging_dir()
    try:
        model = LLMJEPATransformer(
            config=TransformerConfig(
                vocab_size=64,
                pad_token_id=0,
                pred_token_id=9,
                max_seq_len=32,
                num_layers=1,
                num_heads=2,
                embed_dim=8,
                dropout=0.0,
                task_mode='symreg'
            )
        )
        train_dataset = PackedExampleDataset([
            _build_symreg_example(0),
            _build_symreg_example(2)
        ])
        val_dataset = PackedExampleDataset([_build_symreg_example(4)])
        test_dataset = PackedExampleDataset([_build_symreg_example(6)])
        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=2,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )

        history, trained_model = trainer.train()
        assert len(history['epoch']) == 1
        assert len(history['train_loss']) == 1
        assert len(history['val_loss']) == 1
        assert len(history['train_token_acc']) == 1
        assert len(history['val_sequence_exact_match']) == 1
        assert history['train_jepa_loss'][0] == 0.0
        assert trained_model is trainer.model

        metrics, targets, predictions = trainer.evaluate()
        assert metrics['loss'] >= 0.0
        assert 0.0 <= metrics['token_acc'] <= 1.0
        assert 0.0 <= metrics['sequence_exact_match'] <= 1.0
        assert targets.shape == predictions.shape
        assert targets.size > 0
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_runs_jepa_training_and_evaluation() -> None:
    logging_dir = _build_logging_dir()
    try:
        model = LLMJEPATransformer(
            config=TransformerConfig(
                vocab_size=64,
                pad_token_id=0,
                pred_token_id=9,
                max_seq_len=32,
                num_layers=1,
                num_heads=2,
                embed_dim=8,
                dropout=0.0,
                task_mode='jepa'
            )
        )
        train_dataset = PackedExampleDataset([
            _build_jepa_example(0),
            _build_jepa_example(2, pad_formula=True)
        ])
        val_dataset = PackedExampleDataset([_build_jepa_example(4)])
        test_dataset = PackedExampleDataset([_build_jepa_example(6)])
        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='jepa',
            batch_size=2,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )

        history, trained_model = trainer.train()
        assert len(history['epoch']) == 1
        assert len(history['train_loss']) == 1
        assert len(history['val_loss']) == 1
        assert len(history['train_jepa_loss']) == 1
        assert history['train_jepa_loss'][0] >= 0.0
        assert trained_model is trainer.model

        metrics, targets, predictions = trainer.evaluate()
        assert metrics['loss'] >= 0.0
        assert 0.0 <= metrics['token_acc'] <= 1.0
        assert metrics['sequence_exact_match'] == 0.0
        assert targets.shape == predictions.shape
        assert targets.size > 0
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_symreg_evaluate_uses_prompt_only_generation() -> None:
    logging_dir = _build_logging_dir()
    try:
        model = PerfectSymregModel()
        dataset = PackedExampleDataset([_build_symreg_example(0)])
        trainer = LLMTrainer(
            model=model,
            train_dataset=dataset,
            val_dataset=dataset,
            test_dataset=dataset,
            task_mode='symreg',
            batch_size=1,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )

        metrics, targets, predictions = trainer.evaluate()
        assert metrics['sequence_exact_match'] == 1.0
        assert metrics['generation_token_acc'] == 1.0
        assert list(targets[0]) == [20, 21, 2]
        assert list(predictions[0]) == [20, 21, 2]
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_supports_step_based_validation() -> None:
    logging_dir = _build_logging_dir()
    try:
        model = LLMJEPATransformer(
            config=TransformerConfig(
                vocab_size=64,
                pad_token_id=0,
                pred_token_id=9,
                max_seq_len=32,
                num_layers=1,
                num_heads=2,
                embed_dim=8,
                dropout=0.0,
                task_mode='symreg'
            )
        )
        train_dataset = PackedExampleDataset([
            _build_symreg_example(0),
            _build_symreg_example(2)
        ])
        val_dataset = PackedExampleDataset([_build_symreg_example(4)])
        test_dataset = PackedExampleDataset([_build_symreg_example(6)])
        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=1,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            scheduler={'name': 'exponential_lr', 'kwargs': {'gamma': 0.5}},
            num_epochs=1,
            eval_strategy='steps',
            eval_steps=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )

        history, _ = trainer.train()
        assert len(history['epoch']) == 2
        assert history['eval_strategy'] == 'steps'
        assert history['step'] == [1, 2]
        assert history['epoch'][0] == 0.5
        assert history['epoch'][1] == 1.0
        assert len(history['val_loss']) == 2
        assert len(history['val_sequence_exact_match']) == 2
        assert abs(trainer.optimizer.param_groups[0]['lr'] - 2.5e-4) < 1e-12
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_saves_checkpoints_on_step_validation_events() -> None:
    logging_dir = _build_logging_dir()
    try:
        model = PerfectSymregModel()
        train_dataset = PackedExampleDataset([
            _build_symreg_example(0),
            _build_symreg_example(2)
        ])
        val_dataset = PackedExampleDataset([_build_symreg_example(4)])
        test_dataset = PackedExampleDataset([_build_symreg_example(6)])
        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=1,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            eval_strategy='steps',
            eval_steps=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=True,
            save_ckpt=True
        )

        with patch.object(trainer, 'save_checkpoint', wraps=trainer.save_checkpoint) as save_checkpoint_mock:
            history, _ = trainer.train()

        assert save_checkpoint_mock.call_count == 2
        assert history['step'] == [1, 2]
        assert trainer.checkpoint_path is not None
        assert trainer.best_model_path is not None
        assert Path(trainer.checkpoint_path).exists()
        assert Path(trainer.best_model_path).exists()
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_can_save_best_model_using_val_jepa_loss() -> None:
    logging_dir = _build_logging_dir()
    try:
        model = LLMJEPATransformer(
            config=TransformerConfig(
                vocab_size=64,
                pad_token_id=0,
                pred_token_id=9,
                max_seq_len=32,
                num_layers=1,
                num_heads=2,
                embed_dim=8,
                dropout=0.0,
                task_mode='jepa'
            )
        )
        train_dataset = PackedExampleDataset([
            _build_jepa_example(0),
            _build_jepa_example(2)
        ])
        val_dataset = PackedExampleDataset([_build_jepa_example(4)])
        test_dataset = PackedExampleDataset([_build_jepa_example(6)])
        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='jepa',
            batch_size=1,
            best_model_monitor='val_jepa_loss',
            best_model_mode='min',
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            eval_strategy='steps',
            eval_steps=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=True,
            save_ckpt=False
        )

        validation_events = [
            {
                'loss': 0.5,
                'ar_loss': 0.49,
                'jepa_loss': 0.30,
                'token_acc': 0.2,
                'metric': 0.2,
                'sequence_exact_match': 0.0,
                'generation_token_acc': 0.0,
                'sequence_length_match': 0.0
            },
            {
                'loss': 0.6,
                'ar_loss': 0.59,
                'jepa_loss': 0.10,
                'token_acc': 0.2,
                'metric': 0.2,
                'sequence_exact_match': 0.0,
                'generation_token_acc': 0.0,
                'sequence_length_match': 0.0
            }
        ]

        with patch.object(trainer, '_run_validation_loop', side_effect=validation_events):
            with patch('src.engine.llm_trainer.torch.save', wraps=torch.save) as save_mock:
                history, _ = trainer.train()

        assert history['val_loss'] == [0.5, 0.6]
        assert history['val_jepa_loss'] == [0.3, 0.1]
        assert trainer.best_model_score == 0.1
        assert trainer.best_model_path is not None
        assert Path(trainer.best_model_path).exists()
        assert save_mock.call_count == 2
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_resumes_from_step_based_checkpoint() -> None:
    logging_dir = _build_logging_dir()
    try:
        train_dataset = PackedExampleDataset([
            _build_symreg_example(0),
            _build_symreg_example(2)
        ])
        val_dataset = PackedExampleDataset([_build_symreg_example(4)])
        test_dataset = PackedExampleDataset([_build_symreg_example(6)])
        reference_trainer = LLMTrainer(
            model=BatchSensitiveSymregModel(),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=1,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            eval_strategy='steps',
            eval_steps=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )
        reference_history, _ = reference_trainer.train()

        first_trainer = LLMTrainer(
            model=BatchSensitiveSymregModel(),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=1,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            eval_strategy='steps',
            eval_steps=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=True
        )
        first_trainer.callbacks = [StopAfterFirstValidation()]

        history, _ = first_trainer.train()
        assert history['step'] == [1]
        assert first_trainer.checkpoint_path is not None
        assert Path(first_trainer.checkpoint_path).exists()

        resumed_trainer = LLMTrainer(
            model=BatchSensitiveSymregModel(),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=1,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            eval_strategy='steps',
            eval_steps=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )

        resumed_trainer.load_checkpoint(first_trainer.checkpoint_path)
        assert resumed_trainer.start_epoch == 0

        resumed_history, _ = resumed_trainer.train()
        assert resumed_history['step'] == [1, 2]
        assert resumed_history['train_loss'] == reference_history['train_loss']
        assert resumed_history['train_ar_loss'] == reference_history['train_ar_loss']
        assert resumed_history['train_token_acc'] == reference_history['train_token_acc']
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_runs_early_stopping_on_validation_events() -> None:
    logging_dir = _build_logging_dir()
    try:
        model = PerfectSymregModel()
        train_dataset = PackedExampleDataset([
            _build_symreg_example(0),
            _build_symreg_example(2)
        ])
        val_dataset = PackedExampleDataset([_build_symreg_example(4)])
        test_dataset = PackedExampleDataset([_build_symreg_example(6)])
        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=1,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            callbacks=[
                {
                    'name': 'early_stopping',
                    'kwargs': {
                        'monitor': 'val_loss',
                        'mode': 'min',
                        'patience': 0,
                        'min_delta': 1e-6,
                        'restore_best_weights': False
                    }
                }
            ],
            num_epochs=2,
            eval_strategy='steps',
            eval_steps=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )

        history, _ = trainer.train()
        assert len(history['epoch']) == 2
        assert history['epoch'] == [0.5, 1.0]
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)


def test_llm_trainer_configures_feynman_datasets_for_balanced_batching() -> None:
    logging_dir = _build_logging_dir()
    root = Path(str(logging_dir) + '_data')
    root.mkdir(parents=True, exist_ok=True)
    try:
        metadata_path = _write_feynman_fixture(root=root, num_equations=8, num_rows=4)
        data_dir = root / 'data'
        tokenizer_config = TokenizerConfig(
            max_variables=4,
            num_samples_per_equation=2,
            int_range=8,
            random_seed=5,
        )
        vocab = Vocab.from_config(config=tokenizer_config, int_range=tokenizer_config.int_range)
        records = load_equation_records(str(metadata_path), max_variables=tokenizer_config.max_variables)
        train_dataset = FeynmanDataset(
            dataset_dir=str(data_dir),
            metadata_path=str(metadata_path),
            config=tokenizer_config,
            vocab=vocab,
            task_mode='symreg',
            records=records[:4]
        )
        val_dataset = FeynmanDataset(
            dataset_dir=str(data_dir),
            metadata_path=str(metadata_path),
            config=tokenizer_config,
            vocab=vocab,
            task_mode='symreg',
            records=records[4:6]
        )
        test_dataset = FeynmanDataset(
            dataset_dir=str(data_dir),
            metadata_path=str(metadata_path),
            config=tokenizer_config,
            vocab=vocab,
            task_mode='symreg',
            records=records[6:8]
        )

        model = LLMJEPATransformer(
            config=TransformerConfig(
                vocab_size=vocab.size,
                pad_token_id=vocab.token_to_id('<PAD>'),
                pred_token_id=vocab.token_to_id('[PRED]'),
                max_seq_len=32,
                num_layers=1,
                num_heads=2,
                embed_dim=8,
                dropout=0.0,
                task_mode='symreg'
            )
        )

        trainer = LLMTrainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            task_mode='symreg',
            batch_size=8,
            files_per_step=2,
            criterion={'name': 'llm_jepa_loss', 'kwargs': {'lambda_jepa': 0.25}},
            optimizer={'name': 'adam', 'kwargs': {'lr': 1e-3}},
            num_epochs=1,
            logging_dir=str(logging_dir),
            progress_bar=False,
            save_best=False,
            save_ckpt=False
        )

        assert trainer.files_per_step == 2
        assert trainer.rows_per_file == 4
        assert trainer.examples_per_step == 2
        assert trainer.train_loader.batch_size == 2
        assert trainer.val_loader.batch_size == 2
        assert trainer.test_loader.batch_size == 2
        assert train_dataset.rows_per_file == 4
        assert train_dataset._train_batching_enabled is True
        assert val_dataset.rows_per_file is None
        assert test_dataset.rows_per_file is None
        assert val_dataset._deterministic_eval_enabled is True
        assert test_dataset._deterministic_eval_enabled is True

        trainer.train()
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)
        shutil.rmtree(root, ignore_errors=True)
