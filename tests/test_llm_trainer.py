import shutil
import uuid
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import Dataset

from src.configs import TransformerConfig
from src.engine import LLMTrainer
from src.models import LLMJEPATransformer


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
        assert len(history['train_token_accuracy']) == 1
        assert len(history['val_sequence_exact_match']) == 1
        assert history['train_jepa_loss'][0] == 0.0
        assert trained_model is trainer.model

        metrics, targets, predictions = trainer.evaluate()
        assert metrics['loss'] >= 0.0
        assert 0.0 <= metrics['token_accuracy'] <= 1.0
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
        assert 0.0 <= metrics['token_accuracy'] <= 1.0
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
        assert metrics['generation_token_accuracy'] == 1.0
        assert list(targets[0]) == [20, 21, 2]
        assert list(predictions[0]) == [20, 21, 2]
    finally:
        shutil.rmtree(logging_dir, ignore_errors=True)
