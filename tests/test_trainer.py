import shutil
import uuid
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.configs import TrainConfig
from src.engine import Trainer


def _classification_metric(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == targets).float().mean().item())


class _ScriptedValidationTrainer(Trainer):
    def __init__(self, *args, scripted_validation_metrics=None, **kwargs):
        self._scripted_validation_metrics = list(scripted_validation_metrics or [])
        self._validation_call_count = 0
        super().__init__(*args, **kwargs)

    def _run_validation_loop(self):
        if self._validation_call_count >= len(self._scripted_validation_metrics):
            raise AssertionError('Validation metrics exhausted in scripted trainer.')

        metrics = self._scripted_validation_metrics[self._validation_call_count]
        self._validation_call_count += 1
        return {
            'loss': float(metrics['loss']),
            'metric': float(metrics['metric'])
        }


def _make_classification_datasets():
    train_x = torch.tensor(
        [
            [2.0, -1.0],
            [1.5, -0.5],
            [-1.0, 2.0],
            [-1.5, 1.0]
        ],
        dtype=torch.float32
    )
    train_y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    val_x = train_x.clone()
    val_y = train_y.clone()
    test_x = train_x.clone()
    test_y = train_y.clone()
    return (
        TensorDataset(train_x, train_y),
        TensorDataset(val_x, val_y),
        TensorDataset(test_x, test_y)
    )


def _make_model():
    model = nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32))
        model.bias.zero_()

    return model


def _make_local_tmp_dir() -> Path:
    root = Path('.trainer_test_artifacts')
    root.mkdir(exist_ok=True)
    path = root / f'test_{uuid.uuid4().hex}'
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_trainer_step_validation_tracks_history_and_best_metric():
    tmp_path = _make_local_tmp_dir()
    train_dataset, val_dataset, test_dataset = _make_classification_datasets()
    try:
        trainer = _ScriptedValidationTrainer(
            model=_make_model(),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            metric=_classification_metric,
            config=TrainConfig(
                batch_size=2,
                criterion={'name': 'cross_entropy_loss', 'kwargs': {}},
                optimizer={'name': 'sgd', 'kwargs': {'lr': 1e-2}},
                num_epochs=1,
                logging_dir=str(tmp_path),
                logging_steps=10,
                eval_strategy='steps',
                eval_steps=1,
                progress_bar=False,
                best_model_monitor='val_metric',
                best_model_mode='max',
                save_best=True,
                save_ckpt=False,
                num_workers=0,
                pin_memory=False
            ),
            scripted_validation_metrics=[
                {'loss': 0.8, 'metric': 0.25},
                {'loss': 0.7, 'metric': 0.75}
            ]
        )

        history, _ = trainer.train()

        assert history['eval_strategy'] == 'steps'
        assert history['step'] == [1, 2]
        assert history['epoch'] == [0.5, 1.0]
        assert history['val_loss'] == [0.8, 0.7]
        assert history['val_metric'] == [0.25, 0.75]
        assert trainer.best_model_score == 0.75
        assert trainer.best_model_path is not None
        assert Path(trainer.best_model_path).exists()
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_trainer_checkpoint_restores_step_resume_state():
    tmp_path = _make_local_tmp_dir()
    train_dataset, val_dataset, test_dataset = _make_classification_datasets()
    try:
        trainer = Trainer(
            model=_make_model(),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            metric=_classification_metric,
            config=TrainConfig(
                batch_size=1,
                criterion={'name': 'cross_entropy_loss', 'kwargs': {}},
                optimizer={'name': 'sgd', 'kwargs': {'lr': 1e-2}},
                num_epochs=2,
                logging_dir=str(tmp_path),
                logging_steps=10,
                eval_strategy='steps',
                eval_steps=2,
                progress_bar=False,
                save_best=False,
                save_ckpt=True,
                num_workers=0,
                pin_memory=False
            )
        )

        trainer.history['epoch'] = [0.25]
        trainer.history['step'] = [1]
        trainer.history['train_loss'] = [0.5]
        trainer.history['train_metric'] = [1.0]
        trainer.history['val_loss'] = [0.4]
        trainer.history['val_metric'] = [0.75]
        trainer.save_checkpoint(
            epoch=0,
            global_step=1,
            epoch_progress=0.25,
            epoch_state={'loss_sum': 0.5, 'metric_sum': 1.0, 'count': 1}
        )

        resumed_trainer = Trainer(
            model=_make_model(),
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_dataset=test_dataset,
            metric=_classification_metric,
            config=TrainConfig(
                batch_size=1,
                criterion={'name': 'cross_entropy_loss', 'kwargs': {}},
                optimizer={'name': 'sgd', 'kwargs': {'lr': 1e-2}},
                num_epochs=2,
                logging_dir=str(tmp_path),
                logging_steps=10,
                eval_strategy='steps',
                eval_steps=2,
                progress_bar=False,
                save_best=False,
                save_ckpt=True,
                num_workers=0,
                pin_memory=False
            )
        )

        resumed_trainer.load_checkpoint(trainer.checkpoint_path)

        assert resumed_trainer.start_epoch == 0
        assert resumed_trainer._resume_global_step == 1
        assert resumed_trainer._resume_batch_offset == 1
        assert resumed_trainer._resume_epoch_state == {
            'loss_sum': 0.5,
            'metric_sum': 1.0,
            'count': 1
        }
        assert resumed_trainer.history['step'] == [1]
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
