import csv
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm.auto import tqdm

import torch
from torch import Tensor, nn
from torch.distributed import (
    all_gather, all_gather_object, get_rank,
    get_world_size, is_available, is_initialized
)
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .trainer import Trainer
from ..configs import TrainConfig
from ..loss import LOSS_REGISTRY
from ..models import build_block_additive_attn_mask
from ..optim import OPTIM_REGISTRY, SCHEDULER_REGISTRY
from ..utils import (
    CALLBACK_REGISTRY,
    cleanup_ddp,
    get_callbacks_from_config,
    get_loss_from_config,
    get_optim_from_config,
    get_optim_wrapper_from_config,
    get_scheduler_from_config
)
from ..utils.data import FeynmanDataset


class LLMTrainer(Trainer):
    """
    Trainer for the causal LLM-JEPA backbone.
    """
    def __init__(
        self,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Dataset,
        test_dataset: Optional[Dataset] = None,
        device: Optional[Union[torch.device, int]] = None,
        metric: Optional[Callable] = None,
        config: Optional[TrainConfig] = None,
        # Parameters below can override config if supplied explicitly
        task_mode: Optional[str] = None,
        batch_size: Optional[int] = None,
        files_per_step: Optional[int] = None,
        criterion: Optional[Dict] = None,
        optimizer: Optional[Dict] = None,
        optimizer_wrapper: Optional[Dict] = None,
        scheduler: Optional[Dict] = None,
        callbacks: Optional[List[Dict]] = None,
        num_epochs: Optional[int] = None,
        start_epoch: Optional[int] = None,
        logging_dir: Optional[str] = None,
        logging_steps: Optional[int] = None,
        eval_strategy: Optional[str] = None,
        eval_steps: Optional[int] = None,
        progress_bar: Optional[bool] = None,
        best_model_monitor: Optional[str] = None,
        best_model_mode: Optional[str] = None,
        save_best: Optional[bool] = None,
        save_ckpt: Optional[bool] = None,
        save_fig: Optional[bool] = None,
        num_workers: Optional[int] = None,
        pin_memory: Optional[bool] = None
    ):
        """
        Parameters
        ----------
        model: nn.Module
            Causal symbolic model to train.
        train_dataset: Dataset
            Training dataset yielding packed example dictionaries.
        val_dataset: Dataset
            Validation dataset yielding packed example dictionaries.
        test_dataset: Dataset, optional
            Test dataset yielding packed example dictionaries.
        device: torch.device or int, optional
            Device used for training.
        metric: Callable, optional
            Optional teacher-forced metric callable. If omitted, token accuracy over
            the supervised formula region is used.
        config: TrainConfig, optional
            Training configuration object.
        task_mode: str, optional
            One of `'jepa'` or `'symreg'`.
        batch_size: int, optional
            Batch size override.
        files_per_step: int, optional
            Number of training equations selected per optimizer step when using
            `FeynmanDataset`.
        criterion: Dict, optional
            Loss configuration override.
        optimizer: Dict, optional
            Optimizer configuration override.
        optimizer_wrapper: Dict, optional
            Optimizer wrapper configuration override.
        scheduler: Dict, optional
            Scheduler configuration override.
        callbacks: List[Dict], optional
            Callback configuration override.
        num_epochs: int, optional
            Number of epochs override.
        start_epoch: int, optional
            Starting epoch override.
        logging_dir: str, optional
            Logging directory override.
        logging_steps: int, optional
            Training-step logging frequency override.
        eval_strategy: str, optional
            Validation cadence, either `'epoch'` or `'steps'`.
        eval_steps: int, optional
            Validation interval in optimizer steps when `eval_strategy='steps'`.
        progress_bar: bool, optional
            Whether to show tqdm progress.
        best_model_monitor: str, optional
            Validation metric key used to decide which model is written to the
            `best/` directory.
        best_model_mode: str, optional
            Whether lower (`'min'`) or higher (`'max'`) values of
            `best_model_monitor` are considered better.
        save_best: bool, optional
            Whether to save the best validation checkpoint.
        save_ckpt: bool, optional
            Whether to save checkpoints on validation events.
        save_fig: bool, optional
            Whether to save evaluation plots.
        num_workers: int, optional
            DataLoader worker count override.
        pin_memory: bool, optional
            DataLoader pin-memory override.
        """
        self.rank = 0
        self.world_size = 1
        if is_available() and is_initialized():
            self.rank = get_rank()
            self.world_size = get_world_size()

        self.device = self._resolve_device(device=device)
        self.model = model.to(self.device)
        self._is_distributed = self.world_size > 1
        if self._is_distributed:
            ddp_kwargs = {
                'module': self.model,
                'find_unused_parameters': True,
                'gradient_as_bucket_view': True
            }
            if self.device.type == 'cuda':
                ddp_kwargs['device_ids'] = [self.device.index]
                ddp_kwargs['output_device'] = self.device.index

            self.model = DDP(**ddp_kwargs)

        self.task_mode = task_mode
        self.metric = metric
        self._set_model_task_mode()
        self.pad_token_id = int(getattr(self.model_module, 'pad_token_id', 0))
        self.pred_token_id = getattr(self.model_module, 'pred_token_id', None)
        self.num_heads = int(getattr(self.model_module, 'num_heads', 1))
        self.max_seq_len = int(getattr(self.model_module, 'max_seq_len', 512))
        self.last_eval_metrics = {}

        if config is not None:
            self.task_mode = task_mode if task_mode is not None else config.task_mode
            self.batch_size = batch_size if batch_size is not None else config.batch_size
            self.files_per_step = files_per_step if files_per_step is not None else config.files_per_step
            criterion_config = criterion if criterion is not None else config.criterion
            optimizer_config = optimizer if optimizer is not None else config.optimizer
            optimizer_wrapper_config = optimizer_wrapper if optimizer_wrapper is not None else config.optimizer_wrapper
            scheduler_config = scheduler if scheduler is not None else config.scheduler
            callback_config = callbacks if callbacks is not None else config.callbacks
            self.criterion = get_loss_from_config(criterion_config, LOSS_REGISTRY)
            self.optimizer = get_optim_from_config(optimizer_config, OPTIM_REGISTRY, self.model)
            if optimizer_wrapper_config is not None:
                self.optimizer = get_optim_wrapper_from_config(optimizer_wrapper_config, OPTIM_REGISTRY, self.optimizer)
            self.scheduler = (
                get_scheduler_from_config(scheduler_config, SCHEDULER_REGISTRY, self.optimizer)
                if scheduler_config is not None else None
            )
            self.callbacks = (
                get_callbacks_from_config(callback_config, CALLBACK_REGISTRY)
                if callback_config is not None else []
            )
            self.num_epochs = num_epochs if num_epochs is not None else config.num_epochs
            self.start_epoch = start_epoch if start_epoch is not None else config.start_epoch
            self.logging_dir = logging_dir if logging_dir is not None else config.logging_dir
            self.logging_steps = logging_steps if logging_steps is not None else config.logging_steps
            self.eval_strategy = eval_strategy if eval_strategy is not None else config.eval_strategy
            self.eval_steps = eval_steps if eval_steps is not None else config.eval_steps
            self.progress_bar = progress_bar if progress_bar is not None else config.progress_bar
            self.best_model_monitor = (
                best_model_monitor if best_model_monitor is not None else config.best_model_monitor
            )
            self.best_model_mode = (
                best_model_mode if best_model_mode is not None else config.best_model_mode
            )
            self.save_best = save_best if save_best is not None else config.save_best
            self.save_ckpt = save_ckpt if save_ckpt is not None else config.save_ckpt
            self.save_fig = save_fig if save_fig is not None else config.save_fig
            self.num_workers = num_workers if num_workers is not None else config.num_workers
            self.pin_memory = pin_memory if pin_memory is not None else config.pin_memory
        else:
            self.task_mode = task_mode if task_mode is not None else 'symreg'
            self.batch_size = batch_size if batch_size is not None else 8
            self.files_per_step = files_per_step if files_per_step is not None else 0
            if criterion is None:
                raise ValueError("criterion must be provided if config is not supplied.")
            if optimizer is None:
                raise ValueError("optimizer must be provided if config is not supplied.")

            self.criterion = get_loss_from_config(criterion, LOSS_REGISTRY)
            self.optimizer = get_optim_from_config(optimizer, OPTIM_REGISTRY, self.model)
            if optimizer_wrapper is not None:
                self.optimizer = get_optim_wrapper_from_config(optimizer_wrapper, OPTIM_REGISTRY, self.optimizer)
            self.scheduler = (
                get_scheduler_from_config(scheduler, SCHEDULER_REGISTRY, self.optimizer)
                if scheduler is not None else None
            )
            self.callbacks = (
                get_callbacks_from_config(callbacks, CALLBACK_REGISTRY)
                if callbacks is not None else []
            )
            self.num_epochs = num_epochs if num_epochs is not None else 20
            self.start_epoch = start_epoch if start_epoch is not None else 0
            self.logging_dir = logging_dir if logging_dir is not None else 'logs'
            self.logging_steps = logging_steps if logging_steps is not None else 25
            self.eval_strategy = eval_strategy if eval_strategy is not None else 'epoch'
            self.eval_steps = eval_steps if eval_steps is not None else 0
            self.progress_bar = progress_bar if progress_bar is not None else True
            self.best_model_monitor = best_model_monitor if best_model_monitor is not None else 'val_loss'
            self.best_model_mode = best_model_mode if best_model_mode is not None else 'min'
            self.save_best = save_best if save_best is not None else True
            self.save_ckpt = save_ckpt if save_ckpt is not None else True
            self.save_fig = save_fig if save_fig is not None else False
            self.num_workers = num_workers if num_workers is not None else 0
            self.pin_memory = pin_memory if pin_memory is not None else False

        self._validate_eval_config()
        self._validate_best_model_config()

        self.total_rows_per_step = int(self.batch_size)
        self.num_train_files = len(train_dataset.records) if isinstance(train_dataset, FeynmanDataset) else 0
        self.rows_per_file = None
        if isinstance(train_dataset, FeynmanDataset):
            self.files_per_step = int(self.files_per_step) if int(self.files_per_step) > 0 else len(train_dataset.records)
        else:
            self.files_per_step = int(self.files_per_step)
        self._configure_dataset_batching(train_dataset, is_train_split=True)
        self._configure_dataset_batching(val_dataset, is_train_split=False)
        if test_dataset is not None:
            self._configure_dataset_batching(test_dataset, is_train_split=False)

        self.examples_per_step = self._resolve_loader_batch_size(train_dataset)
        val_examples_per_step = self._resolve_loader_batch_size(val_dataset)
        test_examples_per_step = (
            self._resolve_loader_batch_size(test_dataset)
            if test_dataset is not None else None
        )

        train_sampler = self._build_sampler(train_dataset, shuffle=True)
        val_sampler = self._build_sampler(val_dataset, shuffle=False)
        test_sampler = self._build_sampler(test_dataset, shuffle=False) if test_dataset is not None else None

        self.train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=self.examples_per_step,
            shuffle=(train_sampler is None and not isinstance(train_dataset, FeynmanDataset)),
            sampler=train_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_batch
        )
        self.val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=val_examples_per_step,
            shuffle=False,
            sampler=val_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_batch
        )
        self.test_loader = (
            DataLoader(
                dataset=test_dataset,
                batch_size=test_examples_per_step,
                shuffle=False,
                sampler=test_sampler,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=self._collate_batch
            )
            if test_dataset is not None else None
        )

        self.history = {
            'eval_strategy': self.eval_strategy,
            'epoch': [],
            'step': [],
            'train_loss': [],
            'train_ar_loss': [],
            'train_jepa_loss': [],
            'train_token_acc': [],
            'train_metric': [],
            'val_loss': [],
            'val_ar_loss': [],
            'val_jepa_loss': [],
            'val_token_acc': [],
            'val_metric': [],
            'val_sequence_exact_match': [],
            'val_generation_token_acc': [],
            'val_sequence_length_match': []
        }
        self.best_model_score = self._best_model_initial_score()

        if isinstance(self.model, DDP):
            self.model_name = self.model.module.__class__.__name__
        else:
            self.model_name = self.model.__class__.__name__

        os.makedirs(self.logging_dir, exist_ok=True)
        self.log_dir = os.path.join(self.logging_dir, self.model_name)
        os.makedirs(self.log_dir, exist_ok=True)

        self.best_models_dir = os.path.join(self.log_dir, 'best')
        self.checkpoints_dir = os.path.join(self.log_dir, 'checkpoints')
        self.loggings_dir = os.path.join(self.log_dir, 'logging')
        self.outputs_dir = os.path.join(self.log_dir, 'output')
        os.makedirs(self.best_models_dir, exist_ok=True)
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.loggings_dir, exist_ok=True)
        os.makedirs(self.outputs_dir, exist_ok=True)

        self.run_name = self._get_next_run_index()
        self._log_header_written = False
        self.best_model_path = os.path.join(self.best_models_dir, f'{self.run_name}.pt') if self.save_best else None
        self.checkpoint_path = os.path.join(self.checkpoints_dir, f'{self.run_name}.pt') if self.save_ckpt else None
        self.logging_path = os.path.join(self.loggings_dir, f'{self.run_name}.csv')
        self._resume_global_step = 0
        self._resume_batch_offset = 0
        self._resume_epoch_state = None

    @property
    def model_module(self) -> nn.Module:
        return self.model.module if isinstance(self.model, DDP) else self.model

    def _resolve_device(self, device: Optional[Union[torch.device, int]]) -> torch.device:
        if device is None:
            if torch.cuda.is_available():
                return torch.device(f'cuda:{self.rank}')

            return torch.device('cpu')

        if isinstance(device, int):
            return torch.device(f'cuda:{device}')

        return device

    def _get_next_run_index(self) -> str:
        return f'pid{os.getpid()}_{datetime.now().strftime("%Y%m%d-%H%M%S")}'

    def _validate_eval_config(self) -> None:
        if self.eval_strategy not in {'epoch', 'steps'}:
            raise ValueError("eval_strategy must be either 'epoch' or 'steps'.")
        if self.eval_strategy == 'steps' and int(self.eval_steps) <= 0:
            raise ValueError("eval_steps must be greater than 0 when eval_strategy='steps'.")

    def _validate_best_model_config(self) -> None:
        if self.best_model_mode not in {'min', 'max'}:
            raise ValueError("best_model_mode must be either 'min' or 'max'.")
        if not isinstance(self.best_model_monitor, str) or not self.best_model_monitor:
            raise ValueError("best_model_monitor must be a non-empty string.")

    def _best_model_initial_score(self) -> float:
        if self.best_model_mode == 'min':
            return float('inf')

        return float('-inf')

    def _is_better_best_model_score(self, score: float) -> bool:
        if self.best_model_mode == 'min':
            return score < self.best_model_score

        return score > self.best_model_score

    def _extract_best_model_score(self, logs: Dict[str, float]) -> float:
        if self.best_model_monitor not in logs:
            raise KeyError(
                f"best_model_monitor '{self.best_model_monitor}' was not found in validation logs."
            )

        return float(logs[self.best_model_monitor])

    def save_checkpoint(
        self,
        epoch: int,
        global_step: Optional[int] = None,
        epoch_progress: Optional[float] = None,
        epoch_state: Optional[Dict[str, float]] = None
    ) -> None:
        model_state = self.model_module.state_dict()
        if self.checkpoint_path and self.rank == 0:
            checkpoint = {
                'run_name': self.run_name,
                'epoch': epoch,
                'global_step': int(global_step) if global_step is not None else None,
                'epoch_progress': float(epoch_progress) if epoch_progress is not None else None,
                'epoch_state': dict(epoch_state) if epoch_state is not None else None,
                'model_state_dict': model_state,
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'history': self.history
            }
            torch.save(checkpoint, self.checkpoint_path)

    def load_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self._set_logging_paths(checkpoint['run_name'])
        self.model_module.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler is not None and checkpoint['scheduler_state_dict'] is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.history = checkpoint['history']
        monitor_history = self.history.get(self.best_model_monitor, [])
        if monitor_history:
            if self.best_model_mode == 'min':
                self.best_model_score = min(monitor_history)
            else:
                self.best_model_score = max(monitor_history)
        else:
            self.best_model_score = self._best_model_initial_score()

        loader_length = max(len(self.train_loader), 1)
        global_step = checkpoint.get('global_step')
        if global_step is None:
            self.start_epoch = checkpoint['epoch'] + 1
            self._resume_global_step = self.start_epoch * loader_length
            self._resume_batch_offset = 0
            self._resume_epoch_state = None
        else:
            self._resume_global_step = int(global_step)
            self.start_epoch = self._resume_global_step // loader_length
            self._resume_batch_offset = self._resume_global_step % loader_length
            self._resume_epoch_state = checkpoint.get('epoch_state')

        self._log_header_written = os.path.exists(self.logging_path) and os.path.getsize(self.logging_path) > 0

    def _set_model_task_mode(self) -> None:
        if hasattr(self.model_module, 'task_mode'):
            self.model_module.task_mode = self.task_mode

    def _configure_dataset_batching(
        self,
        dataset: Optional[Dataset],
        is_train_split: bool
    ) -> None:
        if dataset is None:
            return
        if not isinstance(dataset, FeynmanDataset):
            return

        if is_train_split:
            dataset.configure_train_batching(
                total_rows_per_step=self.total_rows_per_step,
                files_per_step=self.files_per_step,
                world_size=self.world_size,
                rank=self.rank
            )
            self.num_train_files = int(dataset.num_train_files)
            self.rows_per_file = int(dataset.rows_per_file)
            return

        dataset.configure_deterministic_evaluation(num_samples=dataset.num_samples)

    def _resolve_loader_batch_size(self, dataset: Optional[Dataset]) -> int:
        if dataset is None:
            return 0
        if isinstance(dataset, FeynmanDataset):
            if dataset._train_batching_enabled:
                return int(dataset.local_examples_per_step)

            return len(dataset)

        return int(self.batch_size)

    def _build_sampler(self, dataset: Optional[Dataset], shuffle: bool) -> Optional[DistributedSampler]:
        if dataset is None:
            return None
        if not self._is_distributed:
            return None
        if isinstance(dataset, FeynmanDataset) and dataset._train_batching_enabled:
            return None

        return DistributedSampler(dataset, shuffle=shuffle)

    def _pad_sequences(
        self,
        sequences: Sequence[Sequence[int]],
        pad_value: int
    ) -> Tensor:
        max_length = max(len(sequence) for sequence in sequences)
        padded = [
            list(sequence) + [pad_value] * (max_length - len(sequence))
            for sequence in sequences
        ]
        return torch.tensor(padded, dtype=torch.long)

    def _collate_batch(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        collated = {
            'task_mode': batch[0]['task_mode'],
            'equation_id': [item.get('equation_id') for item in batch],
            'variable_name_map': [item.get('variable_name_map') for item in batch],
            'scaling': [item.get('scaling') for item in batch]
        }

        collated['input_ids'] = self._pad_sequences(
            [item['input_ids'] for item in batch],
            pad_value=self.pad_token_id
        )
        collated['attention_mask'] = self._pad_sequences(
            [item['attention_mask'] for item in batch],
            pad_value=0
        )
        collated['labels'] = self._pad_sequences(
            [item['labels'] for item in batch],
            pad_value=-100
        )
        collated['formula_loss_mask'] = self._pad_sequences(
            [item['formula_loss_mask'] for item in batch],
            pad_value=0
        )
        collated['formula_token_mask'] = self._pad_sequences(
            [item['formula_token_mask'] for item in batch],
            pad_value=0
        )
        collated['formula_start_position'] = torch.tensor(
            [item['formula_start_position'] for item in batch],
            dtype=torch.long
        )
        collated['formula_end_position'] = torch.tensor(
            [item['formula_end_position'] for item in batch],
            dtype=torch.long
        )
        collated['num_variables'] = torch.tensor(
            [int(item.get('num_variables', 0)) for item in batch],
            dtype=torch.long
        )

        if self.task_mode == 'jepa':
            collated['pred_position'] = torch.tensor(
                [item['pred_position'] for item in batch],
                dtype=torch.long
            )
        else:
            collated['separator_position'] = torch.tensor(
                [item['separator_position'] for item in batch],
                dtype=torch.long
            )

        return collated

    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        moved_batch = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                moved_batch[key] = value.to(self.device, non_blocking=self.pin_memory)
            else:
                moved_batch[key] = value

        return moved_batch

    def _compute_token_accuracy(
        self,
        logits: Tensor,
        labels: Tensor,
        formula_loss_mask: Tensor
    ) -> Tuple[float, float]:
        supervised_mask = formula_loss_mask.bool() & labels.ne(-100)
        supervised_count = float(supervised_mask.sum().item())
        if supervised_count == 0.0:
            return 0.0, 0.0

        predictions = logits.argmax(dim=-1)
        correct_predictions = (predictions.eq(labels) & supervised_mask).sum().item()
        return float(correct_predictions), supervised_count

    def _compute_metric(
        self,
        logits: Tensor,
        labels: Tensor,
        formula_loss_mask: Tensor
    ) -> Tuple[float, float]:
        if self.metric is None:
            return self._compute_token_accuracy(
                logits=logits,
                labels=labels,
                formula_loss_mask=formula_loss_mask
            )

        metric_value = self.metric(logits, labels, formula_loss_mask)
        if torch.is_tensor(metric_value):
            metric_value = float(metric_value.item())

        batch_size = float(labels.size(0))
        return float(metric_value) * batch_size, batch_size

    def _forward_batch(
        self,
        batch: Dict[str, Any]
    ) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
        model_kwargs = {
            'input_ids': batch['input_ids'],
            'attn_mask': batch['attention_mask']
        }

        if self.task_mode == 'jepa':
            if self.pred_token_id is None:
                raise ValueError("pred_token_id must be configured for JEPA training.")

            model_kwargs['additive_attn_mask'] = build_block_additive_attn_mask(
                input_ids=batch['input_ids'],
                pred_token_id=self.pred_token_id,
                attn_mask=batch['attention_mask'],
                pad_token_id=self.pad_token_id,
                num_heads=self.num_heads,
                dtype=torch.float32
            )

        return self.model(**model_kwargs)
    
    def _compute_losses(
        self,
        outputs: Union[Tensor, Tuple[Tensor, Tensor, Tensor]],
        batch: Dict[str, Any]
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.task_mode == 'jepa':
            if not isinstance(outputs, tuple) or len(outputs) != 3:
                raise ValueError("JEPA mode expects model outputs to be a tuple of three tensors.")

            logits, predictor_embedding, target_embedding = outputs
            loss_outputs = self.criterion(
                logits=logits,
                labels=batch['labels'],
                formula_loss_mask=batch['formula_loss_mask'],
                predictor_embedding=predictor_embedding,
                target_embedding=target_embedding,
                task_mode='jepa'
            )
            if not isinstance(loss_outputs, tuple) or len(loss_outputs) != 3:
                raise ValueError("JEPA mode expects the criterion to return (loss, ar_loss, jepa_loss).")

            total_loss, ar_loss, jepa_loss = loss_outputs
            return logits, total_loss, ar_loss, jepa_loss

        if isinstance(outputs, tuple):
            raise ValueError("symreg mode expects model outputs to be a single logits tensor.")

        ar_loss = self.criterion(
            logits=outputs,
            labels=batch['labels'],
            formula_loss_mask=batch['formula_loss_mask'],
            task_mode='symreg'
        )
        if not torch.is_tensor(ar_loss):
            raise ValueError("symreg mode expects the criterion to return a single tensor.")

        zero_jepa_loss = ar_loss.detach().new_tensor(0.0)
        return outputs, ar_loss, ar_loss, zero_jepa_loss

    def _extract_target_sequences(
        self,
        batch: Dict[str, Any]
    ) -> List[List[int]]:
        target_sequences = []
        valid_lengths = batch['attention_mask'].sum(dim=1)
        for batch_index in range(batch['input_ids'].size(0)):
            formula_start = int(batch['formula_start_position'][batch_index].item())
            valid_length = int(valid_lengths[batch_index].item())
            if valid_length <= formula_start:
                raise ValueError("Each symreg batch item must contain a non-empty target region.")

            target_sequence = batch['input_ids'][batch_index, formula_start:valid_length].tolist()
            target_sequences.append(target_sequence)

        return target_sequences

    def _get_eos_token_id(
        self,
        target_sequences: Sequence[Sequence[int]]
    ) -> int:
        eos_candidates = []
        for target_sequence in target_sequences:
            if not target_sequence:
                raise ValueError("Target formula sequence cannot be empty during symreg generation evaluation.")

            eos_candidates.append(int(target_sequence[-1]))

        eos_token_id = eos_candidates[0]
        if any(candidate != eos_token_id for candidate in eos_candidates[1:]):
            raise ValueError("All symreg targets in a batch must end with the same <EOS> token id.")

        return eos_token_id

    def _generate_symreg_sequences(
        self,
        batch: Dict[str, Any],
        target_sequences: Sequence[Sequence[int]],
        max_generation_length: Optional[int] = None
    ) -> List[List[int]]:
        eos_token_id = self._get_eos_token_id(target_sequences)
        generated_sequences = []

        for batch_index in range(batch['input_ids'].size(0)):
            separator_position = int(batch['separator_position'][batch_index].item())
            prompt_input_ids = batch['input_ids'][batch_index:batch_index + 1, :separator_position + 1]
            prompt_attn_mask = batch['attention_mask'][batch_index:batch_index + 1, :separator_position + 1]
            current_input_ids = prompt_input_ids.clone()
            current_attn_mask = prompt_attn_mask.clone()
            generated_sequence = []

            if max_generation_length is None:
                available_steps = max(self.max_seq_len - current_input_ids.size(1), 1)
            else:
                available_steps = max(int(max_generation_length), 1)

            for _ in range(available_steps):
                logits = self.model(
                    input_ids=current_input_ids,
                    attn_mask=current_attn_mask
                )
                if isinstance(logits, tuple):
                    raise ValueError("symreg generation expects the model to return logits only.")

                next_token_id = int(logits[:, -1, :].argmax(dim=-1).item())
                generated_sequence.append(next_token_id)

                next_token_tensor = torch.tensor(
                    [[next_token_id]],
                    dtype=current_input_ids.dtype,
                    device=current_input_ids.device
                )
                current_input_ids = torch.cat([current_input_ids, next_token_tensor], dim=1)
                current_attn_mask = torch.ones_like(current_input_ids)

                if next_token_id == eos_token_id:
                    break

            generated_sequences.append(generated_sequence)

        return generated_sequences

    def _to_object_array(
        self,
        sequences: Sequence[Sequence[int]]
    ) -> np.ndarray:
        object_array = np.empty(len(sequences), dtype=object)
        for index, sequence in enumerate(sequences):
            object_array[index] = list(sequence)

        return object_array
    
    def _compute_generation_metrics(
        self,
        generated_sequences: Sequence[Sequence[int]],
        target_sequences: Sequence[Sequence[int]]
    ) -> Dict[str, float]:
        exact_matches = 0
        length_matches = 0
        token_matches = 0
        token_total = 0

        for generated_sequence, target_sequence in zip(generated_sequences, target_sequences):
            if list(generated_sequence) == list(target_sequence):
                exact_matches += 1
            if len(generated_sequence) == len(target_sequence):
                length_matches += 1

            max_length = max(len(generated_sequence), len(target_sequence))
            for position in range(max_length):
                generated_token = generated_sequence[position] if position < len(generated_sequence) else -1
                target_token = target_sequence[position] if position < len(target_sequence) else -2
                if generated_token == target_token:
                    token_matches += 1
                token_total += 1

        num_sequences = max(len(target_sequences), 1)
        generation_token_accuracy = (token_matches / token_total) if token_total > 0 else 0.0
        return {
            'sequence_exact_match': exact_matches / num_sequences,
            'sequence_length_match': length_matches / num_sequences,
            'generation_token_acc': generation_token_accuracy
        }

    def _evaluate_symreg_generation(
        self,
        loader: DataLoader,
        max_generation_length: Optional[int] = None
    ) -> Tuple[Dict[str, float], List[List[int]], List[List[int]]]:
        all_target_sequences = []
        all_generated_sequences = []

        for batch in loader:
            batch = self._move_batch_to_device(batch)
            target_sequences = self._extract_target_sequences(batch)
            generated_sequences = self._generate_symreg_sequences(
                batch=batch,
                target_sequences=target_sequences,
                max_generation_length=max_generation_length
            )
            all_target_sequences.extend(target_sequences)
            all_generated_sequences.extend(generated_sequences)

        metrics = self._compute_generation_metrics(
            generated_sequences=all_generated_sequences,
            target_sequences=all_target_sequences
        )
        return metrics, all_target_sequences, all_generated_sequences

    def _finalize_symreg_generation_metrics(
        self,
        target_sequences: Sequence[Sequence[int]],
        generated_sequences: Sequence[Sequence[int]]
    ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        target_array = self._to_object_array(target_sequences)
        prediction_array = self._to_object_array(generated_sequences)

        if self._is_distributed:
            gathered_targets = [None for _ in range(self.world_size)]
            gathered_predictions = [None for _ in range(self.world_size)]
            all_gather_object(gathered_targets, target_array)
            all_gather_object(gathered_predictions, prediction_array)

            flattened_targets = [
                item for batch_targets in gathered_targets for item in batch_targets
            ]
            flattened_predictions = [
                item for batch_predictions in gathered_predictions for item in batch_predictions
            ]
            target_array = self._to_object_array(flattened_targets)
            prediction_array = self._to_object_array(flattened_predictions)

        metrics = self._compute_generation_metrics(
            generated_sequences=prediction_array.tolist(),
            target_sequences=target_array.tolist()
        )
        return metrics, target_array, prediction_array

    def _init_epoch_state(self) -> Dict[str, float]:
        return {
            'loss_sum': 0.0,
            'ar_loss_sum': 0.0,
            'jepa_loss_sum': 0.0,
            'token_accuracy_correct_sum': 0.0,
            'token_accuracy_count': 0.0,
            'metric_sum': 0.0,
            'metric_count': 0.0,
            'example_count': 0.0
        }

    def _update_epoch_state(
        self,
        epoch_state: Dict[str, float],
        batch_size: int,
        total_loss: Tensor,
        ar_loss: Tensor,
        jepa_loss: Tensor,
        logits: Tensor,
        batch: Dict[str, Any]
    ) -> None:
        epoch_state['loss_sum'] += float(total_loss.item()) * batch_size
        epoch_state['ar_loss_sum'] += float(ar_loss.item()) * batch_size
        epoch_state['jepa_loss_sum'] += float(jepa_loss.item()) * batch_size
        epoch_state['example_count'] += float(batch_size)

        token_correct, token_count = self._compute_token_accuracy(
            logits=logits,
            labels=batch['labels'],
            formula_loss_mask=batch['formula_loss_mask']
        )
        epoch_state['token_accuracy_correct_sum'] += token_correct
        epoch_state['token_accuracy_count'] += token_count

        metric_sum, metric_count = self._compute_metric(
            logits=logits,
            labels=batch['labels'],
            formula_loss_mask=batch['formula_loss_mask']
        )
        epoch_state['metric_sum'] += metric_sum
        epoch_state['metric_count'] += metric_count

    def _reduce_epoch_state(self, epoch_state: Dict[str, float]) -> Dict[str, float]:
        state_tensor = torch.tensor(
            [
                epoch_state['loss_sum'],
                epoch_state['ar_loss_sum'],
                epoch_state['jepa_loss_sum'],
                epoch_state['token_accuracy_correct_sum'],
                epoch_state['token_accuracy_count'],
                epoch_state['metric_sum'],
                epoch_state['metric_count'],
                epoch_state['example_count']
            ],
            dtype=torch.float64,
            device=self.device
        )

        if self._is_distributed:
            gathered_state = [torch.zeros_like(state_tensor) for _ in range(self.world_size)]
            all_gather(gathered_state, state_tensor)
            state_tensor = torch.stack(gathered_state, dim=0).sum(dim=0)

        example_count = max(float(state_tensor[7].item()), 1.0)
        token_accuracy_count = max(float(state_tensor[4].item()), 1.0)
        metric_count = max(float(state_tensor[6].item()), 1.0)

        return {
            'loss': float(state_tensor[0].item()) / example_count,
            'ar_loss': float(state_tensor[1].item()) / example_count,
            'jepa_loss': float(state_tensor[2].item()) / example_count,
            'token_acc': float(state_tensor[3].item()) / token_accuracy_count,
            'metric': float(state_tensor[5].item()) / metric_count
        }
    
    def _run_epoch(
        self,
        loader: DataLoader,
        training: bool,
        epoch: int,
        global_bar: Optional[Any] = None,
        total_steps: Optional[int] = None
    ) -> Dict[str, float]:
        self._set_model_task_mode()
        if training:
            self.model.train()
        else:
            self.model.eval()

        epoch_state = self._init_epoch_state()

        for batch_idx, batch in enumerate(loader):
            batch = self._move_batch_to_device(batch)
            if training:
                self.optimizer.zero_grad()

            context_manager = torch.enable_grad() if training else torch.no_grad()
            with context_manager:
                outputs = self._forward_batch(batch)
                logits, total_loss, ar_loss, jepa_loss = self._compute_losses(
                    outputs=outputs,
                    batch=batch
                )

                if training:
                    total_loss.backward()
                    self.optimizer.step()

            batch_size = int(batch['input_ids'].size(0))
            self._update_epoch_state(
                epoch_state=epoch_state,
                batch_size=batch_size,
                total_loss=total_loss,
                ar_loss=ar_loss,
                jepa_loss=jepa_loss,
                logits=logits.detach(),
                batch=batch
            )

            if training and self.rank == 0 and global_bar is not None and total_steps is not None:
                reduced_state = self._reduce_epoch_state(epoch_state)
                step = epoch * len(loader) + batch_idx + 1
                if step % self.logging_steps == 0 or step == total_steps:
                    tqdm.write(
                        f"step: {step}/{total_steps} | "
                        f"train_loss: {reduced_state['loss']:.4f} | "
                        f"train_token_acc: {reduced_state['token_acc']:.4f}"
                    )

                global_bar.set_postfix({
                    'epoch': f'{epoch + 1}/{self.num_epochs}',
                    'avg_loss': f"{reduced_state['loss']:.4f}",
                    'avg_token_acc': f"{reduced_state['token_acc']:.4f}"
                })
                global_bar.update(1)

        return self._reduce_epoch_state(epoch_state)

    def _update_history(
        self,
        epoch_progress: float,
        global_step: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float]
    ) -> None:
        self.history['epoch'].append(epoch_progress)
        self.history['step'].append(global_step)
        self.history['train_loss'].append(train_metrics['loss'])
        self.history['train_ar_loss'].append(train_metrics['ar_loss'])
        self.history['train_jepa_loss'].append(train_metrics['jepa_loss'])
        self.history['train_token_acc'].append(train_metrics['token_acc'])
        self.history['train_metric'].append(train_metrics['metric'])
        self.history['val_loss'].append(val_metrics['loss'])
        self.history['val_ar_loss'].append(val_metrics['ar_loss'])
        self.history['val_jepa_loss'].append(val_metrics['jepa_loss'])
        self.history['val_token_acc'].append(val_metrics['token_acc'])
        self.history['val_metric'].append(val_metrics['metric'])
        self.history['val_sequence_exact_match'].append(val_metrics.get('sequence_exact_match', 0.0))
        self.history['val_generation_token_acc'].append(val_metrics.get('generation_token_acc', 0.0))
        self.history['val_sequence_length_match'].append(val_metrics.get('sequence_length_match', 0.0))

    def _run_validation_loop(self) -> Dict[str, float]:
        val_metrics = self._run_epoch(
            loader=self.val_loader,
            training=False,
            epoch=0
        )
        if self.task_mode == 'symreg':
            _, target_sequences, generated_sequences = self._evaluate_symreg_generation(self.val_loader)
            generation_metrics, _, _ = self._finalize_symreg_generation_metrics(
                target_sequences=target_sequences,
                generated_sequences=generated_sequences
            )
            val_metrics.update(generation_metrics)
        else:
            val_metrics.update({
                'sequence_exact_match': 0.0,
                'generation_token_acc': 0.0,
                'sequence_length_match': 0.0
            })

        return val_metrics

    def _finalize_validation_event(
        self,
        epoch_index: int,
        epoch_progress: float,
        global_step: int,
        epoch_state: Dict[str, float],
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float]
    ) -> Dict[str, float]:
        if self.rank == 0:
            summary = (
                f"epoch: {epoch_progress:.4f}/{self.num_epochs} | "
                f"val_loss: {val_metrics['loss']:.4f} | "
                f"val_token_acc: {val_metrics['token_acc']:.4f}"
            )
            if self.task_mode == 'symreg':
                summary += f" | val_sequence_exact_match: {val_metrics['sequence_exact_match']:.4f}"
            tqdm.write(summary)

        logs = {
            'epoch': epoch_progress,
            'step': global_step,
            'train_loss': train_metrics['loss'],
            'train_ar_loss': train_metrics['ar_loss'],
            'train_jepa_loss': train_metrics['jepa_loss'],
            'train_token_acc': train_metrics['token_acc'],
            'train_metric': train_metrics['metric'],
            'val_loss': val_metrics['loss'],
            'val_ar_loss': val_metrics['ar_loss'],
            'val_jepa_loss': val_metrics['jepa_loss'],
            'val_token_acc': val_metrics['token_acc'],
            'val_metric': val_metrics['metric'],
            'val_sequence_exact_match': val_metrics['sequence_exact_match'],
            'val_generation_token_acc': val_metrics['generation_token_acc'],
            'val_sequence_length_match': val_metrics['sequence_length_match'],
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }

        monitored_score = self._extract_best_model_score(logs)
        if self.best_model_path and self.rank == 0 and self._is_better_best_model_score(monitored_score):
            self.best_model_score = monitored_score
            torch.save(self.model_module.state_dict(), self.best_model_path)

        self._step_scheduler(val_metrics)
        logs['learning_rate'] = self.optimizer.param_groups[0]['lr']
        self._update_history(
            epoch_progress=epoch_progress,
            global_step=global_step,
            train_metrics=train_metrics,
            val_metrics=val_metrics
        )
        self.log_csv(logs)
        if self.save_ckpt:
            self.save_checkpoint(
                epoch=epoch_index,
                global_step=global_step,
                epoch_progress=epoch_progress,
                epoch_state=epoch_state
            )
            
        return logs

    def _step_scheduler(self, val_metrics: Dict[str, float]) -> None:
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, ReduceLROnPlateau):
            self.scheduler.step(val_metrics['loss'])
            return

        self.scheduler.step()

    def _run_validation_callbacks(
        self,
        epoch: int,
        logs: Dict[str, float]
    ) -> bool:
        for callback in self.callbacks:
            callback.on_epoch_end(epoch, trainer=self, logs=logs)

        return any(getattr(callback, 'should_stop', False) for callback in self.callbacks)

    def _should_run_step_validation(
        self,
        step: int,
        total_steps: int
    ) -> bool:
        if self.eval_strategy != 'steps':
            return False
        if step == total_steps:
            return True

        return step % int(self.eval_steps) == 0

    def log_csv(self, log_dict: Dict[str, float]) -> None:
        if self.rank != 0:
            return

        write_header = not self._log_header_written
        with open(self.logging_path, 'a', newline='') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=log_dict.keys())
            if write_header:
                writer.writeheader()
                self._log_header_written = True

            writer.writerow(log_dict)

    def train(self) -> Tuple[Dict[str, List[float]], nn.Module]:
        epoch = self.start_epoch
        try:
            for callback in self.callbacks:
                callback.on_train_begin(trainer=self)

            total_steps = self.num_epochs * len(self.train_loader)
            start_step = self._resume_global_step
            if self.progress_bar and self.rank == 0:
                global_bar = tqdm(
                    total=total_steps,
                    initial=start_step,
                    desc="Training",
                    dynamic_ncols=True
                )
            else:
                class _NoOpBar:
                    def set_postfix(self, *args: Any, **kwargs: Any) -> None:
                        return None

                    def update(self, *args: Any, **kwargs: Any) -> None:
                        return None

                global_bar = _NoOpBar()

            for epoch in range(self.start_epoch, self.num_epochs):
                if isinstance(self.train_loader.dataset, FeynmanDataset):
                    self.train_loader.dataset.reset_epoch_sampling(epoch)
                elif self._is_distributed and isinstance(self.train_loader.sampler, DistributedSampler):
                    self.train_loader.sampler.set_epoch(epoch)

                for callback in self.callbacks:
                    callback.on_epoch_begin(epoch, trainer=self)

                self._set_model_task_mode()
                self.model.train()
                if epoch == self.start_epoch and self._resume_batch_offset > 0 and self._resume_epoch_state is not None:
                    epoch_state = dict(self._resume_epoch_state)
                else:
                    epoch_state = self._init_epoch_state()
                last_eval_step = None
                last_logs = None
                should_stop = False
                resume_batch_offset = self._resume_batch_offset if epoch == self.start_epoch else 0

                for batch_idx, batch in enumerate(self.train_loader):
                    if batch_idx < resume_batch_offset:
                        continue

                    batch = self._move_batch_to_device(batch)
                    self.optimizer.zero_grad()

                    with torch.enable_grad():
                        outputs = self._forward_batch(batch)
                        logits, total_loss, ar_loss, jepa_loss = self._compute_losses(
                            outputs=outputs,
                            batch=batch
                        )
                        total_loss.backward()
                        self.optimizer.step()

                    batch_size = int(batch['input_ids'].size(0))
                    self._update_epoch_state(
                        epoch_state=epoch_state,
                        batch_size=batch_size,
                        total_loss=total_loss,
                        ar_loss=ar_loss,
                        jepa_loss=jepa_loss,
                        logits=logits.detach(),
                        batch=batch
                    )

                    step = epoch * len(self.train_loader) + batch_idx + 1
                    if self.rank == 0 and total_steps is not None:
                        reduced_state = self._reduce_epoch_state(epoch_state)
                        if step % self.logging_steps == 0 or step == total_steps:
                            tqdm.write(
                                f"step: {step}/{total_steps} | "
                                f"train_loss: {reduced_state['loss']:.4f} | "
                                f"train_token_acc: {reduced_state['token_acc']:.4f}"
                            )

                        global_bar.set_postfix({
                            'epoch': f"{epoch + 1}/{self.num_epochs}",
                            'avg_loss': f"{reduced_state['loss']:.4f}",
                            'avg_token_acc': f"{reduced_state['token_acc']:.4f}"
                        })

                    global_bar.update(1)

                    if self._should_run_step_validation(step=step, total_steps=total_steps):
                        train_metrics = self._reduce_epoch_state(epoch_state)
                        val_metrics = self._run_validation_loop()
                        epoch_progress = epoch + ((batch_idx + 1) / max(len(self.train_loader), 1))
                        last_logs = self._finalize_validation_event(
                            epoch_index=epoch,
                            epoch_progress=epoch_progress,
                            global_step=step,
                            epoch_state=epoch_state,
                            train_metrics=train_metrics,
                            val_metrics=val_metrics
                        )
                        last_eval_step = step
                        should_stop = self._run_validation_callbacks(epoch=epoch, logs=last_logs)
                        if should_stop:
                            break

                if should_stop:
                    break

                self._resume_batch_offset = 0
                self._resume_epoch_state = None
                train_metrics = self._reduce_epoch_state(epoch_state)
                if self.eval_strategy == 'epoch':
                    val_metrics = self._run_validation_loop()
                    last_logs = self._finalize_validation_event(
                        epoch_index=epoch,
                        epoch_progress=epoch + 1,
                        global_step=(epoch + 1) * len(self.train_loader),
                        epoch_state=epoch_state,
                        train_metrics=train_metrics,
                        val_metrics=val_metrics
                    )
                    should_stop = self._run_validation_callbacks(epoch=epoch, logs=last_logs)
                else:
                    epoch_final_step = (epoch + 1) * len(self.train_loader)
                    if last_eval_step != epoch_final_step:
                        val_metrics = self._run_validation_loop()
                        last_logs = self._finalize_validation_event(
                            epoch_index=epoch,
                            epoch_progress=epoch + 1,
                            global_step=epoch_final_step,
                            epoch_state=epoch_state,
                            train_metrics=train_metrics,
                            val_metrics=val_metrics
                        )
                        should_stop = self._run_validation_callbacks(epoch=epoch, logs=last_logs)

                if should_stop:
                    break

            for callback in self.callbacks:
                callback.on_train_end(trainer=self)
        except KeyboardInterrupt:
            if self.rank == 0:
                print(f"\nTraining interrupted at epoch {epoch + 1}.")

            cleanup_ddp()

        return self.history, self.model

    @torch.no_grad()
    def evaluate(
        self,
        plot: Optional[Union[Callable, List[Callable]]] = None
    ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        if self.test_loader is None:
            raise ValueError("test_dataset is not provided.")

        self._set_model_task_mode()
        self.model.eval()
        epoch_state = self._init_epoch_state()
        teacher_forced_targets = []
        teacher_forced_predictions = []

        for batch in self.test_loader:
            batch = self._move_batch_to_device(batch)
            outputs = self._forward_batch(batch)
            logits, total_loss, ar_loss, jepa_loss = self._compute_losses(
                outputs=outputs,
                batch=batch
            )

            batch_size = int(batch['input_ids'].size(0))
            self._update_epoch_state(
                epoch_state=epoch_state,
                batch_size=batch_size,
                total_loss=total_loss,
                ar_loss=ar_loss,
                jepa_loss=jepa_loss,
                logits=logits.detach(),
                batch=batch
            )

            supervised_mask = batch['formula_loss_mask'].bool() & batch['labels'].ne(-100)
            if torch.any(supervised_mask):
                predictions = logits.argmax(dim=-1)
                teacher_forced_targets.append(batch['labels'][supervised_mask].detach().cpu().numpy())
                teacher_forced_predictions.append(predictions[supervised_mask].detach().cpu().numpy())

        reduced_metrics = self._reduce_epoch_state(epoch_state)
        target_array = np.concatenate(teacher_forced_targets, axis=0) if teacher_forced_targets else np.empty((0,), dtype=np.int64)
        prediction_array = np.concatenate(teacher_forced_predictions, axis=0) if teacher_forced_predictions else np.empty((0,), dtype=np.int64)

        if self.task_mode == 'symreg':
            _, target_sequences, generated_sequences = self._evaluate_symreg_generation(self.test_loader)
            generation_metrics, target_array, prediction_array = self._finalize_symreg_generation_metrics(
                target_sequences=target_sequences,
                generated_sequences=generated_sequences
            )
            reduced_metrics.update(generation_metrics)
        else:
            reduced_metrics.update({
                'sequence_exact_match': 0.0,
                'generation_token_acc': 0.0,
                'sequence_length_match': 0.0
            })

        if self._is_distributed:
            if self.task_mode != 'symreg':
                gathered_targets = [None for _ in range(self.world_size)]
                gathered_predictions = [None for _ in range(self.world_size)]
                all_gather_object(gathered_targets, target_array)
                all_gather_object(gathered_predictions, prediction_array)
                target_array = np.concatenate(gathered_targets, axis=0) if gathered_targets else np.empty((0,), dtype=np.int64)
                prediction_array = np.concatenate(gathered_predictions, axis=0) if gathered_predictions else np.empty((0,), dtype=np.int64)

        self.last_eval_metrics = dict(reduced_metrics)

        if self.rank == 0:
            summary = (
                f"test_loss: {reduced_metrics['loss']:.4f} | "
                f"test_token_acc: {reduced_metrics['token_acc']:.4f}"
            )
            if self.task_mode == 'symreg':
                summary += f" | test_sequence_exact_match: {reduced_metrics['sequence_exact_match']:.4f}"
            print(summary)
            if plot is not None:
                if isinstance(plot, list):
                    for index, visualizer in enumerate(plot):
                        output_path = os.path.join(self.outputs_dir, f'{self.run_name}_viz_{index + 1}.png')
                        visualizer(target_array, prediction_array, save_fig=output_path if self.save_fig else None)
                else:
                    output_path = os.path.join(self.outputs_dir, f'{self.run_name}.png')
                    plot(target_array, prediction_array, save_fig=output_path if self.save_fig else None)

        return reduced_metrics, target_array, prediction_array
