import inspect
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List

import yaml
from torch import nn
from torch.nn.modules.loss import _Loss
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from .callbacks import BaseCallback
from .data import (
    ExpressionTokenizer,
    Vocab,
    audit_formulas,
    compute_int_range_from_report,
    load_equation_records
)
from ..configs import TokenizerConfig, TrainConfig, TransformerConfig



def get_loss_from_config(loss_config: Dict, registry: Dict) -> _Loss:
    name = loss_config['name']
    kwargs = loss_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Loss function '{name}' not found in registry.")
    
    criterion = registry[name]
    sig = inspect.signature(criterion.__init__)
    valid_args = {
        k: v for k, v in kwargs.items()
        if k in sig.parameters and k != 'self'
    }
    
    return criterion(**valid_args)


def get_optim_from_config(optim_config: Dict, registry: Dict, model: nn.Module) -> Optimizer:
    name = optim_config['name']
    kwargs = optim_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Optimizer '{name}' not found in registry.")
    
    optimizer = registry[name]
    sig = inspect.signature(optimizer.__init__)
    valid_args = {
        k: v for k, v in kwargs.items()
        if k in sig.parameters and k != 'self'
    }

    # Some optimizers (e.g. RAdam) expect tuple inputs for betas; YAML stores them as lists
    if 'betas' in valid_args and isinstance(valid_args['betas'], (list, tuple)):
        valid_args['betas'] = tuple(valid_args['betas'])

    return optimizer(model.parameters(), **valid_args)


def get_optim_wrapper_from_config(optim_wrapper_config: Dict, registry: Dict, optimizer: Optimizer) -> Optimizer:
    name = optim_wrapper_config['name']
    kwargs = optim_wrapper_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Optimizer wrapper '{name}' not found in registry.")
    
    optim_wrapper = registry[name]
    sig = inspect.signature(optim_wrapper.__init__)
    valid_args = {
        k: v for k, v in kwargs.items()
        if k in sig.parameters and k != 'self'
    }

    return optim_wrapper(optimizer, **valid_args)


def get_scheduler_from_config(scheduler_config: Dict, registry: Dict, optimizer: Optimizer) -> _LRScheduler:
    name = scheduler_config['name']
    kwargs = scheduler_config.get('kwargs', {})
    if name not in registry:
        raise ValueError(f"Scheduler '{name}' not found in registry.")
    
    scheduler = registry[name]
    sig = inspect.signature(scheduler.__init__)
    valid_args = {
        k: v for k, v in kwargs.items()
        if k in sig.parameters and k != 'self'
    }

    return scheduler(optimizer, **valid_args)


def get_callbacks_from_config(callbacks_config: List[Dict], registry: Dict) -> List[BaseCallback]:
    callbacks = []
    for cb_cfg in callbacks_config:
        name = cb_cfg['name']
        kwargs = cb_cfg.get('kwargs', {})
        if name not in registry:
            raise ValueError(f"Callback '{name}' not found in registry.")
        
        callback_cls = registry[name]
        sig = inspect.signature(callback_cls.__init__)
        valid_args = {
            k: v for k, v in kwargs.items()
            if k in sig.parameters and k != 'self'
        }

        callbacks.append(callback_cls(**valid_args))
    
    return callbacks


def load_yaml_config(path: str) -> Dict[str, Any]:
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


def load_tokenizer_config(data_config: Dict[str, Any], seed: int) -> TokenizerConfig:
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


def load_or_build_vocab(
    vocab_path: str,
    tokenizer_config: TokenizerConfig,
    metadata_path: str,
    built_by: str
) -> Vocab:
    resolved_vocab_path = Path(vocab_path)
    if resolved_vocab_path.exists():
        return Vocab.load(str(resolved_vocab_path))

    records = load_equation_records(metadata_path, max_variables=tokenizer_config.max_variables)
    tokenizer = ExpressionTokenizer(config=tokenizer_config, vocab=None)
    formula_report = audit_formulas(records=records, tokenizer=tokenizer, fail_on_error=True)
    int_range = compute_int_range_from_report(formula_report, tokenizer_config.int_range)
    vocab = Vocab.from_config(tokenizer_config, int_range=int_range)
    vocab.save(str(resolved_vocab_path), metadata={'built_by': built_by})
    return vocab


def build_model_config(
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


def build_train_config(train_config_dict: Dict[str, Any]) -> TrainConfig:
    valid_keys = {field.name for field in fields(TrainConfig)}
    filtered_config = {
        key: value
        for key, value in train_config_dict.items()
        if key in valid_keys
    }
    return TrainConfig.from_dict(filtered_config)
