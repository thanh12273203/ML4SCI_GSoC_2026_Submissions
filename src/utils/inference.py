from collections import OrderedDict
from typing import Any, List, Sequence

import pandas as pd
import sympy as sp

from .data import Vocab


def decode_formula_token_ids(
    token_ids: Sequence[int],
    vocab: Vocab,
) -> List[str]:
    """
    Decode formula token ids to token strings.

    Parameters
    ----------
    token_ids: Sequence[int]
        Token ids representing a serialized formula sequence.
    vocab: Vocab
        Vocabulary used for decoding.

    Returns
    -------
    List[str]
        Decoded formula tokens including a terminal `<EOS>` when present.
    """
    return list(
        vocab.decode_sequence(
            ids=token_ids,
            stop_tokens=('<EOS>',),
            skip_tokens=('<PAD>',),
            include_stop_token=True,
        )
    )


def decode_formula_tokens_to_sympy_text(
    tokens: Sequence[str],
    expression_tokenizer: Any,
) -> str:
    """
    Convert serialized formula tokens to a readable SymPy-style infix string.

    Parameters
    ----------
    tokens: Sequence[str]
        Serialized formula tokens.
    expression_tokenizer: Any
        Tokenizer exposing `decode_to_sympy(...)`.

    Returns
    -------
    str
        Readable infix expression string, or an invalid-expression placeholder.
    """
    try:
        expression = expression_tokenizer.decode_to_sympy(tokens)
        return sp.sstr(expression)
    except Exception:
        return '<invalid prediction>'


def _per_sequence_generation_token_accuracy(
    target_tokens: Sequence[str],
    predicted_tokens: Sequence[str],
) -> float:
    token_matches = 0
    token_total = 0
    max_length = max(len(target_tokens), len(predicted_tokens))
    for position in range(max_length):
        target_token = target_tokens[position] if position < len(target_tokens) else '<MISSING_TARGET>'
        predicted_token = predicted_tokens[position] if position < len(predicted_tokens) else '<MISSING_PREDICTION>'
        if target_token == predicted_token:
            token_matches += 1
        token_total += 1

    return (token_matches / token_total) if token_total > 0 else 0.0


def run_symreg_inference(
    trainer: Any,
    vocab: Vocab,
) -> pd.DataFrame:
    """
    Run symbolic-regression inference on the trainer test set.

    Parameters
    ----------
    trainer: Any
        Trainer-like object with `evaluate()` and a configured `test_loader`.
        This utility expects the symbolic-regression evaluation contract used by
        `LLMTrainer`.
    vocab: Vocab
        Vocabulary used to decode generated token ids.

    Returns
    -------
    pd.DataFrame
        One row per test equation with readable formulas, serialized tokens,
        and per-formula generation diagnostics. Aggregate metrics and auxiliary
        mappings are stored in `DataFrame.attrs`.
    """
    if getattr(trainer, '_is_distributed', False):
        raise NotImplementedError(
            "run_symreg_inference currently expects single-process evaluation so record order matches predictions."
        )
    if getattr(trainer, 'task_mode', None) != 'symreg':
        raise ValueError("run_symreg_inference requires a trainer in task_mode='symreg'.")
    if getattr(trainer, 'test_loader', None) is None:
        raise ValueError('trainer.test_loader is not configured.')

    metrics, target_array, prediction_array = trainer.evaluate()
    dataset = trainer.test_loader.dataset
    if not hasattr(dataset, 'records'):
        raise ValueError('trainer.test_loader.dataset must expose records for inference decoding.')
    if not hasattr(dataset, 'packer') or not hasattr(dataset.packer, 'expression_tokenizer'):
        raise ValueError('trainer test dataset must expose packer.expression_tokenizer.')

    records = list(dataset.records)
    target_sequences = target_array.tolist()
    prediction_sequences = prediction_array.tolist()
    if len(records) != len(target_sequences) or len(records) != len(prediction_sequences):
        raise ValueError(
            'The number of test records does not match the number of generated sequences.'
        )

    expression_tokenizer = dataset.packer.expression_tokenizer
    rows = []
    predictions_by_formula = OrderedDict()

    for record, target_ids, prediction_ids in zip(records, target_sequences, prediction_sequences):
        actual_formula_tokens = expression_tokenizer.tokenize(record)
        target_tokens = decode_formula_token_ids(target_ids, vocab)
        predicted_tokens = decode_formula_token_ids(prediction_ids, vocab)
        predicted_formula = decode_formula_tokens_to_sympy_text(
            tokens=predicted_tokens,
            expression_tokenizer=expression_tokenizer,
        )

        formula_key = record.formula_str
        if formula_key in predictions_by_formula:
            formula_key = f'{record.formula_str} [{record.equation_id}]'
        predictions_by_formula[formula_key] = predicted_tokens

        rows.append(
            {
                'equation_id': record.equation_id,
                'actual_formula': record.formula_str,
                'predicted_formula': predicted_formula,
                'actual_formula_tokens': actual_formula_tokens,
                'target_tokens': target_tokens,
                'predicted_tokens': predicted_tokens,
                'sequence_exact_match': list(target_tokens) == list(predicted_tokens),
                'generation_token_acc': _per_sequence_generation_token_accuracy(
                    target_tokens=target_tokens,
                    predicted_tokens=predicted_tokens,
                ),
            }
        )

    inference_df = pd.DataFrame(rows)
    inference_df.attrs['metrics'] = dict(metrics)
    inference_df.attrs['val_sequence_exact_match'] = float(metrics.get('sequence_exact_match', 0.0))
    inference_df.attrs['val_token_acc'] = float(metrics.get('token_acc', 0.0))
    inference_df.attrs['generation_token_acc'] = float(metrics.get('generation_token_acc', 0.0))
    inference_df.attrs['actual_formula_to_predicted_tokens'] = predictions_by_formula
    return inference_df
