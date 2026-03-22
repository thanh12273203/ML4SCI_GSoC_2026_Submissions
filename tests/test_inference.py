import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use('Agg')

from src.configs import TokenizerConfig
from src.utils import run_symreg_inference
from src.utils.data import ExpressionTokenizer, EquationRecord, Vocab
from src.utils.viz import (
    plot_formula_token_confusion_heatmap,
    plot_formula_token_frequency_comparison,
)


def _make_test_root() -> Path:
    root = Path('tests') / f'.tmp_inference_{uuid.uuid4().hex}'
    root.mkdir(parents=True, exist_ok=False)
    return root


def _build_vocab_and_tokenizer():
    config = TokenizerConfig(max_variables=4, int_range=8)
    vocab = Vocab.from_config(config=config, int_range=config.int_range)
    tokenizer = ExpressionTokenizer(config=config, vocab=vocab)
    return vocab, tokenizer


class _DummyTrainer:
    def __init__(self, dataset, metrics, target_array, prediction_array):
        self.task_mode = 'symreg'
        self._is_distributed = False
        self.test_loader = SimpleNamespace(dataset=dataset)
        self._metrics = metrics
        self._target_array = target_array
        self._prediction_array = prediction_array

    def evaluate(self):
        return self._metrics, self._target_array, self._prediction_array


def test_run_symreg_inference_returns_dataframe_with_readable_formulas() -> None:
    vocab, tokenizer = _build_vocab_and_tokenizer()
    records = [
        EquationRecord(
            equation_id='eq_0',
            formula_str='x + 1',
            num_variables=1,
            variable_names=['x'],
            variable_domains=[(-1.0, 1.0)],
            data_file_id='eq_0.txt',
        ),
        EquationRecord(
            equation_id='eq_1',
            formula_str='x*x',
            num_variables=1,
            variable_names=['x'],
            variable_domains=[(-1.0, 1.0)],
            data_file_id='eq_1.txt',
        ),
    ]
    dataset = SimpleNamespace(
        records=records,
        packer=SimpleNamespace(expression_tokenizer=tokenizer),
    )
    target_array = np.empty(2, dtype=object)
    target_array[0] = vocab.encode_tokens(['ADD', 'X1', 'INT_1', '<EOS>'])
    target_array[1] = vocab.encode_tokens(['MUL', 'X1', 'X1', '<EOS>'])
    prediction_array = np.empty(2, dtype=object)
    prediction_array[0] = vocab.encode_tokens(['ADD', 'X1', 'INT_1', '<EOS>'])
    prediction_array[1] = vocab.encode_tokens(['MUL', 'X1', 'INT_2', '<EOS>'])
    trainer = _DummyTrainer(
        dataset=dataset,
        metrics={
            'loss': 0.5,
            'token_acc': 0.75,
            'sequence_exact_match': 0.5,
            'generation_token_acc': 0.875,
        },
        target_array=target_array,
        prediction_array=prediction_array,
    )

    inference_df = run_symreg_inference(trainer=trainer, vocab=vocab)

    assert list(inference_df.columns) == [
        'equation_id',
        'actual_formula',
        'predicted_formula',
        'actual_formula_tokens',
        'target_tokens',
        'predicted_tokens',
        'sequence_exact_match',
        'generation_token_acc',
    ]
    assert inference_df.attrs['val_sequence_exact_match'] == 0.5
    assert inference_df.attrs['val_token_acc'] == 0.75
    assert inference_df.attrs['generation_token_acc'] == 0.875
    assert inference_df.loc[0, 'predicted_formula'] == 'X1 + 1'
    assert inference_df.loc[1, 'predicted_formula'] == '2*X1'
    assert bool(inference_df.loc[0, 'sequence_exact_match']) is True
    assert bool(inference_df.loc[1, 'sequence_exact_match']) is False
    assert inference_df.attrs['actual_formula_to_predicted_tokens']['x + 1'] == ['ADD', 'X1', 'INT_1', '<EOS>']


def test_inference_visualizations_accept_dataframe() -> None:
    root = _make_test_root()
    try:
        inference_df = run_symreg_inference(
            trainer=_DummyTrainer(
                dataset=SimpleNamespace(
                    records=[
                        EquationRecord(
                            equation_id='eq_0',
                            formula_str='x + 1',
                            num_variables=1,
                            variable_names=['x'],
                            variable_domains=[(-1.0, 1.0)],
                            data_file_id='eq_0.txt',
                        ),
                        EquationRecord(
                            equation_id='eq_1',
                            formula_str='x*x',
                            num_variables=1,
                            variable_names=['x'],
                            variable_domains=[(-1.0, 1.0)],
                            data_file_id='eq_1.txt',
                        ),
                    ],
                    packer=SimpleNamespace(expression_tokenizer=_build_vocab_and_tokenizer()[1]),
                ),
                metrics={
                    'loss': 0.5,
                    'token_acc': 0.75,
                    'sequence_exact_match': 0.5,
                    'generation_token_acc': 0.875,
                },
                target_array=np.array(
                    [
                        _build_vocab_and_tokenizer()[0].encode_tokens(['ADD', 'X1', 'INT_1', '<EOS>']),
                        _build_vocab_and_tokenizer()[0].encode_tokens(['MUL', 'X1', 'X1', '<EOS>']),
                    ],
                    dtype=object,
                ),
                prediction_array=np.array(
                    [
                        _build_vocab_and_tokenizer()[0].encode_tokens(['ADD', 'X1', 'INT_1', '<EOS>']),
                        _build_vocab_and_tokenizer()[0].encode_tokens(['MUL', 'X1', 'INT_2', '<EOS>']),
                    ],
                    dtype=object,
                ),
            ),
            vocab=_build_vocab_and_tokenizer()[0],
        )

        heatmap_path = root / 'token_heatmap.png'
        frequency_path = root / 'token_frequency.png'

        plot_formula_token_confusion_heatmap(
            inference_df=inference_df,
            save_fig=str(heatmap_path),
        )
        plot_formula_token_frequency_comparison(
            inference_df=inference_df,
            save_fig=str(frequency_path),
        )

        assert heatmap_path.exists()
        assert frequency_path.exists()
    finally:
        shutil.rmtree(root, ignore_errors=True)
