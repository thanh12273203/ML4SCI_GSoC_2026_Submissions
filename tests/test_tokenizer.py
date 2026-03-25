from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from src.configs import TokenizerConfig
from src.utils.data import (
    ExpressionTokenizer,
    FloatTokenizer,
    Vocab,
    load_equation_records
)


METADATA_PATH = Path('data/FeynmanEquations.xlsx')


def test_expression_tokenization_all_formulas_no_throw():
    config = TokenizerConfig(max_variables=10, int_range=64)
    records = load_equation_records(str(METADATA_PATH), max_variables=config.max_variables)
    vocab = Vocab.from_config(config=config, int_range=config.int_range)
    tokenizer = ExpressionTokenizer(config=config, vocab=vocab)
    for record in records:
        tokens = tokenizer.tokenize(record)
        assert tokens[0] == '<BOS>'
        assert tokens[-1] == '<EOS>'
        assert len(tokens) > 2


def test_expression_tokenizer_deterministic_and_symbol_normalized():
    config = TokenizerConfig(max_variables=10, int_range=64)
    record = load_equation_records(str(METADATA_PATH), max_variables=config.max_variables)[0]
    vocab = Vocab.from_config(config=config, int_range=config.int_range)
    tokenizer = ExpressionTokenizer(config=config, vocab=vocab)

    tokens_a = tokenizer.tokenize(record)
    tokens_b = tokenizer.tokenize(record)

    assert tokens_a == tokens_b
    disallowed = set(record.variable_names)
    for token in tokens_a:
        assert token not in disallowed


def test_expression_decode_semantic_equivalence_subset():
    config = TokenizerConfig(max_variables=10, int_range=64)
    records = load_equation_records(str(METADATA_PATH), max_variables=config.max_variables)[:8]
    tokenizer = ExpressionTokenizer(config=config, vocab=None)

    for record in records:
        canonical_node = tokenizer.canonicalize(record)
        canonical_tokens = tokenizer._serialize_prefix(canonical_node)
        decoded = tokenizer.decode_to_sympy(canonical_tokens)
        original = tokenizer.parse_to_sympy(record)
        
        assert sp.simplify(decoded - original) == 0


def test_quantile_bin_fitting_sanity():
    config = TokenizerConfig()
    tokenizer = FloatTokenizer(config=config, num_bins=8, binning_strategy='quantile')
    values = np.linspace(-3.0, 3.0, 201, dtype=np.float64) ** 3
    bin_spec = tokenizer.fit_bins(values=values)

    assert bin_spec.num_bins == 8
    assert bin_spec.strategy == 'quantile'
    assert bin_spec.edges.shape[0] == 9
    assert np.all(np.diff(bin_spec.edges) > 0.0)

    token = tokenizer.encode_binned_float(value=0.0, bin_spec=bin_spec)
    assert token.startswith('BIN_')


def test_uniform_bin_option_sanity():
    config = TokenizerConfig()
    tokenizer = FloatTokenizer(config=config, num_bins=4, binning_strategy='uniform')
    values = np.array([-2.0, -1.0, 1.0, 4.0], dtype=np.float64)
    bin_spec = tokenizer.fit_bins(values=values, strategy='uniform')
    edge_steps = np.diff(bin_spec.edges)

    assert bin_spec.strategy == 'uniform'
    assert bin_spec.num_bins == 4
    assert np.allclose(edge_steps, edge_steps[0])


def test_encode_decode_uses_bin_midpoint_approximation():
    config = TokenizerConfig()
    tokenizer = FloatTokenizer(config=config, num_bins=16, binning_strategy='quantile')
    values = np.random.default_rng(123).normal(loc=0.0, scale=1.0, size=1000)
    bin_spec = tokenizer.fit_bins(values=values)

    for value in values[:50]:
        token = tokenizer.encode_binned_float(value=float(value), bin_spec=bin_spec)
        decoded = tokenizer.decode_binned_float(token=token, bin_spec=bin_spec)

        index = int(token.split('BIN_', 1)[1])
        lower_edge = bin_spec.edges[index]
        upper_edge = bin_spec.edges[index + 1]

        assert lower_edge <= decoded <= upper_edge
        assert abs(decoded - value) <= (upper_edge - lower_edge)


def test_out_of_range_values_are_clamped_to_edge_bins():
    config = TokenizerConfig()
    tokenizer = FloatTokenizer(config=config, num_bins=6, binning_strategy='uniform')
    bin_spec = tokenizer.fit_bins(values=np.array([-1.0, 0.0, 1.0], dtype=np.float64))

    low_token = tokenizer.encode_binned_float(value=-10.0, bin_spec=bin_spec)
    high_token = tokenizer.encode_binned_float(value=10.0, bin_spec=bin_spec)

    assert low_token == 'BIN_0'
    assert high_token == 'BIN_5'

    low_value = tokenizer.decode_binned_float(token=low_token, bin_spec=bin_spec)
    high_value = tokenizer.decode_binned_float(token=high_token, bin_spec=bin_spec)
    assert low_value <= 0.0
    assert high_value >= 0.0


def test_shared_bins_vs_per_field_bins_behavior():
    config = TokenizerConfig()
    record = load_equation_records(str(METADATA_PATH), max_variables=10)[1]
    x = np.array(
        [
            [-2.0, 0.0],
            [-1.0, 10.0],
            [1.0, 30.0],
            [2.0, 40.0],
        ],
        dtype=np.float64,
    )
    y = np.array([0.1, 0.5, 0.9, 1.5], dtype=np.float64)

    shared_tokenizer = FloatTokenizer(
        config=config,
        num_bins=8,
        binning_strategy='quantile',
        use_shared_bins=True,
    )
    shared_tokenizer.build_scaling(record=record, x=x, y=y)
    assert shared_tokenizer.shared_bin_spec is not None
    assert shared_tokenizer.field_bin_specs == {}
    shared_tokens = shared_tokenizer.encode_float(0.25)
    assert shared_tokens[0].startswith('BIN_')

    per_field_tokenizer = FloatTokenizer(
        config=config,
        num_bins=8,
        binning_strategy='quantile',
        use_shared_bins=False,
    )
    per_field_tokenizer.build_scaling(record=record, x=x, y=y)
    assert per_field_tokenizer.shared_bin_spec is None
    assert 'X1' in per_field_tokenizer.field_bin_specs
    assert 'Y' in per_field_tokenizer.field_bin_specs
    per_field_tokens = per_field_tokenizer.encode_float(0.25, field_name='X1')
    assert per_field_tokens[0].startswith('BIN_')

    with pytest.raises(ValueError):
        per_field_tokenizer.encode_float(0.25)


def test_scaling_from_domains_maps_bounds_to_unit_range():
    config = TokenizerConfig()
    tokenizer = FloatTokenizer(config)
    record = load_equation_records(str(METADATA_PATH), max_variables=10)[1]
    assert record.variable_domains[0] is not None

    low, high = record.variable_domains[0]
    x = np.array([[low, low], [high, high]], dtype=np.float64)
    y = np.array([1.0, 3.0], dtype=np.float64)
    scaling = tokenizer.build_scaling(record, x=x, y=y)
    x_scaled = tokenizer.scale_x(x, scaling)
    y_scaled = tokenizer.scale_y(y, scaling)
    x_recovered = tokenizer.inverse_scale_x(x_scaled, scaling)
    y_recovered = tokenizer.inverse_scale_y(y_scaled, scaling)

    assert np.isclose(x_scaled[0, 0], -1.0)
    assert np.isclose(x_scaled[1, 0], 1.0)
    assert np.allclose(x_recovered, x)
    assert np.allclose(y_recovered, y)
