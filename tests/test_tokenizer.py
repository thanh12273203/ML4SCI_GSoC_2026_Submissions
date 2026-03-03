from pathlib import Path

import numpy as np
import sympy as sp

from src.configs import TokenizerConfig
from src.utils.data import (
    ExpressionTokenizer,
    FloatTokenizer,
    Vocab,
    load_equation_records
)


CSV_PATH = Path('data/FeynmanEquations.csv')


def test_expression_tokenization_all_formulas_no_throw():
    config = TokenizerConfig(max_variables=10, int_range=64)
    records = load_equation_records(str(CSV_PATH), max_variables=config.max_variables)
    vocab = Vocab.from_config(config=config, int_range=config.int_range)
    tokenizer = ExpressionTokenizer(config=config, vocab=vocab)
    for record in records:
        tokens = tokenizer.tokenize(record)
        assert tokens[0] == '<BOS>'
        assert tokens[-1] == '<EOS>'
        assert len(tokens) > 2


def test_expression_tokenizer_deterministic_and_symbol_normalized():
    config = TokenizerConfig(max_variables=10, int_range=64)
    record = load_equation_records(str(CSV_PATH), max_variables=config.max_variables)[0]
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
    records = load_equation_records(str(CSV_PATH), max_variables=config.max_variables)[:8]
    tokenizer = ExpressionTokenizer(config=config, vocab=None)

    for record in records:
        canonical_node = tokenizer.canonicalize(record)
        canonical_tokens = tokenizer._serialize_prefix(canonical_node)
        decoded = tokenizer.decode_to_sympy(canonical_tokens)
        original = tokenizer.parse_to_sympy(record)

        assert sp.simplify(decoded - original) == 0


def test_float_roundtrip_and_zero_behavior():
    config = TokenizerConfig(mantissa_digits=4, max_exponent=20)
    tokenizer = FloatTokenizer(config)
    values = [0.0, 1.2345, -0.009876, 12345.0, -2.3e-11]

    for value in values:
        tokens = tokenizer.encode_float(value)
        decoded = tokenizer.decode_float(tokens)
        if value == 0.0:
            assert tokens == ['ZERO']
            assert decoded == 0.0
            continue

        rel_err = abs(decoded - value) / max(abs(value), 1e-12)
        
        assert rel_err < 5e-4


def test_scaling_from_domains_maps_bounds_to_unit_range():
    config = TokenizerConfig()
    tokenizer = FloatTokenizer(config)
    record = load_equation_records(str(CSV_PATH), max_variables=10)[1]
    assert record.variable_domains[0] is not None

    low, high = record.variable_domains[0]
    x = np.array([[low, low], [high, high]], dtype=np.float64)
    y = np.array([1.0, 3.0], dtype=np.float64)
    scaling = tokenizer.build_scaling(record, x=x, y=y)
    x_scaled = tokenizer.scale_x(x, scaling)

    assert np.isclose(x_scaled[0, 0], -1.0)
    assert np.isclose(x_scaled[1, 0], 1.0)
