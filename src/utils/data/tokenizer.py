import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp

from .vocab import EquationRecord, Vocab
from ...configs import TokenizerConfig


@dataclass(frozen=True)
class PrefixNode:
    token: str
    children: Tuple['PrefixNode', ...] = ()


@dataclass(frozen=True)
class BinSpec:
    """
    Container for histogram-bin metadata used by float tokenization.

    Parameters
    ----------
    edges: np.ndarray
        Strictly increasing 1D bin edges with length `num_bins + 1`.
    num_bins: int
        Number of bins.
    strategy: str
        Binning strategy name, e.g. `quantile` or `uniform`.
    fitted_on: Optional[str]
        Free-form provenance text describing which values were used to fit bins.
    """
    edges: np.ndarray
    num_bins: int
    strategy: str
    fitted_on: Optional[str] = None


class ExpressionTokenizer:
    def __init__(self, config: TokenizerConfig, vocab: Optional[Vocab] = None) -> None:
        self.config = config
        self.vocab = vocab

        self.function_name_to_token = {
            'sqrt': 'SQRT',
            'exp': 'EXP',
            'log': 'LOG',
            'sin': 'SIN',
            'cos': 'COS',
            'tan': 'TAN',
            'asin': 'ASIN',
            'arcsin': 'ASIN',
            'acos': 'ACOS',
            'arccos': 'ACOS',
            'atan': 'ATAN',
            'arctan': 'ATAN',
            'tanh': 'TANH',
            'Abs': 'ABS',
        }
        self.token_function_map = {
            'SQRT': sp.sqrt,
            'EXP': sp.exp,
            'LOG': sp.log,
            'SIN': sp.sin,
            'COS': sp.cos,
            'TAN': sp.tan,
            'ASIN': sp.asin,
            'ACOS': sp.acos,
            'ATAN': sp.atan,
            'TANH': sp.tanh,
            'ABS': sp.Abs,
        }

    def _sympy_locals(self, record: EquationRecord) -> Dict[str, sp.Expr]:
        locals_dict = {
            'sqrt': sp.sqrt,
            'exp': sp.exp,
            'log': sp.log,
            'sin': sp.sin,
            'cos': sp.cos,
            'tan': sp.tan,
            'asin': sp.asin,
            'arcsin': sp.asin,
            'acos': sp.acos,
            'arccos': sp.acos,
            'atan': sp.atan,
            'arctan': sp.atan,
            'tanh': sp.tanh,
            'Abs': sp.Abs,
            'pi': sp.pi,
            'E': sp.E,
        }
        for var_name in record.variable_names:
            locals_dict[var_name] = sp.Symbol(var_name)

        return locals_dict

    def parse_to_sympy(self, record: EquationRecord) -> sp.Expr:
        expr = sp.sympify(record.formula_str, locals=self._sympy_locals(record))
        symbol_mapping = {
            sp.Symbol(var_name): sp.Symbol(f'X{i}')
            for i, var_name in enumerate(record.variable_names, start=1)
        }
        expr = expr.xreplace(symbol_mapping)
        allowed_symbols = {f'X{i}' for i in range(1, record.num_variables + 1)}
        unknown_symbols = sorted(
            symbol.name for symbol in expr.free_symbols if symbol.name not in allowed_symbols
        )
        if unknown_symbols:
            raise ValueError(
                f"Unknown symbols after normalization in equation {record.equation_id}: {unknown_symbols}"
            )
        
        return expr

    def canonicalize(self, record: EquationRecord) -> PrefixNode:
        expr = self.parse_to_sympy(record)
        return self._sympy_to_node(expr)

    def tokenize(self, record: EquationRecord) -> List[str]:
        node = self.canonicalize(record)
        tokens = ['<BOS>'] + self._serialize_prefix(node) + ['<EOS>']
        if self.vocab is not None:
            missing = self.vocab.unknown_tokens(tokens)
            if missing:
                raise ValueError(
                    f"Tokenizer produced tokens not found in vocab for equation {record.equation_id}: {missing[:10]}"
                )
            
        return tokens

    def encode(self, record: EquationRecord) -> List[int]:
        if self.vocab is None:
            raise ValueError("encode() requires a Vocab instance")
        
        return self.vocab.encode_tokens(self.tokenize(record))

    def decode_to_sympy(self, tokens: Sequence[str]) -> sp.Expr:
        stripped = [token for token in tokens if token not in {'<BOS>', '<EOS>'}]
        expr, next_idx = self._parse_prefix(stripped, 0)
        if next_idx != len(stripped):
            raise ValueError("Unused trailing tokens in prefix sequence")
        
        return expr

    def _parse_prefix(self, tokens: Sequence[str], index: int) -> Tuple[sp.Expr, int]:
        if index >= len(tokens):
            raise ValueError("Unexpected end of token stream")

        token = tokens[index]
        arity_map = {
            'ADD': 2,
            'MUL': 2,
            'POW': 2,
            'NEG': 1,
            'SQRT': 1,
            'EXP': 1,
            'LOG': 1,
            'SIN': 1,
            'COS': 1,
            'TAN': 1,
            'ASIN': 1,
            'ACOS': 1,
            'ATAN': 1,
            'TANH': 1,
            'ABS': 1,
        }

        if token in arity_map:
            args = []
            next_index = index + 1
            for _ in range(arity_map[token]):
                child_expr, next_index = self._parse_prefix(tokens, next_index)
                args.append(child_expr)

            return self._build_sympy_from_op(token, args), next_index

        if token == 'PI':
            return sp.pi, index + 1
        if token == 'E':
            return sp.E, index + 1
        if token.startswith('X'):
            return sp.Symbol(token), index + 1
        if token.startswith('INT_'):
            raw_value = token.split('INT_', 1)[1]
            return sp.Integer(int(raw_value)), index + 1

        raise ValueError(f"Cannot parse token in expression decoder: {token}")

    def _build_sympy_from_op(self, token: str, args: Sequence[sp.Expr]) -> sp.Expr:
        if token == 'ADD':
            return args[0] + args[1]
        if token == 'MUL':
            return args[0] * args[1]
        if token == 'POW':
            return args[0] ** args[1]
        if token == 'NEG':
            return -args[0]
        if token in self.token_function_map:
            return self.token_function_map[token](*args)
        
        raise ValueError(f"Unsupported operator token: {token}")

    def _serialize_prefix(self, node: PrefixNode) -> List[str]:
        tokens = [node.token]
        for child in node.children:
            tokens.extend(self._serialize_prefix(child))

        return tokens

    def _sympy_to_node(self, expr: sp.Expr) -> PrefixNode:
        if expr == sp.pi:
            return PrefixNode('PI')
        if expr == sp.E:
            return PrefixNode('E')

        if isinstance(expr, sp.Symbol):
            token = str(expr)
            if not token.startswith('X'):
                raise ValueError(f"Unknown symbol token after normalization: {token}")
            
            return PrefixNode(token)

        if isinstance(expr, sp.Integer):
            return PrefixNode(f'INT_{int(expr)}')

        if isinstance(expr, sp.Rational):
            numerator = PrefixNode(f'INT_{int(expr.p)}')
            denominator = PrefixNode(f'INT_{int(expr.q)}')
            return PrefixNode(
                'MUL',
                (
                    numerator,
                    PrefixNode('POW', (denominator, PrefixNode('INT_-1'))),
                ),
            )

        if expr.is_Float:
            rational = sp.Rational(str(expr))
            return self._sympy_to_node(rational)
        if expr.is_Add:
            return self._convert_add(expr)
        if expr.is_Mul:
            return self._convert_mul(expr)

        if expr.is_Pow:
            base, exponent = expr.args
            if exponent == sp.Rational(1, 2):
                return PrefixNode('SQRT', (self._sympy_to_node(base),))
            
            return PrefixNode('POW', (self._sympy_to_node(base), self._sympy_to_node(exponent)))

        fn_name = expr.func.__name__
        if fn_name in self.function_name_to_token:
            token = self.function_name_to_token[fn_name]
            if len(expr.args) != 1:
                raise ValueError(f"Unsupported arity for function {token}: {len(expr.args)}")
            
            return PrefixNode(token, (self._sympy_to_node(expr.args[0]),))

        raise ValueError(f"Unsupported expression node: {expr.func}")

    def _convert_add(self, expr: sp.Expr) -> PrefixNode:
        children = []
        for arg in expr.args:
            if (not arg.is_Number) and arg.could_extract_minus_sign():
                child = PrefixNode('NEG', (self._sympy_to_node(-arg),))
            else:
                child = self._sympy_to_node(arg)

            if self.config.flatten_associative_ops and child.token == 'ADD':
                children.extend(child.children)
            else:
                children.append(child)

        children.sort(key=self._node_sort_key)
        return self._fold_associative('ADD', children)

    def _convert_mul(self, expr: sp.Expr) -> PrefixNode:
        sign = -1 if (not expr.is_Number and expr.could_extract_minus_sign()) else 1
        positive_expr = -expr if sign < 0 else expr

        children = []
        for arg in positive_expr.args:
            child = self._sympy_to_node(arg)
            if self.config.flatten_associative_ops and child.token == 'MUL':
                children.extend(child.children)
            else:
                children.append(child)

        children.sort(key=self._node_sort_key)
        node = self._fold_associative('MUL', children)
        if sign < 0:
            return PrefixNode('NEG', (node,))
        
        return node

    def _fold_associative(self, op: str, children: Sequence[PrefixNode]) -> PrefixNode:
        if len(children) == 0:
            if op == 'ADD':
                return PrefixNode('INT_0')
            
            return PrefixNode('INT_1')
        if len(children) == 1:
            return children[0]

        node = PrefixNode(op, (children[0], children[1]))
        for child in children[2:]:
            node = PrefixNode(op, (node, child))

        return node

    def _node_sort_key(self, node: PrefixNode) -> str:
        return ' '.join(self._serialize_prefix(node))


class FloatTokenizer:
    """
    Histogram-based float tokenizer for encoder numeric values.

    Quantile binning is the default because sampled function-table values are
    often highly skewed after scaling. Quantile bins allocate more tokens to
    dense value regions and avoid wasting vocabulary on near-empty ranges.
    """
    def __init__(
        self,
        config: TokenizerConfig,
        num_bins: Optional[int] = None,
        binning_strategy: Optional[str] = None,
        use_shared_bins: Optional[bool] = None,
        keep_zero_token: Optional[bool] = None,
        epsilon: Optional[float] = None,
    ) -> None:
        self.config = config
        self.num_bins = int(num_bins if num_bins is not None else getattr(config, 'num_bins', 64))
        self.binning_strategy = str(
            binning_strategy
            if binning_strategy is not None
            else getattr(config, 'binning_strategy', 'quantile')
        )
        self.use_shared_bins = bool(
            use_shared_bins if use_shared_bins is not None else getattr(config, 'use_shared_bins', True)
        )
        self.keep_zero_token = bool(
            keep_zero_token
            if keep_zero_token is not None
            else getattr(config, 'keep_zero_token', False)
        )
        self.epsilon = float(epsilon if epsilon is not None else getattr(config, 'eps', 1e-12))

        if self.num_bins < 2:
            raise ValueError("num_bins must be at least 2 for histogram tokenization")
        if self.binning_strategy not in {'quantile', 'uniform'}:
            raise ValueError(
                f"Unsupported binning_strategy '{self.binning_strategy}'. Use 'quantile' or 'uniform'."
            )
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be > 0")

        self._shared_bin_spec: Optional[BinSpec] = None
        self._field_bin_specs: Dict[str, BinSpec] = {}

    @property
    def shared_bin_spec(self) -> Optional[BinSpec]:
        return self._shared_bin_spec

    @property
    def field_bin_specs(self) -> Dict[str, BinSpec]:
        return dict(self._field_bin_specs)

    def build_scaling(
        self,
        record: EquationRecord,
        x: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        y_domain: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, object]:
        """
        Build per-variable scaling parameters and optionally fit bins.
        """

        x_params = []
        for var_index in range(record.num_variables):
            domain = record.variable_domains[var_index] if var_index < len(record.variable_domains) else None
            if domain is not None:
                low, high = domain
            elif x is not None and x.shape[1] > var_index:
                low = float(np.min(x[:, var_index]))
                high = float(np.max(x[:, var_index]))
            else:
                low, high = -1.0, 1.0

            center, scale = self._center_scale(low, high)
            x_params.append({'center': center, 'scale': scale})

        if y_domain is not None:
            y_low, y_high = y_domain
        elif y is not None and y.size > 0:
            y_low = float(np.min(y))
            y_high = float(np.max(y))
        else:
            y_low, y_high = -1.0, 1.0

        y_center, y_scale = self._center_scale(y_low, y_high)
        scaling = {'x': x_params, 'y': {'center': y_center, 'scale': y_scale}}

        if x is not None and y is not None and x.size > 0 and y.size > 0:
            x_scaled = self.scale_x(x, scaling)
            y_scaled = self.scale_y(y, scaling)
            self.fit_from_scaled_values(x_scaled=x_scaled, y_scaled=y_scaled, record=record)

        return scaling

    def fit_bins(
        self,
        values: np.ndarray,
        strategy: Optional[str] = None,
        num_bins: Optional[int] = None,
        fitted_on: Optional[str] = None,
    ) -> BinSpec:
        """
        Fit histogram bin edges for numeric tokenization.

        Parameters
        ----------
        values: np.ndarray
            Values used to fit bins.
        strategy: Optional[str]
            One of `quantile` or `uniform`. Defaults to tokenizer strategy.
        num_bins: Optional[int]
            Number of bins. Defaults to tokenizer `num_bins`.
        fitted_on: Optional[str]
            Optional provenance tag.

        Returns
        -------
        BinSpec
            Bin specification with strictly increasing edges.
        """
        effective_strategy = (
            self.binning_strategy if strategy is None else str(strategy)
        )
        effective_num_bins = self.num_bins if num_bins is None else int(num_bins)
        if effective_num_bins < 2:
            raise ValueError("num_bins must be at least 2")
        if effective_strategy not in {'quantile', 'uniform'}:
            raise ValueError(
                f"Unsupported binning strategy '{effective_strategy}'. Use 'quantile' or 'uniform'."
            )

        values_array = np.asarray(values, dtype=np.float64).reshape(-1)
        finite_values = values_array[np.isfinite(values_array)]
        if finite_values.size == 0:
            finite_values = np.array([0.0], dtype=np.float64)

        if effective_strategy == 'quantile':
            edges = self._fit_quantile_edges(finite_values, effective_num_bins)
        else:
            edges = self._fit_uniform_edges(finite_values, effective_num_bins)

        return BinSpec(
            edges=edges,
            num_bins=effective_num_bins,
            strategy=effective_strategy,
            fitted_on=fitted_on,
        )

    def fit_from_scaled_values(
        self,
        x_scaled: np.ndarray,
        y_scaled: np.ndarray,
        record: Optional[EquationRecord] = None,
    ) -> None:
        """
        Fit and store active bin specs from scaled equation samples.
        """
        x_array = np.asarray(x_scaled, dtype=np.float64)
        y_array = np.asarray(y_scaled, dtype=np.float64).reshape(-1)
        fitted_tag = 'scaled_values' if record is None else f'equation:{record.equation_id}'

        if self.use_shared_bins:
            merged_values = np.concatenate([x_array.reshape(-1), y_array])
            self._shared_bin_spec = self.fit_bins(values=merged_values, fitted_on=fitted_tag)
            self._field_bin_specs = {}
            return

        field_specs = {}
        for var_index in range(x_array.shape[1]):
            field_name = f'X{var_index + 1}'
            field_specs[field_name] = self.fit_bins(
                values=x_array[:, var_index],
                fitted_on=f'{fitted_tag}:{field_name}',
            )

        field_specs['Y'] = self.fit_bins(values=y_array, fitted_on=f'{fitted_tag}:Y')
        self._field_bin_specs = field_specs
        self._shared_bin_spec = None

    def scale_x(self, x: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        params = scaling['x']
        centers = np.array([entry['center'] for entry in params], dtype=np.float64)
        scales = np.array([entry['scale'] for entry in params], dtype=np.float64)
        scales = np.maximum(scales, self.epsilon)
        return (np.asarray(x, dtype=np.float64) - centers) / scales

    def scale_y(self, y: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        y_params = scaling['y']
        center = float(y_params['center'])
        scale = max(float(y_params['scale']), self.epsilon)
        return (np.asarray(y, dtype=np.float64) - center) / scale

    def inverse_scale_x(self, x_scaled: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        params = scaling['x']
        centers = np.array([entry['center'] for entry in params], dtype=np.float64)
        scales = np.array([entry['scale'] for entry in params], dtype=np.float64)
        return np.asarray(x_scaled, dtype=np.float64) * scales + centers

    def inverse_scale_y(self, y_scaled: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        y_params = scaling['y']
        center = float(y_params['center'])
        scale = float(y_params['scale'])
        return np.asarray(y_scaled, dtype=np.float64) * scale + center

    def encode_binned_float(self, value: float, bin_spec: BinSpec) -> str:
        """
        Encode one value into a single `BIN_k` token.
        """
        if not np.isfinite(value):
            raise ValueError(f"Cannot tokenize non-finite value: {value}")
        if self.keep_zero_token and abs(float(value)) <= self.epsilon:
            return 'ZERO'

        bin_index = self._value_to_bin_index(float(value), bin_spec)
        return f'BIN_{bin_index}'

    def decode_binned_float(self, token: str, bin_spec: BinSpec) -> float:
        """
        Decode a `BIN_k` token to the midpoint of that bin.
        """
        if token == 'ZERO' and self.keep_zero_token:
            return 0.0

        bin_index = self._parse_bin_token(token)
        if bin_index >= bin_spec.num_bins:
            raise ValueError(
                f"Bin token index {bin_index} exceeds fitted bin count {bin_spec.num_bins}"
            )

        lower_edge = float(bin_spec.edges[bin_index])
        upper_edge = float(bin_spec.edges[bin_index + 1])
        return 0.5 * (lower_edge + upper_edge)

    def encode_float(
        self,
        value: float,
        bin_spec: Optional[BinSpec] = None,
        field_name: Optional[str] = None,
    ) -> List[str]:
        """
        Encode one float value to tokens using histogram bins by default.
        """
        if self.keep_zero_token and abs(float(value)) <= self.epsilon:
            return ['ZERO']

        resolved_spec = self._resolve_bin_spec(bin_spec=bin_spec, field_name=field_name)
        return [self.encode_binned_float(value=float(value), bin_spec=resolved_spec)]

    def decode_float(
        self,
        tokens: Sequence[str],
        bin_spec: Optional[BinSpec] = None,
        field_name: Optional[str] = None,
    ) -> float:
        """
        Decode tokens to approximate float value.
        """
        if len(tokens) == 1 and tokens[0] == 'ZERO' and self.keep_zero_token:
            return 0.0
        if len(tokens) != 1:
            raise ValueError(f"Float token sequence must have 1 token, got: {tokens}")

        resolved_spec = self._resolve_bin_spec(bin_spec=bin_spec, field_name=field_name)
        return self.decode_binned_float(token=tokens[0], bin_spec=resolved_spec)

    def encode_scaled_float(
        self,
        value: float,
        center: float,
        scale: float,
        bin_spec: Optional[BinSpec] = None,
        field_name: Optional[str] = None,
    ) -> List[str]:
        denom = max(float(scale), self.epsilon)
        scaled = (float(value) - float(center)) / denom
        return self.encode_float(value=scaled, bin_spec=bin_spec, field_name=field_name)

    def decode_scaled_float(
        self,
        tokens: Sequence[str],
        center: float,
        scale: float,
        bin_spec: Optional[BinSpec] = None,
        field_name: Optional[str] = None,
    ) -> float:
        value = self.decode_float(tokens=tokens, bin_spec=bin_spec, field_name=field_name)
        return value * float(scale) + float(center)

    def _center_scale(self, low: float, high: float) -> Tuple[float, float]:
        center = 0.5 * (float(low) + float(high))
        scale = max(0.5 * (float(high) - float(low)), self.epsilon)
        return center, scale

    def _fit_quantile_edges(self, values: np.ndarray, num_bins: int) -> np.ndarray:
        quantile_points = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)
        edges = np.quantile(values, quantile_points)
        return self._ensure_strictly_increasing_edges(np.asarray(edges, dtype=np.float64))

    def _fit_uniform_edges(self, values: np.ndarray, num_bins: int) -> np.ndarray:
        low = float(np.min(values))
        high = float(np.max(values))
        if math.isclose(low, high, rel_tol=0.0, abs_tol=self.epsilon):
            delta = max(abs(low), 1.0) * self.epsilon
            low -= delta
            high += delta

        edges = np.linspace(low, high, num_bins + 1, dtype=np.float64)
        return self._ensure_strictly_increasing_edges(edges)

    def _ensure_strictly_increasing_edges(self, edges: np.ndarray) -> np.ndarray:
        if edges.ndim != 1:
            raise ValueError("Bin edges must be a 1D array")
        if edges.size < 3:
            raise ValueError("Bin edges must contain at least 3 values (2 bins)")
        if not np.all(np.isfinite(edges)):
            raise ValueError("Bin edges contain non-finite values")

        fixed_edges = np.maximum.accumulate(np.asarray(edges, dtype=np.float64))
        min_step = max(self.epsilon, float(np.finfo(np.float64).eps))
        for edge_index in range(1, fixed_edges.size):
            if fixed_edges[edge_index] <= fixed_edges[edge_index - 1]:
                fixed_edges[edge_index] = fixed_edges[edge_index - 1] + min_step

        return fixed_edges

    def _value_to_bin_index(self, value: float, bin_spec: BinSpec) -> int:
        if not np.isfinite(value):
            raise ValueError(f"Cannot bin non-finite value: {value}")

        raw_index = int(np.searchsorted(bin_spec.edges, value, side='right') - 1)
        return max(0, min(raw_index, bin_spec.num_bins - 1))

    def _parse_bin_token(self, token: str) -> int:
        if not token.startswith('BIN_'):
            raise ValueError(f"Invalid bin token: {token}")
        
        raw_index = token.split('BIN_', 1)[1]
        if raw_index == '' or not raw_index.lstrip('-').isdigit():
            raise ValueError(f"Invalid bin token index: {token}")

        bin_index = int(raw_index)
        if bin_index < 0:
            raise ValueError(f"Negative bin token index is invalid: {token}")

        return bin_index

    def _resolve_bin_spec(
        self,
        bin_spec: Optional[BinSpec],
        field_name: Optional[str],
    ) -> BinSpec:
        if bin_spec is not None:
            return bin_spec

        if self.use_shared_bins:
            if self._shared_bin_spec is None:
                raise ValueError(
                    "No shared bin spec is fitted. Call fit_bins() or build_scaling() with samples first."
                )

            return self._shared_bin_spec

        if field_name is None:
            raise ValueError(
                "Per-field bins are enabled, but no field_name was provided to resolve a bin spec."
            )
        if field_name not in self._field_bin_specs:
            raise ValueError(
                f"No fitted bin spec found for field '{field_name}'. Call fit_from_scaled_values() first."
            )

        return self._field_bin_specs[field_name]
