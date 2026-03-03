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
    def __init__(self, config: TokenizerConfig) -> None:
        self.config = config
        self._mantissa_scale = 10 ** (self.config.mantissa_digits - 1)
        self._mantissa_max = 10 ** self.config.mantissa_digits

    def build_scaling(
        self,
        record: EquationRecord,
        x: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        y_domain: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, object]:
        x_params = []
        for i in range(record.num_variables):
            domain = record.variable_domains[i] if i < len(record.variable_domains) else None
            if domain is not None:
                low, high = domain
            elif x is not None:
                low, high = float(np.min(x[:, i])), float(np.max(x[:, i]))
            else:
                low, high = -1.0, 1.0

            center, scale = self._center_scale(low, high)
            x_params.append({'center': center, 'scale': scale})

        if y_domain is not None:
            y_low, y_high = y_domain
        elif y is not None and len(y) > 0:
            y_low, y_high = float(np.min(y)), float(np.max(y))
        else:
            y_low, y_high = -1.0, 1.0

        y_center, y_scale = self._center_scale(y_low, y_high)

        return {'x': x_params, 'y': {'center': y_center, 'scale': y_scale}}

    def scale_x(self, x: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        params = scaling['x']
        centers = np.array([entry['center'] for entry in params], dtype=np.float64)
        scales = np.array([entry['scale'] for entry in params], dtype=np.float64)
        scales = np.maximum(scales, self.config.eps)

        return (x - centers) / scales

    def scale_y(self, y: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        y_params = scaling['y']
        center = float(y_params['center'])
        scale = max(float(y_params['scale']), self.config.eps)

        return (y - center) / scale

    def inverse_scale_x(self, x_scaled: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        params = scaling['x']
        centers = np.array([entry['center'] for entry in params], dtype=np.float64)
        scales = np.array([entry['scale'] for entry in params], dtype=np.float64)

        return x_scaled * scales + centers

    def inverse_scale_y(self, y_scaled: np.ndarray, scaling: Dict[str, object]) -> np.ndarray:
        y_params = scaling['y']
        center = float(y_params['center'])
        scale = float(y_params['scale'])

        return y_scaled * scale + center

    def encode_float(self, value: float) -> List[str]:
        if not np.isfinite(value):
            raise ValueError(f"Cannot tokenize non-finite value: {value}")
        if abs(value) <= self.config.eps:
            return ['ZERO']

        sign_token = 'SIGN_POS' if value > 0 else 'SIGN_NEG'
        abs_value = abs(float(value))
        exponent = int(math.floor(math.log10(abs_value)))
        mantissa = abs_value / (10 ** exponent)

        mantissa_int = int(round(mantissa * self._mantissa_scale))
        if mantissa_int >= self._mantissa_max:
            mantissa_int = self._mantissa_scale
            exponent += 1

        exponent = min(max(exponent, -self.config.max_exponent), self.config.max_exponent)
        mantissa_token = f'MANT_{mantissa_int:0{self.config.mantissa_digits}d}'
        exponent_token = f'EXP_{exponent}'

        return [sign_token, mantissa_token, exponent_token]

    def decode_float(self, tokens: Sequence[str]) -> float:
        if len(tokens) == 1 and tokens[0] == 'ZERO':
            return 0.0
        if len(tokens) != 3:
            raise ValueError(f"Float token sequence must have 1 or 3 tokens, got: {tokens}")

        sign = 1.0 if tokens[0] == 'SIGN_POS' else -1.0
        if tokens[0] not in {'SIGN_POS', 'SIGN_NEG'}:
            raise ValueError(f"Invalid sign token: {tokens[0]}")
        if not tokens[1].startswith('MANT_'):
            raise ValueError(f"Invalid mantissa token: {tokens[1]}")
        if not tokens[2].startswith('EXP_'):
            raise ValueError(f"Invalid exponent token: {tokens[2]}")

        mantissa_int = int(tokens[1].split('_', 1)[1])
        exponent = int(tokens[2].split('_', 1)[1])
        mantissa = mantissa_int / self._mantissa_scale

        return sign * mantissa * (10 ** exponent)

    def encode_scaled_float(self, value: float, center: float, scale: float) -> List[str]:
        denom = max(scale, self.config.eps)
        scaled = (value - center) / denom

        return self.encode_float(scaled)

    def decode_scaled_float(self, tokens: Sequence[str], center: float, scale: float) -> float:
        value = self.decode_float(tokens)

        return value * scale + center

    def _center_scale(self, low: float, high: float) -> Tuple[float, float]:
        center = 0.5 * (low + high)
        scale = max(0.5 * (high - low), self.config.eps)
        
        return center, scale
