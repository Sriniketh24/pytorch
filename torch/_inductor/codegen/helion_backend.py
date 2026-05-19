from __future__ import annotations

import contextlib
import hashlib
import math
import re
from typing import Any, TYPE_CHECKING

import torch
from torch.utils._ordered_set import OrderedSet

from .. import config
from ..utils import get_fused_kernel_name, get_kernel_metadata, IndentedBuffer
from ..virtualized import V
from .common import BackendFeature, CSEVariable, DeferredLine, OpOverrides, RemovedArg
from .simd import SIMDKernel, SIMDScheduling

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import sympy

    from ..ir import IRNode
    from ..scheduler import BaseSchedulerNode
    from .simd_kernel_features import SIMDKernelFeatures


def _is_reduction_prefix(prefix: str) -> bool:
    from .simd import prefix_is_reduction

    return prefix_is_reduction(prefix)


class HelionKernelWrapper:
    def __init__(self, kernel_fn: Callable[..., Any]):
        self.kernel_fn = kernel_fn

    def run(self, *args: Any, **kwargs: Any) -> Any:
        return self.kernel_fn(*args)


def _make_unary_torch_override(name, prefix="torch"):
    """Create a unary static method returning f'{prefix}.{name}({x})'."""

    @staticmethod  # type: ignore[misc]
    def fn(x):
        return f"{prefix}.{name}({x})"

    fn.__name__ = name
    return fn


def _make_binary_torch_override(name, prefix="torch"):
    """Create a binary static method returning f'{prefix}.{name}({a}, {b})'."""

    @staticmethod  # type: ignore[misc]
    def fn(a, b):
        return f"{prefix}.{name}({a}, {b})"

    fn.__name__ = name
    return fn


# Simple unary ops: method_name maps to torch.{method_name}(x)
_UNARY_TORCH_OPS = [
    "sin", "cos", "tan", "sinh", "cosh", "tanh",
    "asin", "acos", "atan",
    "exp", "exp2", "expm1",
    "log", "log2", "log10", "log1p",
    "sqrt", "rsqrt", "abs",
    "sigmoid", "relu",
    "floor", "ceil", "trunc", "round", "sign",
    "reciprocal",
    "erf", "erfc", "erfinv", "lgamma",
    "isnan", "isinf", "isfinite",
    "signbit", "logical_not", "digamma",
]  # noqa: B950

# Simple binary ops: method_name maps to torch.{method_name}(a, b)
_BINARY_TORCH_OPS = [
    "maximum", "minimum", "pow", "atan2", "fmod", "remainder",
    "logical_and", "logical_or", "nextafter",
]

# Unary torch.special ops: method_name maps to torch.special.{method_name}(x)
_SPECIAL_UNARY_OPS = [
    "i0", "i0e", "i1", "i1e",
    "ndtr", "ndtri", "log_ndtr", "erfcx",
    "bessel_j0", "bessel_j1", "bessel_y0", "bessel_y1",
    "modified_bessel_i0", "modified_bessel_i1",
    "modified_bessel_k0", "modified_bessel_k1",
    "scaled_modified_bessel_k0", "scaled_modified_bessel_k1",
    "spherical_bessel_j0", "airy_ai",
]

# Binary torch.special ops: method_name maps to torch.special.{method_name}(a, b)
_SPECIAL_BINARY_OPS = [
    "gammainc", "gammaincc", "polygamma", "zeta",
    "chebyshev_polynomial_t", "chebyshev_polynomial_u",
    "chebyshev_polynomial_v", "chebyshev_polynomial_w",
    "legendre_polynomial_p",
    "shifted_chebyshev_polynomial_t", "shifted_chebyshev_polynomial_u",
    "shifted_chebyshev_polynomial_v", "shifted_chebyshev_polynomial_w",
    "hermite_polynomial_h", "hermite_polynomial_he",
    "laguerre_polynomial_l",
]

# Renamed ops: method_name -> torch_function_name (all under torch.special)
_RENAMED_BINARY_OPS = {
    "igamma": "gammainc",
    "igammac": "gammaincc",
}


class HelionKernelOverrides(OpOverrides):
    @staticmethod
    def where(cond, a, b):
        return f"torch.where({cond}, {a}, {b})"

    @staticmethod
    def masked(mask, body, other):
        result = body()
        if isinstance(other, float):
            if math.isnan(other):
                other_str = "float('nan')"
            elif math.isinf(other):
                other_str = "float('inf')" if other > 0 else "float('-inf')"
            else:
                other_str = repr(other)
        else:
            other_str = repr(other)
        return f"torch.where({mask}, {result}, {other_str})"

    @staticmethod
    def to_dtype(x, dtype, src_dtype=None, use_compute_types=True):
        if use_compute_types and dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        return f"({x}).to({_torch_dtype_str(dtype)})"

    @staticmethod
    def to_dtype_bitcast(x, dtype, src_dtype):
        return f"({x}).view({_torch_dtype_str(dtype)})"

    @staticmethod
    def constant(value, dtype):
        # Wrap constants as 0-dim tensors; store() expands them to the output
        # tile shape so Pallas can handle the assignment.
        if dtype in (torch.float16, torch.bfloat16):
            dtype = torch.float32
        kernel = V.kernel
        dtype_str = _torch_dtype_str(dtype)
        if kernel._scalar_as_1d:
            if isinstance(value, float):
                if math.isnan(value):
                    return f"torch.tensor([float('nan')], dtype={dtype_str})"
                if math.isinf(value):
                    val = "float('inf')" if value > 0 else "float('-inf')"
                    return f"torch.tensor([{val}], dtype={dtype_str})"
            return f"torch.tensor([{repr(value)}], dtype={dtype_str})"
        if isinstance(value, float):
            if math.isnan(value):
                expr = f"torch.scalar_tensor(float('nan'), dtype={dtype_str})"
            elif math.isinf(value):
                val = "float('inf')" if value > 0 else "float('-inf')"
                expr = f"torch.scalar_tensor({val}, dtype={dtype_str})"
            else:
                expr = f"torch.scalar_tensor({repr(value)}, dtype={dtype_str})"
        elif isinstance(value, bool):
            expr = f"torch.scalar_tensor({repr(value)}, dtype={dtype_str})"
        elif isinstance(value, int):
            expr = f"torch.scalar_tensor({repr(value)}, dtype={dtype_str})"
        else:
            expr = repr(value)
        kernel._scalar_constant_exprs.add(expr)
        return expr

    @staticmethod
    def index_expr(expr, dtype):
        if expr.is_number:
            return repr(int(expr))
        # Try to evaluate to a concrete value using known shape bindings
        try:
            val = int(expr)
            return repr(val)
        except (TypeError, ValueError):
            pass
        return V.kernel.helion_index_expr(expr)

    @staticmethod
    def frexp(x):
        return (f"torch.frexp({x}).mantissa", f"torch.frexp({x}).exponent")

    @staticmethod
    def trunc_to_int(x, dtype):
        return f"({x}).to({_torch_dtype_str(dtype)})"

    @staticmethod
    def ceil_to_int(x, dtype):
        return f"torch.ceil({x}).to({_torch_dtype_str(dtype)})"

    @staticmethod
    def floor_to_int(x, dtype):
        return f"torch.floor({x}).to({_torch_dtype_str(dtype)})"

    @staticmethod
    def round_to_int(x, dtype):
        return f"torch.round({x}).to({_torch_dtype_str(dtype)})"

    @staticmethod
    def truncdiv(a, b):
        return f"torch.div({a}, {b}, rounding_mode='trunc')"

    @staticmethod
    def floordiv(a, b):
        return f"torch.div({a}, {b}, rounding_mode='floor')"

    @staticmethod
    def fma(a, b, c):
        return f"({a} * {b} + {c})"

    @staticmethod
    def mul_rn(a, b):
        return f"({a} * {b})"

    # Random number generation
    @staticmethod
    def load_seed(name, offset):
        var = V.kernel.args.input(name)
        return f"{var}[0]"

    @staticmethod
    def rand(seed, offset):
        shape_str = V.kernel._rand_shape_str()
        return f"hl.rand([{shape_str}], seed={seed})"

    @staticmethod
    def randn(seed, offset):
        shape_str = V.kernel._rand_shape_str()
        return (
            f"(torch.erfinv(2 * hl.rand([{shape_str}], seed={seed}) - 1)"
            f" * 1.4142135623730951)"
        )

    @staticmethod
    def randint64(seed, offset, low, high):
        kernel = V.kernel
        shape_str = kernel._rand_shape_str()
        low_int = _extract_int_from_cse(low, kernel)
        high_int = _extract_int_from_cse(high, kernel)
        return f"hl.randint([{shape_str}], {low_int}, {high_int}, seed={seed}).to(torch.int64)"


# Populate simple overrides via factory functions to reduce boilerplate
for _op in _UNARY_TORCH_OPS:
    setattr(HelionKernelOverrides, _op, _make_unary_torch_override(_op))
for _op in _BINARY_TORCH_OPS:
    setattr(HelionKernelOverrides, _op, _make_binary_torch_override(_op))
for _op in _SPECIAL_UNARY_OPS:
    setattr(HelionKernelOverrides, _op, _make_unary_torch_override(_op, "torch.special"))
for _op in _SPECIAL_BINARY_OPS:
    setattr(
        HelionKernelOverrides, _op, _make_binary_torch_override(_op, "torch.special")
    )
for _method, _torch_name in _RENAMED_BINARY_OPS.items():
    setattr(HelionKernelOverrides, _method, _make_binary_torch_override(_torch_name, "torch.special"))


def _extract_int_from_cse(var: str, kernel: Any) -> str:
    """Extract the integer literal from a CSE variable holding a scalar constant.

    The CSE expression is typically 'torch.scalar_tensor(N, dtype=...)' or
    just a numeric literal.  Returns the integer as a string.
    """
    # Look up the expression in the CSE cache
    for expr, cse_var in kernel.cse._cache.items():
        if cse_var.name == str(var):
            m = re.search(r"torch\.scalar_tensor\(([^,)]+)", expr)
            if m:
                return m.group(1)
            # Try plain numeric literal
            try:
                return repr(int(expr))
            except (TypeError, ValueError):
                pass
            break
    # Fallback: assume variable is usable directly
    return str(var)


def _torch_dtype_str(dtype: torch.dtype) -> str:
    s = str(dtype)
    return s if s.startswith("torch.") else f"torch.{s}"


HELION_KERNEL_NAME = "_inductor_helion_kernel"

REDUCTION_TYPE_MAP = {
    "sum": "torch.sum",
    "max": "torch.amax",
    "amax": "torch.amax",
    "min": "torch.amin",
    "amin": "torch.amin",
    "prod": "torch.prod",
    "any": "torch.any",
    "argmax": "torch.argmax",
    "argmin": "torch.argmin",
}

ATOMIC_OP_FOR_REDUCTION = {
    "sum": "hl.atomic_add",
    "amax": "hl.atomic_max",
    "max": "hl.atomic_max",
    "amin": "hl.atomic_min",
    "min": "hl.atomic_min",
}

INIT_FOR_REDUCTION = {
    "sum": ".zero_()",
    "amax": ".fill_(float('-inf'))",
    "max": ".fill_(float('-inf'))",
    "amin": ".fill_(float('inf'))",
    "min": ".fill_(float('inf'))",
}


class _HelionExprPrinter:
    """Prints sympy expressions as valid Python for Helion kernels.

    Wraps PythonPrinter but uses torch.minimum/torch.maximum instead of
    min/max since tile index expressions are tensors in Helion. Also uses
    torch.round instead of the builtin round.
    """

    _instance: _HelionExprPrinter | None = None

    def __init__(self) -> None:
        from torch.utils._sympy.printers import PythonPrinter as _BasePrinter

        class _Printer(_BasePrinter):
            def _print_Min(self, expr):  # type: ignore[override]
                return self._helion_minmax(expr, is_min=True)

            def _print_Max(self, expr):  # type: ignore[override]
                return self._helion_minmax(expr, is_min=False)

            def _helion_minmax(self, expr, *, is_min: bool) -> str:
                import sympy as _sp

                const_args = [a for a in expr.args if a.is_number]
                other_args = [a for a in expr.args if not a.is_number]
                if other_args and const_args:
                    # Use torch.clamp for scalar bounds on tensor expressions
                    if len(other_args) == 1:
                        tensor_str = self._print(other_args[0])
                    else:
                        sub = _sp.Min(*other_args) if is_min else _sp.Max(*other_args)
                        tensor_str = self._print(sub)
                    bound = int(min(const_args) if is_min else max(const_args))
                    kw = "max" if is_min else "min"
                    return f"torch.clamp({tensor_str}, {kw}={bound})"
                if not other_args:
                    # All constant - use Python builtins
                    args_str = ", ".join(self._print(a) for a in expr.args)
                    return f"{'min' if is_min else 'max'}({args_str})"
                # All tensor expressions
                fn = "torch.minimum" if is_min else "torch.maximum"
                result = self._print(other_args[0])
                for arg in other_args[1:]:
                    result = f"{fn}({result}, {self._print(arg)})"
                return result

            def _print_RoundToInt(self, expr):  # type: ignore[override]
                return f"torch.round({self._print(expr.args[0])})"

        self._printer = _Printer()

    @classmethod
    def instance(cls) -> _HelionExprPrinter:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def doprint(self, expr: Any) -> str:
        return self._printer.doprint(expr)


class HelionKernel(SIMDKernel):
    overrides = HelionKernelOverrides  # type: ignore[assignment]
    _REDUCTION_SLICE = ":"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.store_lines: list[DeferredLine] = []
        self._output_ndim: int = 0
        self._output_size: list[int] | None = None
        self._reduction_type: str | None = None
        self._scalar_as_1d: bool = False
        self._scalar_constant_exprs: set[str] = set()
        self._scalar_constant_var_names: set[str] = set()

    def _has_reduction(self) -> bool:
        return any(
            tree.is_reduction and tree.numel != 1
            for tree in self.range_trees
        )

    def _first_output_buffer_name(self) -> str | None:
        """Return the name of the first non-removed output or inplace buffer."""
        for bname, val in self.args.output_buffers.items():
            if not isinstance(val, RemovedArg):
                return bname
        for bname in self.args.inplace_buffers:
            return bname
        return None

    def _output_size_and_stride(self) -> tuple[list[int], list[int]] | None:
        """Get concrete output buffer size and stride, or None if unavailable."""
        hint = V.graph.sizevars.optimization_hint
        out_buf_name = self._first_output_buffer_name()
        if out_buf_name is None:
            return None
        buf = V.graph.try_get_buffer(out_buf_name)
        if buf is None:
            return None
        out_size = [hint(s, fallback=0) for s in buf.get_size()]
        out_stride = [hint(s, fallback=0) for s in buf.get_stride()]
        if len(out_size) != self._output_ndim:
            return None
        return out_size, out_stride

    def _find_buf_dim_alignment(self, name: str, buf_ndim: int | None = None) -> int | None:
        """Find the output dimension where a lower-rank buffer aligns.

        Returns the starting index in the output dimensions where the buffer's
        shape matches. Prefers trailing alignment (standard broadcast semantics).
        Returns None if no alignment is found.
        """
        out_ndim = self._output_ndim
        hint = V.graph.sizevars.optimization_hint
        if buf_ndim is None:
            buf_ndim = self._get_buffer_ndim(name)
        if buf_ndim >= out_ndim or buf_ndim == 0:
            return None
        out_size = self._output_size
        if out_size is None:
            result = self._output_size_and_stride()
            if result is None:
                return out_ndim - buf_ndim
            out_size, _ = result
        buf = V.graph.try_get_buffer(name)
        if buf is None:
            gi = V.graph.graph_inputs.get(name)
            if gi is None:
                return out_ndim - buf_ndim
            buf_size = [hint(s, fallback=0) for s in gi.get_size()]
        else:
            buf_size = [hint(s, fallback=0) for s in buf.get_size()]
        # Check trailing alignment first (standard broadcast semantics)
        trailing = out_ndim - buf_ndim
        if buf_size == out_size[trailing:]:
            return trailing
        # Then search for other alignments
        for start in range(out_ndim - buf_ndim + 1):
            if buf_size == out_size[start:start + buf_ndim]:
                return start
        return None

    def check_bounds(self, expr, size, lower, upper):
        # Helion handles bounds checking internally via tile masking
        pass

    def helion_index_expr(self, expr) -> str:
        """Convert a sympy index expression to Helion tile-based code.

        Maps iteration range variables (x0, y0, z0, etc.) to their
        corresponding tile variable's .index property which provides the
        actual integer positions within that tile.
        """
        import sympy as sp

        # Detect flat iteration in a multi-dim kernel: output_ndim > 1 but
        # only one pointwise range tree. In this case a single symbol
        # represents the flat linear index and must be expanded to the full
        # linearized expression over all tile dimensions.
        ndim = self._output_ndim
        pw_trees = [t for t in self.range_trees if not _is_reduction_prefix(t.prefix)]
        flat_iteration = ndim > 1 and len(pw_trees) == 1

        # Build placeholder symbols for range tree nodes so we can do
        # sympy-level substitution then print with _HelionExprPrinter.
        sym_to_placeholder: dict[sp.Symbol, sp.Symbol] = {}
        placeholder_to_tile: dict[str, str] = {}
        for sym, entry in self.range_tree_nodes.items():
            if sym not in expr.free_symbols:
                continue
            tree = entry.parent
            if _is_reduction_prefix(tree.prefix):
                continue
            if flat_iteration:
                # If the symbol is a decomposed dimension variable (its length
                # is less than the full tree numel), map it to the individual
                # tile dimension based on its divisor. Otherwise, the symbol
                # represents the full flat linear index and needs the complete
                # linearized expression.
                mapped = False
                sym_is_decomposed = entry.length != tree.numel
                if sym_is_decomposed:
                    divisor = entry.divisor
                    if divisor is not None:
                        try:
                            coeff = int(divisor)
                        except (TypeError, ValueError):
                            coeff = None
                        if coeff is not None and coeff != 0:
                            dim = self._coeff_to_dim(coeff)
                            if dim is not None:
                                placeholder_name = f"_ph_tile_{dim}_{sym}"
                                placeholder = sp.Symbol(placeholder_name)
                                sym_to_placeholder[sym] = placeholder
                                tile_expr = self._broadcast_tile_index_expr(
                                    ndim, dim
                                )
                                placeholder_to_tile[placeholder_name] = tile_expr
                                mapped = True
                if not mapped:
                    linear_expr = self._flat_to_linear_tile_expr(ndim)
                    if linear_expr is not None:
                        placeholder_name = f"_ph_flat_linear_{sym}"
                        placeholder = sp.Symbol(placeholder_name)
                        sym_to_placeholder[sym] = placeholder
                        placeholder_to_tile[placeholder_name] = linear_expr
                        continue
                if mapped:
                    continue
            tile_var = self._prefix_to_tile_var(tree.prefix)
            if tile_var is not None:
                placeholder_name = f"_ph_{tile_var}"
                placeholder = sp.Symbol(placeholder_name)
                sym_to_placeholder[sym] = placeholder
                placeholder_to_tile[placeholder_name] = f"{tile_var}.index"

        # Resolve dynamic shape symbols (s0, s77, etc.) to concrete values.
        remaining = expr.free_symbols - set(sym_to_placeholder.keys())
        concrete_subs: dict[sp.Symbol, sp.Integer] = {}
        for sym in remaining:
            try:
                val = V.graph.sizevars.optimization_hint(sym)
                concrete_subs[sym] = sp.Integer(int(val))
            except (TypeError, ValueError, AttributeError):
                pass

        substituted = expr.subs(concrete_subs).subs(sym_to_placeholder)

        if substituted.is_number:
            try:
                return repr(int(substituted))
            except (TypeError, ValueError):
                pass

        # _HelionExprPrinter converts Min->torch.minimum, FloorDiv->//, etc.
        result = _HelionExprPrinter.instance().doprint(substituted)

        for placeholder_name, tile_expr in sorted(
            placeholder_to_tile.items(), key=lambda x: -len(x[0])
        ):
            result = result.replace(placeholder_name, tile_expr)
        return result

    @staticmethod
    def _tile_var_name(ndim: int, idx: int = 0) -> str:
        """Return the tile loop variable name for a given dimensionality and index."""
        if ndim <= 1:
            return "tile"
        return f"tile_{idx}"

    @staticmethod
    def _tile_var_names(ndim: int) -> list[str]:
        """Return all tile loop variable names for a given dimensionality."""
        if ndim <= 1:
            return ["tile"]
        return [f"tile_{i}" for i in range(ndim)]

    def _rand_shape_str(self) -> str:
        """Return the shape list string for random op tensor creation."""
        tile_vars = self._tile_var_names(max(self._output_ndim, 1))
        return ", ".join(tile_vars)

    def _tile_loop_line(self, ndim: int, ref_param: str, ref_ndim: int | None = None) -> str:
        """Generate the for-loop line for tile iteration."""
        tile_vars = ", ".join(self._tile_var_names(ndim))
        if ndim <= 1:
            return f"for {tile_vars} in hl.tile({ref_param}.size(0)):"
        if ref_ndim is not None and ref_ndim > ndim:
            return f"for {tile_vars} in hl.tile({ref_param}.size()[:{ndim}]):"
        return f"for {tile_vars} in hl.tile({ref_param}.size()):"

    def _prefix_to_tile_var(self, prefix: str) -> str | None:
        """Map a range tree prefix to its Helion tile variable name."""
        ndim = self._output_ndim
        if ndim <= 1:
            return self._tile_var_name(ndim)

        pointwise_prefixes = []
        for tree in self.range_trees:
            if not _is_reduction_prefix(tree.prefix):
                pointwise_prefixes.append(tree.prefix)

        if prefix in pointwise_prefixes:
            idx = pointwise_prefixes.index(prefix)
            return self._tile_var_name(ndim, idx)
        return None

    def _broadcast_tile_index_expr(self, ndim: int, dim: int) -> str:
        """Return tile_dim.index with broadcast reshaping for a multi-dim kernel.

        For ndim=2: tile_0.index.unsqueeze(1), tile_1.index.unsqueeze(0)
        For ndim=3: tile_i.index.reshape(1,..,-1,..,1) with -1 at position i.
        """
        tile_name = self._tile_var_name(ndim, dim)
        if ndim == 2:
            if dim == 0:
                return f"{tile_name}.index.unsqueeze(1)"
            else:
                return f"{tile_name}.index.unsqueeze(0)"
        shape = ", ".join("-1" if j == dim else "1" for j in range(ndim))
        return f"{tile_name}.index.reshape({shape})"

    def _coeff_to_dim(self, coeff: int) -> int | None:
        """Map a store_index coefficient to its output dimension index.

        Output strides are row-major: stride[i] = product of output_size[i+1:].
        The coefficient in the store index for a symbol tells us which dimension
        that symbol iterates over.
        """
        if self._output_size is None:
            return None
        ndim = self._output_ndim
        strides = [1] * ndim
        for i in range(ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * self._output_size[i + 1]
        try:
            return strides.index(coeff)
        except ValueError:
            return None

    def _flat_to_linear_tile_expr(self, ndim: int) -> str | None:
        """Build the linearized index expression for flat iteration in a multi-dim kernel.

        Each tile_i.index must be reshaped to broadcast correctly across all
        dimensions. For ndim=2 with output size (s0, s1):
            tile_0.index.unsqueeze(1) * s1 + tile_1.index.unsqueeze(0)
        For ndim=3 with output size (s0, s1, s2):
            tile_0.index.reshape(-1,1,1) * (s1*s2) + tile_1.index.reshape(1,-1,1) * s2 + tile_2.index.reshape(1,1,-1)
        """
        out_size = self._output_size
        if out_size is None or len(out_size) != ndim:
            return None

        parts: list[str] = []
        for i in range(ndim):
            idx_expr = self._broadcast_tile_index_expr(ndim, i)
            # Compute the stride for this dimension: product of sizes of all
            # subsequent dimensions.
            stride = 1
            for j in range(i + 1, ndim):
                stride *= out_size[j]
            if stride == 1:
                parts.append(idx_expr)
            else:
                parts.append(f"{idx_expr} * {stride}")
        return "(" + " + ".join(parts) + ")"

    def _get_buffer_ndim(self, name: str) -> int:
        """Get the ndim of a buffer by its internal name."""
        buf = V.graph.try_get_buffer(name)
        if buf is not None:
            return len(buf.get_size())
        gi = V.graph.graph_inputs.get(name)
        if gi is not None:
            return len(gi.get_size())
        return self._output_ndim

    def _tile_index(self, name: str, index: sympy.Expr) -> str:
        """Return the appropriate tile indexing string for a buffer access.

        Uses right-aligned broadcasting: a buffer with ndim M uses the last M
        tile variables from the output's N tile variables.
        For reduction buffers, the last dim is accessed via ':' (the reduction
        dim), and the remaining dims use right-aligned tile variables.
        """
        out_ndim = self._output_ndim
        buf_ndim = self._get_buffer_ndim(name)
        has_reduction = self._has_reduction()

        if buf_ndim == 0:
            if self._scalar_as_1d:
                # Scalar buffers are reshaped to [1] at call site; index with tile.
                return self._tile_var_name(ndim=1)
            return "()"

        if out_ndim == 0:
            return self._tile_var_name(ndim=1)

        uses_reduction = False
        if has_reduction:
            for symbol in index.free_symbols:
                if symbol in self.range_tree_nodes:
                    entry = self.range_tree_nodes[symbol]
                    if _is_reduction_prefix(entry.parent.prefix):
                        uses_reduction = True
                        break

        if out_ndim <= 1 and not uses_reduction:
            if buf_ndim <= out_ndim or buf_ndim <= 1:
                return self._tile_var_name(out_ndim)
            # Buffer has extra dims (e.g. keepdim shape (8,1) with out_ndim=1)
            extra = buf_ndim - max(out_ndim, 1)
            parts = [self._tile_var_name(out_ndim)] + [self._REDUCTION_SLICE] * extra
            return ", ".join(parts)

        if out_ndim <= 1:
            if uses_reduction and self.inside_reduction:
                pw_dims = buf_ndim - 1  # last dim is reduction
                if pw_dims == 0:
                    return self._REDUCTION_SLICE
                n_reduction_slices = buf_ndim - max(out_ndim, 1)
                parts = [self._tile_var_name(out_ndim)]
                parts.extend([self._REDUCTION_SLICE] * n_reduction_slices)
                return ", ".join(parts)
            return self._tile_var_name(out_ndim)

        if uses_reduction and self.inside_reduction:
            pw_ndim = buf_ndim - 1
            start = max(0, out_ndim - pw_ndim)
            tile_parts = [self._tile_var_name(out_ndim, i) for i in range(start, out_ndim)]
            # Extra ':' slices for pointwise dims beyond the tile dimensions
            extra_pw = max(0, pw_ndim - out_ndim)
            tile_parts.extend([self._REDUCTION_SLICE] * extra_pw)
            tile_parts.append(self._REDUCTION_SLICE)
        else:
            if buf_ndim < out_ndim and name in self.args.input_buffers:
                # Buffer has fewer dims than output. Index with the tile
                # variables corresponding to the buffer's matched dimensions.
                matched_start = self._find_buf_dim_alignment(name, buf_ndim)
                if matched_start is not None:
                    tile_parts = [self._tile_var_name(out_ndim, i) for i in range(matched_start, matched_start + buf_ndim)]
                else:
                    start = max(0, out_ndim - buf_ndim)
                    tile_parts = [self._tile_var_name(out_ndim, i) for i in range(start, out_ndim)]
            else:
                start = max(0, out_ndim - buf_ndim)
                tile_parts = [self._tile_var_name(out_ndim, i) for i in range(start, out_ndim)]
            extra = max(0, buf_ndim - out_ndim)
            tile_parts.extend([self._REDUCTION_SLICE] * extra)

        if len(tile_parts) == 1:
            return tile_parts[0]
        return ", ".join(tile_parts)

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        buf = self.args.input(name)
        idx = self._tile_index(name, index)
        line = f"{buf}[{idx}]"
        dtype = V.graph.get_dtype(name)
        if dtype in (torch.float16, torch.bfloat16):
            line += ".to(torch.float32)"
        if name in self.args.input_buffers and self._output_ndim > 1:
            out_ndim = self._output_ndim
            buf_ndim = self._get_buffer_ndim(name)
            if buf_ndim < out_ndim:
                matched_start = self._find_buf_dim_alignment(name, buf_ndim)
                if matched_start is not None:
                    for d in range(matched_start):
                        line += ".unsqueeze(0)"
                    trailing = out_ndim - (matched_start + buf_ndim)
                    for _ in range(trailing):
                        line += ".unsqueeze(-1)"
        return self.cse.generate(self.loads, line)

    def _is_scalar_constant(self, value: CSEVariable) -> bool:
        """Check if a CSE variable was created from a scalar constant op."""
        if value.name in self._scalar_constant_var_names:
            return True
        for expr, var in self.cse._cache.items():
            if var.name == value.name:
                is_scalar = expr in self._scalar_constant_exprs
                if is_scalar:
                    self._scalar_constant_var_names.add(value.name)
                return is_scalar
        return False

    def store(
        self, name: str, index: sympy.Expr, value: CSEVariable, mode: Any = None
    ) -> None:
        out = self.args.output(name)
        self.store_buffer_names.add(name)
        idx = self._tile_index(name, index)
        # If this is a reduction kernel and the store doesn't include the
        # reduction dim (no ':'), squeeze the value to remove keepdim.
        # Skip for scalar outputs (ndim==0) which already reduce without keepdim.
        if self._has_reduction() and self._REDUCTION_SLICE not in idx and self._output_ndim > 0:
            value = self.cse.generate(
                self.compute, f"({value}).squeeze(-1)"
            )
        # Expand scalar constants to the output tile shape so Pallas doesn't
        # try to subscript a 0-dim value.
        if self._output_ndim > 0 and self._is_scalar_constant(value):
            value = self.cse.generate(
                self.compute, f"({value}).expand({out}[{idx}].shape)"
            )
        if mode == "atomic_add":
            line = f"hl.atomic_add({out}, [{idx}], {value})"
        elif (
            self._output_ndim == 0
            and self._has_reduction()
            and self._reduction_type in ATOMIC_OP_FOR_REDUCTION
        ):
            atomic_fn = ATOMIC_OP_FOR_REDUCTION[self._reduction_type]
            if idx == "()":
                idx_list = "[]"
            else:
                idx_list = f"[{idx}]"
            line = f"{atomic_fn}({out}, {idx_list}, {value})"
        else:
            line = f"{out}[{idx}] = {value}"
        self.store_lines.append(DeferredLine(name, line))

    def reduction(self, dtype, src_dtype, reduction_type, value):
        """Handle reduction ops by emitting torch reduction calls."""
        if reduction_type == "welford_reduce":
            return self.welford_reduce_fallback(dtype, value)
        self._reduction_type = reduction_type
        reduction_fn = REDUCTION_TYPE_MAP[reduction_type]
        if self._output_ndim == 0:
            expr = f"{reduction_fn}({value})"
        else:
            out_ndim = self._output_ndim
            expr = f"{reduction_fn}({value}.flatten({out_ndim}), dim=-1, keepdim=True)"
        return self.cse.generate(self.compute, expr)

    def store_reduction(self, name, index, value):
        prior = self.inside_reduction
        self.inside_reduction = False
        try:
            return self.store(name, index, value)
        finally:
            self.inside_reduction = prior

    def disable_reduction(self) -> contextlib.AbstractContextManager[None]:
        @contextlib.contextmanager
        def ctx():
            if not self._has_reduction():
                yield
                return
            prior = self.inside_reduction
            self.inside_reduction = False
            try:
                yield
            finally:
                self.inside_reduction = prior

        return ctx()

    def codegen_kernel(self) -> str:
        buf = IndentedBuffer()
        buf.writeline("import math")
        buf.writeline("import torch")
        buf.writeline("import helion")
        buf.writeline("import helion.language as hl")
        buf.writeline("from helion.runtime.settings import Settings")
        buf.writeline("")
        buf.writeline("")

        arg_defs, _, _, _ = self.args.python_argdefs()
        param_names = [a.name for a in arg_defs]
        param_strs = [f"{name}: torch.Tensor" for name in param_names]

        backend = _get_helion_backend()
        settings_parts = [f"backend='{backend}'"]
        if backend == "pallas":
            device = V.graph.get_current_device_or_throw()
            if device.type == "cpu":
                settings_parts.append("pallas_interpret=True")
        settings_parts.append(f"autotune_effort='{config.helion_autotune_effort}'")
        if config.helion_print_output_code:
            settings_parts.append("print_output_code=True")
        settings_str = ", ".join(settings_parts)
        buf.writeline(f"@helion.kernel(settings=Settings({settings_str}))")
        buf.writeline(
            f"def {HELION_KERNEL_NAME}({', '.join(param_strs)}) -> None:"
        )

        with buf.indent():
            out_params = [v for v in self.args.output_buffers.values() if not isinstance(v, RemovedArg)]
            in_params = list(self.args.input_buffers.values())
            inner_to_outer = {
                v: k for k, v in self.args.input_buffers.items()
            }
            ref_param = out_params[0] if out_params else param_names[0]
            ndim = self._output_ndim

            if ndim <= 1:
                # Check if the output buffer is scalar (0-dim); if so, tile
                # over an input buffer instead (full reduction case).
                out_buf_name = self._first_output_buffer_name()
                out_buf_ndim = (
                    self._get_buffer_ndim(out_buf_name) if out_buf_name else 1
                )
                if out_buf_ndim == 0:
                    # Output is scalar. Find an input with ndim > 0.
                    for inp in in_params:
                        inp_buf_name = inner_to_outer.get(inp)
                        if inp_buf_name and self._get_buffer_ndim(inp_buf_name) > 0:
                            ref_param = inp
                            break
                    buf.writeline(self._tile_loop_line(1, ref_param))
                else:
                    buf.writeline(self._tile_loop_line(1, ref_param))
            else:
                # For reduction kernels, the output may have fewer dims than
                # ndim (e.g., var produces 1D from 2D input). Use an input
                # buffer as the tile reference when the output is too small.
                ref_buf_name = self._first_output_buffer_name()
                ref_ndim = (
                    self._get_buffer_ndim(ref_buf_name)
                    if ref_buf_name
                    else ndim
                )
                if ref_ndim != ndim and in_params:
                    for inp in in_params:
                        inp_buf_name = inner_to_outer.get(inp)
                        if inp_buf_name is None:
                            continue
                        if self._get_buffer_ndim(inp_buf_name) == ndim:
                            ref_param = inp
                            ref_ndim = ndim
                            break
                buf.writeline(self._tile_loop_line(ndim, ref_param, ref_ndim))
            with buf.indent():
                for line in self.loads._lines:
                    buf.writeline(str(line))
                for line in self.compute._lines:
                    buf.writeline(str(line))
                for deferred in self.store_lines:
                    resolved = deferred()
                    if resolved is not None:
                        buf.writeline(resolved)

        return buf.getvalue()

    def _is_pallas_backend(self) -> bool:
        """Return True when the kernel targets the Pallas backend."""
        return _get_helion_backend() == "pallas"

    def _noncontig_output_buffers(self) -> list[tuple[str, list[int]]]:
        """Detect output buffers with non-contiguous strides on the Pallas path.

        The Pallas runtime calls .contiguous() on all tensor args, which creates
        a copy for non-contiguous tensors.  For inplace outputs this means the
        kernel writes to the copy, not the original buffer.  Returns a list of
        (buf_name, size) for outputs that need a contiguous wrapper.
        """
        if not self._is_pallas_backend():
            return []
        hint = V.graph.sizevars.optimization_hint
        results = []
        for buf_name, buf_val in self.args.output_buffers.items():
            if isinstance(buf_val, RemovedArg):
                continue
            buf = V.graph.try_get_buffer(buf_name)
            if buf is None:
                continue
            size = [hint(s, fallback=0) for s in buf.get_size()]
            stride = [hint(s, fallback=0) for s in buf.get_stride()]
            expected = [0] * len(size)
            s = 1
            for i in range(len(size) - 1, -1, -1):
                expected[i] = s
                s *= size[i]
            if stride != expected:
                results.append((buf_name, size))
        return results

    def call_kernel(self, name: str, node: IRNode | None = None) -> None:
        wrapper = V.graph.wrapper_code
        _, call_args, _, _ = self.args.python_argdefs()
        call_arg_strs = [str(a) for a in call_args]

        # Initialize output buffers for scalar reductions using atomics
        if self._output_ndim == 0 and self._has_reduction():
            init_call = INIT_FOR_REDUCTION.get(self._reduction_type)
            if init_call is not None:
                for buf_name, buf_val in self.args.output_buffers.items():
                    if isinstance(buf_val, RemovedArg):
                        continue
                    wrapper.writeline(f"{buf_name}{init_call}")

        # On the Pallas path, the runtime calls .contiguous() on all tensors.
        # For non-contiguous output buffers this creates a disconnected copy
        # that the kernel writes into, so the result never reaches the original
        # buffer.  Work around this by passing a contiguous temporary and
        # copying back after the kernel call.
        noncontig_outputs = self._noncontig_output_buffers()
        for buf_name, size in noncontig_outputs:
            try:
                idx = call_arg_strs.index(buf_name)
            except ValueError:
                continue
            contig_name = f"{buf_name}_contig"
            size_str = ", ".join(str(s) for s in size)
            wrapper.writeline(
                f"{contig_name} = torch.empty("
                f"[{size_str}], dtype={buf_name}.dtype, device={buf_name}.device)"
            )
            call_arg_strs[idx] = contig_name

        if self._scalar_as_1d:
            if not self.args.input_buffers:
                # Pure constant kernel (no inputs, all outputs are scalar).
                # Skip the Helion kernel and emit scalar stores directly.
                inner_to_outer: dict[str, str] = {}
                for outer, inner in self.args.output_buffers.items():
                    if not isinstance(inner, RemovedArg):
                        inner_to_outer[inner] = outer

                compute_lines: list[str] = []
                for line in self.compute._lines:
                    line_str = str(line)
                    # Rewrite torch.tensor([val], dtype=...) -> val
                    # (constant override produced [val] for _scalar_as_1d).
                    line_str = re.sub(
                        r"torch\.tensor\(\[(.+?)\],\s*dtype=[^)]+\)",
                        r"\1",
                        line_str,
                    )
                    for inner, outer in inner_to_outer.items():
                        line_str = line_str.replace(inner, outer)
                    compute_lines.append(line_str)
                for line_str in compute_lines:
                    wrapper.writeline(line_str)

                for deferred in self.store_lines:
                    resolved = deferred()
                    if resolved is not None:
                        for inner, outer in inner_to_outer.items():
                            resolved = resolved.replace(inner, outer)
                        # Replace tile store with fill_:
                        # "buf0[tile] = val" -> "buf0.fill_(val)"
                        m = re.match(r"(.+)\[tile\]\s*=\s*(.+)", resolved)
                        if m:
                            resolved = f"{m.group(1)}.fill_({m.group(2)})"
                        wrapper.writeline(resolved)
            else:
                # Reshape all 0-dim tensor args to [1] so the kernel sees 1-D
                # tensors and hl.tile(ref.size(0)) works.
                for arg_name in call_arg_strs:
                    wrapper.writeline(f"{arg_name}.unsqueeze_(0)")
                wrapper.writeline(f"{name}.run({', '.join(call_arg_strs)})")
                # Restore to 0-dim.
                for arg_name in call_arg_strs:
                    wrapper.writeline(f"{arg_name}.squeeze_(0)")
        else:
            wrapper.writeline(f"{name}.run({', '.join(call_arg_strs)})")

        # Copy contiguous temporaries back to the original non-contiguous outputs.
        for buf_name, _size in noncontig_outputs:
            contig_name = f"{buf_name}_contig"
            wrapper.writeline(f"{buf_name}.copy_({contig_name})")


def _get_helion_backend() -> str:
    device = V.graph.get_current_device_or_throw()
    if device.type in ("tpu", "xla", "cpu"):
        return "pallas"
    return config.helion_backend


class HelionScheduling(SIMDScheduling):
    kernel_type = HelionKernel  # type: ignore[assignment]

    @classmethod
    def get_backend_features(cls, device: torch.device) -> OrderedSet[BackendFeature]:
        return OrderedSet([BackendFeature.REDUCE_TO_SINGLE_ELEMENT])

    def _determine_output_shape(
        self,
        kernel_features: SIMDKernelFeatures,
        tiling: Any,
    ) -> tuple[int, list[int] | None, bool]:
        """Determine output ndim, concrete size, and scalar-kernel flag.

        Returns (output_ndim, output_size, all_scalar).
        """
        all_writes: set[str] = set()
        all_reads: set[str] = set()
        for node in kernel_features.scheduler_nodes():
            for dep in node.read_writes.writes:
                all_writes.add(dep.name)
            for dep in node.read_writes.reads:
                all_reads.add(dep.name)

        final_outputs = all_writes - all_reads
        output_ndim = 0
        for name in final_outputs:
            buf = V.graph.try_get_buffer(name)
            if buf is not None:
                output_ndim = max(output_ndim, len(buf.get_size()))
        if output_ndim == 0 and all_writes:
            for name in all_writes:
                buf = V.graph.try_get_buffer(name)
                if buf is not None:
                    output_ndim = max(output_ndim, len(buf.get_size()))

        # For reduction kernels where the output shape matches the input
        # (keepdim-style ops like softmax), subtract reduction dims.
        if kernel_features.is_reduction() and output_ndim > 1:
            n_reduction_dims = sum(
                1 for prefix in tiling if _is_reduction_prefix(prefix)
            )
            max_read_ndim = 0
            for name in all_reads:
                buf = V.graph.try_get_buffer(name)
                if buf is not None:
                    max_read_ndim = max(max_read_ndim, len(buf.get_size()))
                else:
                    gi = V.graph.graph_inputs.get(name)
                    if gi is not None:
                        max_read_ndim = max(max_read_ndim, len(gi.get_size()))
            if n_reduction_dims > 0 and output_ndim >= max_read_ndim:
                output_ndim -= n_reduction_dims

        # Detect scalar-to-scalar kernels
        all_scalar = output_ndim == 0
        if all_scalar:
            for name in all_reads:
                buf = V.graph.try_get_buffer(name)
                if buf is not None and len(buf.get_size()) > 0:
                    all_scalar = False
                    break
                gi = V.graph.graph_inputs.get(name) if buf is None else None
                if gi is not None and len(gi.get_size()) > 0:
                    all_scalar = False
                    break

        # Compute concrete output size for flat-iteration linearization
        output_size: list[int] | None = None
        if output_ndim > 1:
            hint = V.graph.sizevars.optimization_hint
            for name in (final_outputs or all_writes):
                buf = V.graph.try_get_buffer(name)
                if buf is not None and len(buf.get_size()) == output_ndim:
                    output_size = [hint(s, fallback=0) for s in buf.get_size()]
                    break

        return output_ndim, output_size, all_scalar

    def _try_nd_tiling(self, kernel_features):
        """Try to produce N-D tiling matching the output buffer's natural shape.

        Returns (tiling, None) if successful, else None.
        """
        import sympy as sp

        from ..scheduler import SchedulerNode
        from .simd_kernel_features import EnableReduction

        node_schedule = kernel_features.node_schedule
        numel = kernel_features.numel
        reduction_numel = kernel_features.reduction_numel

        output_sizes = None
        input_sizes = None
        for node in EnableReduction.filter(node_schedule):
            if not isinstance(node, SchedulerNode):
                continue
            if not hasattr(node, "node"):
                continue
            for dep in node.read_writes.writes:
                buf = V.graph.try_get_buffer(dep.name)
                if buf is not None and len(buf.get_size()) >= 2:
                    output_sizes = list(buf.get_size())
                    break
            if output_sizes is not None:
                for dep in node.read_writes.reads:
                    buf = V.graph.try_get_buffer(dep.name)
                    if buf is not None and len(buf.get_size()) > len(output_sizes):
                        input_sizes = list(buf.get_size())
                        break
                break

        if output_sizes is None or not (2 <= len(output_sizes) <= 3):
            return None

        hint = V.graph.sizevars.optimization_hint
        out_ndim = len(output_sizes)

        # Only use N-D tiling when the output dims are a prefix of the
        # input dims (i.e. reduction is over trailing dimensions). When
        # reduction collapses inner dims, tile variables can't be used
        # as positional indices into the input.
        if input_sizes is not None:
            for i, out_s in enumerate(output_sizes):
                if hint(out_s) != hint(input_sizes[i]):
                    return None

        # Reject N-D tiling when any read buffer has different tiled dimensions
        # than the output. Operations like cat have inputs smaller than the
        # output, and tile indexing cannot express the offset adjustments.
        for node in EnableReduction.filter(node_schedule):
            if not isinstance(node, SchedulerNode):
                continue
            if not hasattr(node, "node"):
                continue
            for dep in node.read_writes.reads:
                buf = V.graph.try_get_buffer(dep.name)
                if buf is None:
                    continue
                buf_size = buf.get_size()
                if len(buf_size) != out_ndim:
                    continue
                for i in range(out_ndim):
                    if hint(buf_size[i]) != hint(output_sizes[i]):
                        return None

        reduction_dims = (
            [reduction_numel] if reduction_numel != sp.S.One else []
        )
        nd_tiling = self.create_tiling(output_sizes, reduction_dims)
        if self.tiling_is_compatible(
            node_schedule, numel, reduction_numel, nd_tiling
        ):
            return nd_tiling, None

        return None

    def codegen_node_schedule(self, kernel_features: SIMDKernelFeatures) -> None:
        node_schedule = kernel_features.node_schedule

        # Try N-D tiling first (only for codegen, not fusion decisions)
        nd_result = self._try_nd_tiling(kernel_features)
        if nd_result is not None:
            tiling, tiling_score = nd_result
        else:
            tiling, tiling_score = self.get_tiling_and_scores(
                node_schedule,
                kernel_features.numel,
                kernel_features.reduction_numel,
                kernel_features.coalesce_analysis,
            )
        kernels = self.create_kernel_choices(
            kernel_features,
            [tiling],
            {"features": kernel_features, "tiling_scores": tiling_score},
        )

        output_ndim, output_size, all_scalar = self._determine_output_shape(
            kernel_features, tiling
        )

        for kernel in kernels:
            kernel._output_ndim = output_ndim
            kernel._output_size = output_size
            kernel._scalar_as_1d = all_scalar

        for kernel in kernels:
            self.codegen_node_schedule_with_kernel(node_schedule, kernel)

        (final_kernel,) = kernels
        with V.set_kernel_handler(final_kernel):
            for node in kernel_features.scheduler_nodes():
                node.mark_run()

        for kernel in kernels:
            with V.set_kernel_handler(kernel):
                src_code = kernel.codegen_kernel()
            kernel_name = self.define_kernel(src_code, node_schedule, kernel)
            kernel.kernel_name = kernel_name

        final_kernel.call_kernel(final_kernel.kernel_name)

        V.graph.removed_buffers |= final_kernel.removed_buffers
        V.graph.inplaced_to_remove |= final_kernel.inplaced_to_remove
        self.free_buffers_in_scheduler()

    def define_kernel(
        self,
        src_code: str,
        node_schedule: Sequence[BaseSchedulerNode],
        kernel: Any = None,
    ) -> str:
        wrapper = V.graph.wrapper_code
        if src_code in wrapper.src_to_kernel:
            return wrapper.src_to_kernel[src_code]

        fused_name = (
            get_fused_kernel_name(node_schedule, config.triton.descriptive_names)
            if config.triton.descriptive_names
            else ""
        )
        kernel_hash = hashlib.sha256(src_code.encode("utf-8")).hexdigest()[:8]
        if fused_name == "fused":
            kernel_name = f"helion_{kernel_hash}"
        else:
            kernel_name = f"helion_{fused_name}_{kernel_hash}"
        wrapper.src_to_kernel[src_code] = kernel_name

        compile_wrapper = IndentedBuffer()
        compile_wrapper.writeline(f"async_compile.helion({kernel_name!r}, r'''")
        compile_wrapper.splice(src_code, strip=True)
        compile_wrapper.writeline("''')")

        origins, detailed_origins = get_kernel_metadata(node_schedule, wrapper)
        metadata_comment = f"{origins}\n{detailed_origins}"
        wrapper.define_kernel(kernel_name, compile_wrapper.getvalue(), metadata_comment)

        return kernel_name
