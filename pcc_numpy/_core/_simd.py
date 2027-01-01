"""Portable Python implementation of NumPy's internal vector operations.

The two software widths describe the number of bits in a vector, independently
of machine instruction sets. No hardware target is added to CPU dispatch.
"""

from contextvars import ContextVar
from functools import partial, reduce
from itertools import chain
import operator
import sys

from .._elementary import sqrt, copysign, inf, nan
from .._storage import float_bits, from_bits, rounded

_status = ContextVar("vector_floatstatus", default=0)


def get_floatstatus():
    return _status.get()


def clear_floatstatus():
    old = _status.get()
    _status.set(0)
    return old


def _signal(flag):
    _status.set(_status.get() | flag)


def _div(x, y):
    if y:
        if abs(x) == inf and abs(y) == inf:
            _signal(8)
        return x / y
    if x != x:
        return nan
    if not x:
        _signal(8)
        return nan
    _signal(1)
    return copysign(inf, x * copysign(1.0, y))


def _sqrt(x):
    if x < 0:
        _signal(8)
        return nan
    return sqrt(x) if x and x < inf else x


def _round(name, x):
    if not -inf < x < inf:
        return x
    y = round(x) if name == "rint" else int(x)
    if name == "floor" and x < y:
        y -= 1
    if name == "ceil" and x > y:
        y += 1
    return copysign(0.0, x) if not y else y


def _extreme(name, x, y):
    if name.endswith("p"):
        if x != x:
            return y
        if y != y:
            return x
    elif x != x or y != y:
        return nan
    return min(x, y) if name.startswith("min") else max(x, y)


def _truncate(a, b):
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


class _Vector:
    __slots__ = ("kind", "_values", "target")

    def __init__(self, target, kind, values):
        self.target = target
        self.kind = kind
        self._values = tuple(values)
        if len(self) * int(kind[1:]) != target.simd:
            raise ValueError("wrong number of lanes")

    @property
    def __name__(self):
        return "npyv_" + self.kind

    def __len__(self):
        return len(self._values)

    def __getitem__(self, i):
        return self._values[i]

    def __iter__(self):
        return iter(self._values)

    def __eq__(self, other):
        if isinstance(other, _Vector):
            return (
                self.target is other.target
                and self.kind == other.kind
                and self._values == other._values
            )
        if isinstance(other, (list, tuple)):
            return self._values == tuple(other)
        return NotImplemented

    def __lt__(self, other):
        if isinstance(other, _Vector):
            self.target._require(other, self.kind)
            return self._values < other._values
        return NotImplemented

    def __gt__(self, other):
        if isinstance(other, _Vector):
            self.target._require(other, self.kind)
            return self._values > other._values
        return NotImplemented

    def __repr__(self):
        return f"{self.__name__}{self._values}"


_KINDS = {prefix + str(bits) for prefix in "usb" for bits in (8, 16, 32, 64)} | {
    "f32",
    "f64",
}
_LOGIC = {
    "not": operator.invert,
    "and": operator.and_,
    "or": operator.or_,
    "xor": operator.xor,
    "andc": lambda x, y: x & ~y,
    "orc": lambda x, y: x | ~y,
    "xnor": lambda x, y: ~(x ^ y),
}
_CMP = {
    "cmpgt": operator.gt,
    "cmpge": operator.ge,
    "cmplt": operator.lt,
    "cmple": operator.le,
    "cmpeq": operator.eq,
    "cmpneq": operator.ne,
    "notnan": lambda x: x == x,
}
_BASIC = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": _div,
    "recip": lambda x: _div(1.0, x),
    "square": lambda x: x * x,
    "abs": abs,
    "sqrt": _sqrt,
    "select": lambda m, x, y: x if m else y,
    "ifadd": lambda m, x, y, z: x + y if m else z,
    "ifsub": lambda m, x, y, z: x - y if m else z,
    "ifdiv": lambda m, x, y, z: _div(x, y) if m else z,
    "ifdivz": lambda m, x, y: _div(x, y) if m else 0,
}
_EXTREMA = {"min", "max", "minp", "maxp", "minn", "maxn"}
_FUSED = {"muladd", "mulsub", "nmuladd", "nmulsub", "muladdsub"}


def _cast(kind, x):
    n = int(kind[1:])
    if kind[0] == "f":
        return rounded(float(x), n // 8)
    mask = (1 << n) - 1
    x = operator.index(x) & mask
    if kind[0] == "s" and x >> (n - 1):
        x -= 1 << n
    return x


def _bits(kind, x):
    width = int(kind[1:])
    return float_bits(x, width // 8) if kind[0] == "f" else x & ((1 << width) - 1)


def _frombits(kind, x):
    if kind[0] == "f":
        width = int(kind[1:])
        return from_bits(x & ((1 << width) - 1), width // 8)
    return _cast(kind, x)


class _Target:
    simd_f32 = simd_f64 = True
    simd_fma3 = False

    def __init__(self, width):
        self.simd = width

    def __getattr__(self, name):
        op, sep, kind = name.rpartition("_")
        if not sep or kind.removesuffix("x2") not in _KINDS:
            raise AttributeError(name)
        if op == "nlanes":
            return self.simd // int(kind[1:])
        if op.startswith(("reinterpret_", "cvt_", "expand_", "pack_", "round_")):
            func, dest = op.split("_", 1)
            if dest not in _KINDS:
                raise AttributeError(name)
            return partial(self._convert, func, dest, kind)
        if op.startswith(("load", "store")):
            return partial(self._memory, op, kind)
        return partial(self._operate, op, kind)

    def cleanup(self):
        # Python vectors hold no processor state.
        return None

    def _require(self, vec, kind):
        if not isinstance(vec, _Vector) or vec.kind != kind or vec.target is not self:
            raise TypeError(f"expected a {self.simd}-bit {kind} vector")

    def _convert(self, op, dest, kind, *vectors):
        for vec in vectors:
            self._require(vec, kind)
        values = chain.from_iterable(vectors)
        if op == "expand":
            return self._split(dest, list(values))
        if op in ("pack", "round"):
            if op == "round":
                values = map(round, values)
            return self._new(dest, values)
        # Reinterpret bytes directly, so signed zeros and NaNs keep their bits.
        step = int(kind[1:]) // 8
        data = b"".join(_bits(kind, x).to_bytes(step, sys.byteorder) for x in values)
        size = int(dest[1:]) // 8
        return _Vector(
            self,
            dest,
            (
                _frombits(dest, int.from_bytes(data[j : j + size], sys.byteorder))
                for j in range(0, len(data), size)
            ),
        )

    def _new(self, kind, values):
        return _Vector(self, kind, (_cast(kind, x) for x in values))

    def _split(self, kind, data):
        half = len(data) // 2
        return self._new(kind, data[:half]), self._new(kind, data[half:])

    def _memory(self, op, kind, data, *args):
        if kind.endswith("x2"):
            kind = kind[:-2]
            n = self.simd // int(kind[1:])
            if len(data) < 2 * n:
                raise ValueError("memory region is too small")
            if op == "load":
                return self._new(kind, data[: 2 * n : 2]), self._new(
                    kind, data[1 : 2 * n : 2]
                )
            a, b = args[0]
            self._require(a, kind)
            self._require(b, kind)
            for i, (x, y) in enumerate(zip(a, b)):
                data[2 * i] = x
                data[2 * i + 1] = y
            return None

        n = self.simd // int(kind[1:])
        half = op in {"loadl", "storel", "storeh"}
        width = 2 if "2" in op else 1
        count = n // 2 if half else n // width
        stride = width
        if op.startswith(("loadn", "storen")):
            stride = operator.index(args[0])
            args = args[1:]
        if "_till" in op:
            count = max(0, min(count, operator.index(args[0])))
            args = args[1:]
        start = len(data) - width if stride < 0 else 0
        indices = [start + j * stride + k for j in range(count) for k in range(width)]
        if indices and (min(indices) < 0 or max(indices) >= len(data)):
            raise ValueError("memory region is too small")
        if op.startswith("store"):
            (vec,) = args
            self._require(vec, kind)
            pos = n // 2 if op == "storeh" else 0
            for k, index in enumerate(indices):
                data[index] = vec[pos + k]
            return None
        fill = args or (0,) * width
        if len(fill) != width:
            raise TypeError("wrong number of fill values")
        return self._new(
            kind,
            [data[i] for i in indices] + list(fill) * ((n - len(indices)) // width),
        )

    def _operate(self, op, kind, *args):
        width = int(kind[1:])
        n = self.simd // width
        mask = (1 << width) - 1
        bkind = "b" + kind[1:]
        if op == "setall":
            if len(args) != 1:
                raise TypeError("setall takes one scalar")
            (value,) = args
            return self._new(kind, [value] * n)
        if op in ("zero", "set", "setf"):
            fill = 0
            if op == "setf":
                fill, *args = args
            return self._new(kind, list(args)[:n] + [fill] * max(0, n - len(args)))
        if op == "divisor":
            (divisor,) = args
            return _cast(kind, divisor)
        if op in ("lut16", "lut32"):
            table, idx = args
            self._require(idx, "u" + kind[1:])
            return self._new(kind, (table[i] for i in idx))
        if not args:
            raise TypeError("missing vector operand")
        x = args[0]
        if op in ("shl", "shli", "shr", "shri", "divc"):
            self._require(x, kind)
            a, b = args
            fn = (
                _truncate
                if op == "divc"
                else operator.lshift
                if op.startswith("shl")
                else operator.rshift
            )
            return self._new(kind, (fn(y, b) for y in a))
        if op == "permi128":
            self._require(x, kind)
            indices = args[1:]
            lanes = 128 // width
            return self._new(
                kind, (x[j + i] for j in range(0, n, lanes) for i in indices)
            )
        for i, v in enumerate(args):
            self._require(
                v,
                bkind
                if i == 0 and op in {"select", "ifadd", "ifsub", "ifdiv", "ifdivz"}
                else kind,
            )
        if op in ("any", "all", "sum", "sumup", "extract0", "tobits"):
            if op == "any":
                return any(x)
            if op == "all":
                return all(x)
            if op == "sum":
                return _cast(kind, sum(x))
            if op == "sumup":
                return sum(x)
            if op == "tobits":
                return sum(bool(a) << i for i, a in enumerate(x))
            return x[0]
        if op == "rev64":
            size = 64 // width
            return self._new(
                kind,
                chain.from_iterable(
                    reversed(x[j : j + size]) for j in range(0, n, size)
                ),
            )
        if op in ("zip", "unzip", "combine", "combinel", "combineh"):
            a, b = args
            if op == "zip":
                return self._split(kind, list(chain.from_iterable(zip(a, b))))
            data = list(a) + list(b)
            if op == "unzip":
                return self._new(kind, data[::2]), self._new(kind, data[1::2])
            low = self._new(kind, a[: n // 2] + b[: n // 2])
            high = self._new(kind, a[n // 2 :] + b[n // 2 :])
            if op == "combine":
                return low, high
            return low if op == "combinel" else high
        if op.startswith("reduce_") and op[7:] in _EXTREMA:
            return reduce(partial(_extreme, op[7:]), x)
        rows = zip(*args, strict=True)
        if op in _CMP:
            return _Vector(self, bkind, (mask if _CMP[op](*row) else 0 for row in rows))
        if op in _LOGIC:
            fn = _LOGIC[op]
            return _Vector(
                self,
                kind,
                (_frombits(kind, fn(*(_bits(kind, v) for v in row))) for row in rows),
            )
        if op in _EXTREMA:
            return self._new(kind, (_extreme(op, *row) for row in rows))
        if op in ("rint", "trunc", "floor", "ceil"):
            return self._new(kind, (_round(op, v) for v in x))
        if op in ("adds", "subs"):
            minimum = -(1 << (width - 1)) if kind[0] == "s" else 0
            maximum = minimum + mask
            fn = operator.add if op == "adds" else operator.sub
            return self._new(
                kind, (min(maximum, max(minimum, fn(a, b))) for a, b in rows)
            )
        if op in _FUSED:

            def product(i, a, b, c):
                value = -a * b if op.startswith("n") else a * b
                subtract = i % 2 == 0 if op == "muladdsub" else op.endswith("sub")
                return value - c if subtract else value + c

            return self._new(kind, (product(i, *row) for i, row in enumerate(rows)))
        if op in _BASIC:
            return self._new(kind, (_BASIC[op](*row) for row in rows))
        raise AttributeError(op)


targets = {"python128": _Target(128), "python256": _Target(256)}
