"""Low-level array, numeric and text input interfaces."""

import codecs
from itertools import islice
import operator
import re
import sys
import warnings

from .._array import asarray, empty
from .._dispatch import _ArrayFunctionDispatcher as _ArrayFunctionDispatcher
from .._dtype import dtype as descriptor
from .._layout import size_of


from ._cpu import detect as _detect_cpu

# The portable Python loops have no architecture-specific build targets.
__cpu_features__ = _detect_cpu()
__cpu_baseline__ = []
__cpu_dispatch__ = []
MAXDIMS = 64
PZERO = 0.0
NZERO = -0.0


def _arg(z):
    from .._functions import angle

    return angle(z)


def _text(value, encoding):
    if isinstance(value, bytes):
        return value.decode(encoding)
    if not isinstance(value, str):
        raise TypeError("non-string returned while reading data")
    return value


def _file_lines(stream, encoding):
    """Read bounded chunks and preserve CR, LF and CRLF inside quotes."""
    decoder = None
    pending = ""
    while True:
        block = stream.read(65536)
        if isinstance(block, bytes):
            if decoder is None:
                decoder = codecs.getincrementaldecoder(encoding)()
            eof = not block
            block = decoder.decode(block, final=eof)
        else:
            block = _text(block, encoding)
            eof = not block
        pending += block
        start = 0
        for ending in re.finditer(r"\r\n|\r|\n", pending):
            if not eof and ending.end() == len(pending) and ending.group() == "\r":
                break
            yield pending[start : ending.end()]
            start = ending.end()
        pending = pending[start:]
        if eof:
            if pending:
                yield pending
            return


def _records(lines, delimiter, comment, quote, encoding, skiplines, max_rows):
    warned = False

    def empty_line(lineno):
        nonlocal warned
        if max_rows >= 0 and not warned:
            warnings.warn(
                f"Input line {lineno} contained no data and will not be counted towards max_rows={max_rows}.",
                UserWarning,
                stacklevel=6,
            )
            warned = True

    fields = []
    chars = []
    quoted = present = False
    for lineno, raw in enumerate(islice(lines, skiplines, None), skiplines + 1):
        line = _text(raw, encoding)
        if not quoted and (not quote or quote not in line):
            if comment:
                line = line.partition(comment)[0]
            line = line.rstrip("\r\n")
            if "\r" in line or "\n" in line:
                raise ValueError(
                    "Found an unquoted embedded newline within a single line"
                )
            cells = line.split(delimiter) if line else []
            if cells:
                yield cells
            else:
                empty_line(lineno)
            continue
        i = 0
        while i < len(line):
            c = line[i]
            i += 1
            if quoted:
                if c != quote:
                    chars.append(c)
                elif line[i : i + 1] == quote:
                    chars.append(c)
                    i += 1
                else:
                    quoted = False
            elif c == comment:
                break
            elif c in "\r\n":
                if line[i:] not in ("", "\n"):
                    raise ValueError(
                        "Found an unquoted embedded newline within a single line"
                    )
                break
            elif c == quote and not present:
                quoted = present = True
            elif c.isspace() if delimiter is None else c == delimiter:
                if present or delimiter is not None:
                    fields.append("".join(chars))
                    chars = []
                    present = False
            else:
                chars.append(c)
                present = True
        if quoted:
            continue
        if present or fields and delimiter is not None:
            fields.append("".join(chars))
        if fields:
            yield fields
        else:
            empty_line(lineno)
        chars, fields, present = [], [], False
    if quoted:
        yield [*fields, "".join(chars)]


def _leaves(dt):
    if dt.names is not None:
        for key in dt.names:
            yield from _leaves(dt[key])
    elif dt.subdtype:
        for _ in range(size_of(dt.shape)):
            yield from _leaves(dt.base)
    else:
        yield dt


def _record(dt, values):
    if dt.names is not None:
        return tuple(_record(dt[k], values) for k in dt.names)
    if dt.subdtype:
        return tuple(_record(dt.base, values) for _ in range(size_of(dt.shape)))
    return next(values)


def _convert(token, t, imaginary_unit):
    if t.kind in "biufc":
        token = token.strip()
        if "_" in token or "\0" in token:
            raise ValueError("invalid number")
        if t.kind == "b":
            return bool(int(token))
        if t.kind in "iu":
            return t.convert(int(token))
        if t.kind == "c":
            token = token.replace(imaginary_unit, "j").replace("+-", "-")
            return complex(token)
        return t.convert(token)
    return token


def _load_from_filelike(
    data,
    *,
    dtype,
    delimiter=",",
    comment="#",
    quote=None,
    imaginary_unit="j",
    usecols=None,
    skiplines=0,
    max_rows=-1,
    converters=None,
    encoding=None,
    filelike=False,
    byte_converters=False,
    c_byte_converters=False,
):
    if not isinstance(dtype, descriptor):
        raise TypeError("internal error: dtype must be a dtype instance")
    if encoding is not None and not isinstance(encoding, str):
        raise TypeError("encoding must be a unicode string")
    encoding = encoding or "latin1"
    controls = [x for x in (comment, delimiter, quote) if x is not None]
    if any(not isinstance(x, str) or len(x) != 1 for x in controls):
        raise TypeError(
            "Text reading control character must be a single unicode character or None"
        )
    if any(x in "\r\n" for x in controls):
        raise TypeError("Text reading control character cannot be a newline")
    if (
        len(set(controls)) != len(controls)
        or delimiter is None
        and any(x.isspace() for x in controls)
    ):
        raise TypeError("Text reading control characters are incompatible")
    if converters is not None and not callable(converters):
        if not isinstance(converters, dict):
            raise TypeError(
                "converters must be a dictionary mapping columns to converter functions or a single callable."
            )
        for col, fn in converters.items():
            if not hasattr(col, "__index__"):
                raise TypeError("keys of the converters dict must be integers")
            if not callable(fn):
                raise TypeError("values of the converters dictionary must be callable")
    if filelike:
        lines = _file_lines(data, encoding)
    else:
        try:
            lines = iter(data)
        except TypeError:
            raise TypeError("error reading from object, expected an iterable") from None
    rows = _records(lines, delimiter, comment, quote, encoding, skiplines, max_rows)
    if max_rows >= 0:
        rows = islice(rows, max_rows)
    columns = None
    if usecols is not None:
        columns = []
        for col in usecols:
            try:
                index = operator.index(col)
            except TypeError:
                raise TypeError(
                    f"usecols must be an int or a sequence of ints, got {type(col).__name__}"
                ) from None
            if not -sys.maxsize - 1 <= index <= sys.maxsize:
                raise OverflowError("column index does not fit in a platform integer")
            columns.append(index)
    types = list(_leaves(dtype)) if dtype.names is not None or dtype.subdtype else None
    if types is not None and columns is not None and len(types) != len(columns):
        raise TypeError(
            "If a structured dtype is provided, usecols must match its fields. "
            f"But {len(columns)} usecols were given and the number of fields is {len(types)}."
        )
    width = None
    output = []
    for i, row in enumerate(rows):
        n = len(row)
        if width is None:
            width = n if columns is None else len(columns)
            if types is not None and len(types) != width:
                raise ValueError(
                    f"the dtype passed requires {len(types)} columns but {width} were found"
                )
            if isinstance(converters, dict) and columns is None:
                for k in converters:
                    if not -n <= k < n:
                        raise ValueError(
                            f"converter specified for column {k} outside input"
                        )
        elif columns is None and width != n:
            raise ValueError(
                f"the number of columns changed from {width} to {n} at row {i + 1}"
            )
        values = []
        for j, k in enumerate(range(n) if columns is None else columns):
            if not -n <= k < n:
                raise ValueError(
                    f"invalid column index {k} at row {i + 1} with {n} columns"
                )
            token = row[k]
            t = dtype if types is None else types[j]
            conv = converters
            if isinstance(conv, dict):
                conv = conv.get(k, conv.get(k + n if k < 0 else k - n))
            try:
                if conv is None:
                    value = (
                        token.encode("latin1")
                        if c_byte_converters
                        else _convert(token, t, imaginary_unit)
                    )
                else:
                    value = conv(token.encode("latin1") if byte_converters else token)
                    if t.kind == "U" and isinstance(value, bytes):
                        value = value.decode("latin1" if byte_converters else encoding)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"could not convert string {token!r} to {t} at row {i}, column {k % n + 1}."
                ) from exc
            values.append(value)
        output.append(_record(dtype, iter(values)) if types is not None else values)
    if not output:
        width = 1 if columns is None else len(columns)
        return empty((0, width) if types is None else (0,), dtype)
    return asarray(output, dtype=dtype)


class _CastingMethod:
    """Resolve a pair of descriptors and apply a one-dimensional casting loop."""

    def __init__(self, source, target):
        self.source, self.target = source, target
        self._supports_unaligned = not any(d._code in "SUO" for d in (source, target))

    def _resolve_descriptors(self, dtypes, /):
        from .._dtype import can_cast, _chars

        if not isinstance(dtypes, tuple) or len(dtypes) != 2:
            raise TypeError("expected a pair of descriptors")
        a, b = dtypes
        if type(a) is not self.source or b is not None and type(b) is not self.target:
            raise TypeError("descriptor does not match the bound casting method")
        if b is None:
            if self.source is self.target:
                b = a if a.isnative else a.newbyteorder("=")
            elif a.kind == "O" and self.target._code in "SUVmM":
                raise TypeError(
                    "casting from object to the parametric DType requires an explicit descriptor"
                )
            elif self.target._code in "SU":
                b = descriptor(self.target._code + str(_chars(a)))
            elif self.target._code == "V":
                b = descriptor("V" + str(a.itemsize))
            else:
                b = self.target()
        numeric = a.kind in "biufc" and b.kind in "biufc"
        level = next(
            (
                i
                for i, mode in enumerate(("no", "equiv", "safe", "same_kind", "unsafe"))
                if can_cast(a, b, mode)
            ),
            -1,
        )
        if level < 0:
            return -1, None, None
        view = 0 if level == 0 else None
        if (
            a.kind == b.kind
            and a.kind in "mM"
            and a.unit == "generic"
            and a.isnative == b.isnative
        ):
            view = 0
        if (
            a.kind == b.kind
            and a.kind in "SU"
            and a.itemsize >= b.itemsize
            and a.isnative == b.isnative
        ):
            view = 0
        if a.fields and b.fields and len(a.names) == len(b.names):
            pairs = [
                (a.fields[n], b.fields[m])
                for n, m in zip(a.names, b.names, strict=True)
            ]
            if all(x[0] == y[0] for x, y in pairs):
                level = 0 if a == b else 1 if a.names == b.names else 2
                offsets = {x[1] - y[1] for x, y in pairs}
                if len(offsets) == 1 and next(iter(offsets)) >= 0:
                    view = offsets.pop()
        elif a.fields and len(a.names) == 1 and not b.fields:
            field, start = a.fields[a.names[0]][:2]
            if field == b:
                view = start
        elif (
            (a.subdtype or b.subdtype) and a.itemsize == b.itemsize and a.base == b.base
        ):
            view = 0
        elif (
            b.kind == "V"
            and not b.fields
            and not b.subdtype
            and a.itemsize >= b.itemsize
            and not a.hasobject
        ):
            view = 0
        if self.source is not self.target and "O" not in (a.kind, b.kind):
            if not a.isnative:
                a = a.newbyteorder("=")
            if not b.isnative:
                b = b.newbyteorder("=")
        return level | (64 if numeric else 0), (a, b), view

    def _simple_strided_call(self, operands, /):
        from .._array import ndarray

        if (
            not isinstance(operands, tuple)
            or len(operands) != 2
            or not all(isinstance(a, ndarray) for a in operands)
        ):
            raise TypeError("expected two arrays")
        src, dst = operands
        _, (a, b), _ = self._resolve_descriptors((src.dtype, dst.dtype))
        if a != src.dtype or b != dst.dtype:
            raise TypeError("the loop requires native byte order")
        if src.ndim != 1 or dst.shape != src.shape:
            raise ValueError("strided loops require equal-length vectors")
        if dst._storage.readonly:
            raise ValueError("output is read-only")
        if (
            a.kind == b.kind
            and b.kind in "mM"
            and a.unit != "generic"
            and b.unit == "generic"
        ):
            raise ValueError("cannot convert times to a generic unit")
        if not self._supports_unaligned and not (
            src.flags.aligned and dst.flags.aligned
        ):
            raise ValueError("unaligned operands")
        dst[...] = src


def _get_castingimpl(source, target, /):
    if not all(
        isinstance(t, type) and issubclass(t, descriptor) for t in (source, target)
    ):
        raise TypeError("expected two dtype classes")
    return _CastingMethod(source, target)


class _ScaledFloatTestDType(descriptor):
    """A parametric float whose stored doubles are in units of scaling."""

    __module__ = __package__.rpartition(".")[0]
    _code = "\0"

    def __new__(cls, scaling=1.0):
        return object.__new__(cls)

    def __init__(self, scaling=1.0):
        if isinstance(scaling, type(self)):
            scaling = scaling.get_scaling()
        self._scaling = float(scaling)
        self.fields = self.names = self.subdtype = self.metadata = None
        self.shape = ()
        self.unit = "generic"
        self.isalignedstruct = False
        self.kind = self.char = self._code
        self.byteorder = "|"
        self.alignment = self.itemsize = 8
        self.num = -1
        self.name = type(self).__name__ + "64"

    isbuiltin = 0
    flags = 96

    def __repr__(self):
        return f"{type(self).__name__}(scaling={self._scaling!r})"

    __str__ = __repr__
    str = property(__repr__)

    def __reduce__(self):
        return type(self), (self._scaling,)

    def newbyteorder(self, new_order="S", /):
        return self

    def get_scaling(self):
        return self._scaling

    def scaled_by(self, factor):
        return type(self)(self._scaling * factor)

    def convert(self, value, casting=False):
        return float(value)

    scalar = convert

    def _promote(self, other):
        if other.kind == "O":
            return other
        if other.char == "d":
            other = type(self)()
        if not isinstance(other, type(self)):
            raise TypeError(f"No common DType for {self} and {other}")
        return max(self, other, key=lambda dt: dt._scaling)

    @staticmethod
    def _factor(source, target):
        num = getattr(source, "_scaling", 1.0)
        den = getattr(target, "_scaling", 1.0)
        ratio = num / den if den else 0.0
        if not 0.0 < abs(ratio) < float("inf"):
            raise TypeError("error raised inside the core-loop: non-finite factor!")
        return ratio

    @staticmethod
    def _can_cast(a, b, casting):
        if a.kind == "O":
            return casting == "unsafe"
        if b.kind == "O":
            return casting in ("safe", "same_kind", "unsafe")
        if b.kind == "b":
            return casting in ("same_kind", "unsafe")
        if a.char not in ("d", "\0") or b.char not in ("d", "\0"):
            return False
        x = getattr(a, "_scaling", 1.0)
        y = getattr(b, "_scaling", 1.0)
        return (
            x == y
            or (x == -y and casting != "no")
            or casting in ("same_kind", "unsafe")
        )


def _get_sfloat_dtype():
    return _ScaledFloatTestDType


def _discover_array_parameters(obj, dtype=None):
    """Resolve a descriptor and shape before allocating a destination buffer."""
    from .._array import _object_shape, _flatten, _inferred

    if isinstance(dtype, type) and issubclass(dtype, descriptor):
        code = dtype._code
        dt = (
            dtype()
            if not dtype._legacy
            else descriptor({"S": "S1", "U": "U1", "V": "V8"}.get(code, code))
        )
    else:
        dt = None if dtype is None else descriptor(dtype)
    if dt is not None and dt.kind == "O":
        shape, values = _object_shape(obj)
    else:
        values = []
        shape = _flatten(obj, values, dt is not None and dt.fields is not None)
    return dt or _inferred(values), shape
