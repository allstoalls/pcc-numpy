"""Low-level array, numeric and text input interfaces."""

import codecs
from itertools import islice
import operator
import re

from .._array import asarray, empty
from .._dispatch import _ArrayFunctionDispatcher as _ArrayFunctionDispatcher
from .._dtype import dtype as descriptor
from .._layout import size_of


# The Python loops have no architecture-specific SIMD dispatch.
__cpu_features__ = {}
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


def _records(lines, delimiter, comment, quote, encoding):
    fields = []
    chars = []
    quoted = present = False
    for raw in lines:
        line = _text(raw, encoding)
        if not quoted and (not quote or quote not in line):
            if comment:
                line = line.partition(comment)[0]
            line = line.rstrip("\r\n")
            if "\r" in line or "\n" in line:
                raise ValueError(
                    "Found an unquoted embedded newline within a single line"
                )
            if line:
                cells = line.split(delimiter)
                if cells:
                    yield cells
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
    rows = _records(islice(lines, skiplines, None), delimiter, comment, quote, encoding)
    if max_rows >= 0:
        rows = islice(rows, max_rows)
    columns = None if usecols is None else tuple(map(operator.index, usecols))
    types = list(_leaves(dtype)) if dtype.names is not None or dtype.subdtype else None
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
                    value = _convert(token, t, imaginary_unit)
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
