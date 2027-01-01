"""Fixed-width storage and IEEE conversions using Python buffers."""

import sys

from . import _extended

_INF = float("inf")
_NAN = float("nan")


def _shift_even(number, bits):
    if bits <= 0:
        return number << -bits
    high, low = divmod(number, 1 << bits)
    halfway = 1 << (bits - 1)
    return high + (low > halfway or (low == halfway and high % 2))


def float_bits(x, width):
    """Round binary64 to a target format, including ties and subnormals."""
    if width == 16:
        return _extended.encode(x)
    raw = bytearray(8)
    memoryview(raw).cast("d")[0] = float(x)
    bits = int.from_bytes(raw, sys.byteorder)
    if width == 8:
        return bits
    n, bias = (10, 15) if width == 2 else (23, 127)
    sign = (bits >> 63) << (8 * width - 1)
    e = (bits >> 52) & 2047
    m = bits & ((1 << 52) - 1)
    if e == 2047:
        return sign | ((2 * bias + 1) << n) | ((1 << (n - 1)) if m else 0)
    if not e:
        return sign
    e += bias - 1023
    if e <= 0:
        return sign | _shift_even(m | (1 << 52), 53 - n - e)
    if e > 2 * bias:
        return sign | ((2 * bias + 1) << n)
    return sign | ((e << n) + _shift_even(m, 52 - n))


def from_bits(bits, width):
    if width == 16:
        return _extended.decode(bits)
    if width == 2:
        e, m = (bits & 32767) >> 10, bits & 1023
        if e == 31:
            value = _NAN if m else _INF
        elif e == 0:
            value = m * (2.0**-24)
        else:
            value = (1024 + m) * (2.0 ** (e - 25))
        return -value if bits & 32768 else value
    raw = int(bits).to_bytes(width, sys.byteorder)
    return memoryview(raw).cast("f" if width == 4 else "d")[0]


def rounded(value, width):
    if width == 16:
        if isinstance(value, _extended.WideFloat):
            return value
        return _extended.decode(_extended.encode(value))
    x = float(value)
    if width == 8:
        return x
    return from_bits(float_bits(x, width), width)


def _decode(raw, pos, dt):
    n, kind = dt.itemsize, dt.kind
    if dt.fields is not None:
        return tuple(_decode(raw, pos + offset, t) for t, offset in dt.fields.values())
    if dt.subdtype is not None:
        t, shape = dt.subdtype
        return tuple(
            _decode(raw, pos + i * t.itemsize, t) for i in range(n // t.itemsize)
        )
    if kind == "c":
        t = dt.component
        constructor = _extended.WideComplex if n == 32 else complex
        return constructor(_decode(raw, pos, t), _decode(raw, pos + t.itemsize, t))
    data = raw[pos : pos + n]
    if kind == "S":
        return bytes(data).rstrip(b"\0")
    if kind == "U":
        return (
            bytes(data)
            .decode("utf-32-" + ("le" if dt.order == "little" else "be"))
            .rstrip("\0")
        )
    if kind == "V":
        return bytes(data)
    v = int.from_bytes(data, dt.order, signed=kind in "imM")
    if kind == "f":
        return from_bits(v, n)
    return bool(v) if kind == "b" else v


def _encode(raw, pos, dt, value):
    n, kind = dt.itemsize, dt.kind
    if dt.fields is not None:
        for (t, off), v in zip(dt.fields.values(), value, strict=True):
            _encode(raw, pos + off, t, v)
        return
    if dt.subdtype is not None:
        t, shape = dt.subdtype
        for i, v in enumerate(value):
            _encode(raw, pos + i * t.itemsize, t, v)
        return
    if kind == "c":
        t = dt.component
        _encode(raw, pos, t, value.real)
        _encode(raw, pos + t.itemsize, t, value.imag)
        return
    if kind == "U":
        data = value.encode("utf-32-" + ("le" if dt.order == "little" else "be"))
    elif kind in "SV":
        data = bytes(value)
    else:
        number = float_bits(value, n) if kind == "f" else int(value)
        data = number.to_bytes(n, dt.order, signed=kind in "imM")
    raw[pos : pos + n] = data[:n].ljust(n, b"\0")


class Buffer:
    """A logical element stream with optional record pitch and field offset."""

    def __init__(self, dt, count, raw=None, offset=0, pitch=None, readonly=False):
        self.dtype = dt
        self.readonly = readonly
        self.offset = offset
        self.pitch = dt.itemsize if pitch is None else pitch
        if raw is None:
            raw = (
                ["" if dt.kind == "T" else dt.convert(0)] * count
                if dt.hasobject
                else bytearray(count * dt.itemsize)
            )
        self.raw = raw
        self.components = None
        self.typed = None
        self.path = ()
        self.columns = None
        if (
            not isinstance(raw, list)
            and dt.isnative
            and not offset
            and self.pitch == dt.itemsize
            and dt.itemsize
            and not len(raw) % dt.itemsize
        ):
            code = {"l": "q", "L": "Q"}.get(dt.char, dt.char)
            if code in "bBhHiIqQfd?":
                self.typed = memoryview(raw).cast(code)
            elif code in ("F", "D"):
                self.components = memoryview(raw).cast("f" if code == "F" else "d")

    def _object_path(self, i):
        """Resolve subarray coordinates and field indices within a Python tuple."""
        if not self.path:
            return i, ()
        indices = list(self.path)
        for k in range(len(indices) - 1, -1, -1):
            if isinstance(indices[k], slice):
                i, indices[k] = divmod(i, indices[k].stop)
        return i, indices

    def __getitem__(self, i):
        if self.typed is not None:
            # Some interpreters read only the low bit of a '?' memoryview.
            # NumPy views treat every nonzero byte as true.
            if self.typed.format == "?":
                return bool(self.raw[i])
            return self.typed[i]
        if self.components is not None:
            return complex(self.components[2 * i], self.components[2 * i + 1])
        if isinstance(self.raw, list):
            i, path = self._object_path(i)
            value = self.raw[i]
            for field in path:
                value = value[field]
            if self.columns is not None:
                value = tuple(value[j] for j in self.columns)
            return value
        return _decode(self.raw, self.offset + i * self.pitch, self.dtype)

    def __setitem__(self, i, value):
        if self.readonly:
            raise ValueError("assignment destination is read-only")
        if self.typed is not None:
            self.typed[i] = value
        elif self.components is not None:
            self.components[2 * i] = value.real
            self.components[2 * i + 1] = value.imag
        elif isinstance(self.raw, list):
            i, path = self._object_path(i)
            if self.columns is not None:
                previous = self.raw[i]
                for field in path:
                    previous = previous[field]
                merged = list(previous)
                for j, v in zip(self.columns, value, strict=True):
                    merged[j] = v
                value = tuple(merged)
            if self.path:
                record = self.raw[i]
                parents = []
                for field in path:
                    parents.append((record, field))
                    record = record[field]
                for record, field in reversed(parents):
                    value = record[:field] + (value,) + record[field + 1 :]
            self.raw[i] = value
        else:
            _encode(self.raw, self.offset + i * self.pitch, self.dtype, value)

    def field(self, dt, offset):
        view = Buffer(dt, 0, self.raw, self.offset + offset, self.pitch, self.readonly)
        if isinstance(self.raw, list) and self.dtype.fields is not None:
            index = next(
                (
                    i
                    for i, field in enumerate(self.dtype.fields.values())
                    if field == (dt, offset)
                ),
                None,
            )
            if index is not None:
                view.path = self.path + (
                    (self.columns[index] if self.columns is not None else index),
                )
            elif not offset and dt.names is not None:
                view.path = self.path
                columns = (
                    self.columns
                    if self.columns is not None
                    else range(len(self.dtype.names))
                )
                view.columns = tuple(
                    columns[self.dtype.names.index(k)] for k in dt.names
                )
            else:
                raise TypeError("object views require compatible record fields")
        return view

    def toreadonly(self):
        view = Buffer(self.dtype, 0, self.raw, self.offset, self.pitch, True)
        view.path = self.path
        view.columns = self.columns
        return view
