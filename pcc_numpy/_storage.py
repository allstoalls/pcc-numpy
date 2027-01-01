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
        return tuple(_decode(raw, pos + offset, t) for t, offset in dt._field_layout())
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
            .decode(
                "utf-32-" + ("le" if dt.order == "little" else "be"), "surrogatepass"
            )
            .rstrip("\0")
        )
    if kind == "V":
        return bytes(data)
    v = int.from_bytes(data, dt.order, signed=kind in "imM")
    if kind == "\0":
        return from_bits(v, n) * dt.get_scaling()
    if kind == "f":
        return from_bits(v, n)
    return bool(v) if kind == "b" else v


def _encode(raw, pos, dt, value):
    n, kind = dt.itemsize, dt.kind
    if dt.fields is not None:
        for (t, off), v in zip(dt._field_layout(), value, strict=True):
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
    if kind == "O":
        # The Python owners remain in the object slots. This exports the
        # same pointer bytes as a plain object array, also in nested records.
        data = id(value).to_bytes(n, sys.byteorder)
    elif kind == "U":
        data = value.encode(
            "utf-32-" + ("le" if dt.order == "little" else "be"), "surrogatepass"
        )
    elif kind in "SV":
        data = bytes(value)
    else:
        if kind == "\0":
            from math import copysign

            factor = dt.get_scaling()
            value *= 1.0 / factor if factor else copysign(float("inf"), factor)
            kind = "f"
        number = float_bits(value, n) if kind == "f" else int(value)
        data = number.to_bytes(n, dt.order, signed=kind in "imM")
    raw[pos : pos + n] = data[:n].ljust(n, b"\0")


class _ObjectSlots(list):
    """Keep strong references separate from an optional pointer export.

    Foreign writers may clear slots. Only Python assignments install new
    references. Never dereference an unrecognized raw address.
    """

    _table = None

    def pointers(self):
        if self._table is None:
            self._table = bytearray().join(
                id(x).to_bytes(8, sys.byteorder) for x in self
            )
        return self._table

    def is_null(self, index):
        start = (index % len(self)) * 8
        return self._table is not None and not any(self._table[start : start + 8])

    def __getitem__(self, index):
        value = super().__getitem__(index)
        if self._table is not None and not isinstance(index, slice):
            start = (index % len(self)) * 8
            address = int.from_bytes(self._table[start : start + 8], sys.byteorder)
            if address == 0:
                if value is not None:
                    super().__setitem__(index, None)
                return None
            if address != id(value):
                raise ValueError("object slot contains an unowned pointer")
        return value

    def __setitem__(self, index, value):
        if isinstance(index, slice):
            positions = range(*index.indices(len(self)))
            if len(positions) != len(value):
                raise ValueError("cannot resize an object buffer")
            if self._table is not None:
                for i, v in zip(positions, value, strict=True):
                    self[i] = v
                return
        elif self._table is not None:
            start = (index % len(self)) * 8
            self._table[start : start + 8] = id(value).to_bytes(8, sys.byteorder)
        super().__setitem__(index, value)


def _read_record(raw, pos, dt, owned):
    """Read packed fields while keeping object pointers tied to owned values."""
    if dt.fields is not None:
        return tuple(
            _read_record(raw, pos + off, field, value)
            for (field, off), value in zip(dt._field_layout(), owned, strict=True)
        )
    if dt.subdtype is not None:
        return tuple(
            _read_record(raw, pos + i * dt.base.itemsize, dt.base, value)
            for i, value in enumerate(owned)
        )
    if dt.kind == "O":
        address = int.from_bytes(raw[pos : pos + dt.itemsize], sys.byteorder)
        if not address:
            return None
        if address != id(owned):
            raise ValueError("object field contains an unowned pointer")
        return owned
    return _decode(raw, pos, dt)


class _RecordSlots(list):
    """Python tuples own the fields. Allocate a packed mirror only on export."""

    def __init__(self, values, dt):
        super().__init__(values)
        self.dt = dt
        self._packed = None

    def export_records(self):
        if self._packed is None:
            raw = bytearray(self.dt.itemsize * len(self))
            for i, record in enumerate(self):
                _encode(raw, i * self.dt.itemsize, self.dt, record)
            self._packed = raw
        return self._packed

    def __getitem__(self, index):
        if self._packed is None:
            return super().__getitem__(index)
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        value = super().__getitem__(index)
        start = (index % len(self)) * self.dt.itemsize
        value = _read_record(self._packed, start, self.dt, value)
        super().__setitem__(index, value)
        return value

    def __setitem__(self, index, value):
        if self._packed is not None:
            if isinstance(index, slice):
                for i, record in zip(
                    range(*index.indices(len(self))), value, strict=True
                ):
                    self[i] = record
                return
            start = (index % len(self)) * self.dt.itemsize
            _encode(self._packed, start, self.dt, value)
        super().__setitem__(index, value)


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
        if (
            dt.kind == "O"
            and isinstance(raw, list)
            and not isinstance(raw, _ObjectSlots)
            and count
        ):
            raw = _ObjectSlots(raw)
        elif dt.fields is not None and dt.hasobject and type(raw) is list and count:
            raw = _RecordSlots(raw, dt)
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
                    for i, field in enumerate(self.dtype._field_layout())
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


class StringBuffer(Buffer):
    """Fixed-size headers with inline UTF-8 and an array-owned byte arena.

    The long form holds an offset and byte count. When a value outgrows its
    reservation, a Python bytes object owns it and the offset field becomes a
    slot number. No Python object addresses are written to the headers.
    """

    MISSING = 0x80
    INITIALIZED = 0x40
    EXTERNAL = 0x20
    LONG = 0x10

    def __init__(self, dt, count):
        super().__init__(dt, count, bytearray(dt.itemsize * count))
        from threading import RLock

        # A read-only view shares the header, arena and overflow table. It
        # must use the same lock to read a complete entry during a resize.
        self._lock = RLock()
        self.arena = bytearray()
        self.overflow = {}
        self.capacity = {}

    def toreadonly(self):
        from copy import copy

        result = copy(self)
        result.readonly = True
        return result

    def _header(self, i):
        pos = i * self.pitch
        data = self.raw[pos : pos + self.pitch]
        if sys.byteorder == "big":
            data.reverse()
        return data

    def __getitem__(self, i):
        with self._lock:
            return self._read(i)

    def _read(self, i):
        data = self._header(i)
        flags = data[-1]
        if flags & self.MISSING:
            return self.dtype.na_object
        if flags & self.EXTERNAL:
            if flags & self.LONG:
                return self.overflow[i].decode("utf8")
            return data[: flags & 15].decode("utf8")
        n = self.pitch // 2
        size = int.from_bytes(data[n:-1], "little")
        start = int.from_bytes(data[:n], "little")
        return self.arena[start : start + size].decode("utf8")

    def __setitem__(self, i, value):
        if self.readonly:
            raise ValueError("assignment destination is read-only")
        # Conversion can fail or call user code. Do it before touching a
        # live slot so that a failed write leaves the previous value intact.
        missing = self.dtype.matches_na(value)
        encoded = b"" if missing or not value else value.encode("utf8")
        with self._lock:
            self._write(i, encoded, missing)

    def _write(self, i, encoded, missing):
        old = self._header(i)
        n = self.pitch // 2
        start = int.from_bytes(old[:n], "little")
        data = bytearray(self.pitch)
        if not encoded:
            # An empty value keeps any existing reservation. It cannot be
            # read as a string again until a subsequent nonempty write.
            if old[-1] & self.INITIALIZED:
                data[-1] = old[-1] & (self.INITIALIZED | self.EXTERNAL)
                if not data[-1] & self.EXTERNAL:
                    data[:n] = old[:n]
            if missing:
                data[-1] |= self.MISSING
        else:
            size = len(encoded)
            flags = self.INITIALIZED
            if size < self.pitch:
                data[:size] = encoded
                flags |= self.EXTERNAL | size
            else:
                if not old[-1] & self.INITIALIZED:
                    prefix = 1 if size < 256 else n
                    start = len(self.arena) + prefix
                    self.capacity[start] = size
                    self.arena.extend(size.to_bytes(prefix, "little"))
                    self.arena.extend(encoded)
                elif (
                    not old[-1] & self.EXTERNAL and self.capacity.get(start, 0) >= size
                ):
                    self.arena[start : start + size] = encoded
                else:
                    flags |= self.EXTERNAL | self.LONG
                    start = i
                    self.overflow[i] = encoded
                data[:n] = start.to_bytes(n, "little")
                data[n:-1] = size.to_bytes(n - 1, "little")
            data[-1] = flags
        if not data[-1] & self.LONG:
            self.overflow.pop(i, None)
        if sys.byteorder == "big":
            data.reverse()
        pos = i * self.pitch
        self.raw[pos : pos + self.pitch] = data
