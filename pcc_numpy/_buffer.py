"""PEP 3118 layout descriptions for Python-owned storage on Python 3.12+.

memoryview.cast cannot describe non-native types, record fields or arbitrary
strides. Use the interpreter's public buffer descriptor for metadata only.
The PEP 688 exporter pins both the source bytes and the description.
"""

import ctypes as c
import sys
import weakref

_active = weakref.WeakSet()

from ._layout import c_strides, size_of


class PyBuffer(c.Structure):
    _fields_ = [
        ("buf", c.c_void_p),
        ("obj", c.c_void_p),
        ("len", c.c_ssize_t),
        ("itemsize", c.c_ssize_t),
        ("readonly", c.c_int),
        ("ndim", c.c_int),
        ("format", c.c_char_p),
        ("shape", c.POINTER(c.c_ssize_t)),
        ("strides", c.POINTER(c.c_ssize_t)),
        ("suboffsets", c.POINTER(c.c_ssize_t)),
        ("internal", c.c_void_p),
    ]


_from_buffer = c.PYFUNCTYPE(c.py_object, c.POINTER(PyBuffer))(
    ("PyMemoryView_FromBuffer", c.pythonapi)
)


def _format(dt, address, shape, strides):
    order = "@"

    def describe(t, offset):
        nonlocal order
        if t.fields is not None:
            parts = ["T{"]
            cursor = 0
            for name in t.names:
                field, start = t.fields[name][:2]
                if start < cursor:
                    raise ValueError(
                        "overlapping or out-of-order fields are not representable as buffers"
                    )
                if ":" in name or "\0" in name:
                    raise ValueError("invalid buffer field name")
                parts.append("x" * (start - cursor))
                parts.append(describe(field, offset + start))
                parts.append(f":{name}:")
                cursor = start + field.itemsize
            return "".join(parts) + "}"
        if t.subdtype:
            dims = ",".join(map(str, t.shape))
            return "(" + dims + ")" + describe(t.base, offset)
        if t.kind in "MmT" or t.hasobject or t.kind == "\0":
            raise ValueError(f"cannot include dtype {t} in a buffer")
        marker = t.byteorder
        if marker == "=":
            align = t.alignment
            if (address + offset) % align == 0 and all(
                n < 2 or s % align == 0 for n, s in zip(shape, strides, strict=True)
            ):
                marker = "@"
            elif t.char in "gG":
                marker = "^"
        elif marker in "<>" and t.char in "gG":
            raise ValueError("cannot expose a non-native long double")
        prefix = ""
        if marker not in ("|", order):
            prefix = order = marker
        code = t.char
        if code in "FDG":
            code = "Z" + code.lower()
        elif code in "lL" and marker != "@" and t.itemsize == 8:
            code = "q" if code == "l" else "Q"
        elif t.kind == "U":
            code = f"{t.itemsize // 4}w"
        elif t.kind == "S":
            code = f"{t.itemsize}s"
        elif t.kind == "V":
            code = f"{t.itemsize}x"
        return prefix + code

    return describe(dt, 0).encode("utf-8")


class _Export:
    def __init__(self, raw, offset, dt, shape, strides, readonly):
        from .ctypeslib import _buffer_address

        size = dt.itemsize * size_of(shape)
        if not dt.itemsize or size > sys.maxsize or len(shape) > 64:
            raise BufferError("invalid buffer dimensions")
        self.data = memoryview(raw).cast("B")
        if not size:
            # No byte is accessible, but the buffer API requires a non-null pointer.
            offset = 0
            if not self.data.nbytes:
                self.data = memoryview(bytearray(1))
        else:
            low = high = offset
            for n, step in zip(shape, strides, strict=True):
                delta = (n - 1) * step
                low += min(0, delta)
                high += max(0, delta)
            if low < 0 or high + dt.itemsize > self.data.nbytes:
                raise BufferError("view would exceed the array buffer")
        address = _buffer_address(self.data) + offset
        layout = c.c_ssize_t * len(shape)
        self.info = PyBuffer(
            address,
            None,
            size,
            dt.itemsize,
            readonly or self.data.readonly,
            len(shape),
            _format(dt, address, shape, strides),
            layout(*shape),
            layout(*strides),
            None,
            None,
        )
        _active.add(self)

    def __buffer__(self, flags, /):
        if flags & 1 and self.info.readonly:
            raise BufferError("buffer is read-only")
        # Returned only to memoryview(self), whose PEP 688 wrapper keeps this
        # exporter alive until the last derived view has been released.
        return _from_buffer(self.info)


def _layout(a, owner):
    # Keep only immutable layout data. A cached buffer would pin the exporter.
    key = a.shape, a.strides, a.itemsize
    cached = getattr(owner, "_buffer_info", None)
    if cached is not None:
        if type(cached) is not tuple or len(cached) != 2:
            raise RuntimeError(
                f"{type(owner)} appears to be C subclassed with invalid buffer info"
            )
        if cached[0] == key:
            return cached[1]
    shape, strides, width = key
    if a.flags.c_contiguous:
        strides = tuple(x * width for x in c_strides(shape))
    elif a.flags.f_contiguous:
        strides = tuple(x * width for x in c_strides(shape[::-1])[::-1])
    owner._buffer_info = key, strides
    return strides


def export(a, flags, *, scalar=False, source=None):
    data = a._storage
    if data.readonly and flags & 1:
        raise BufferError("array is read-only")
    if getattr(data, "unbacked", False):
        raise BufferError("view would exceed the array buffer")
    strides = _layout(a, a if source is None else source)
    owner = _Export(
        data.raw,
        data.offset + a._offset * data.pitch,
        a.dtype,
        a.shape,
        strides,
        scalar or data.readonly,
    )
    owner.obj = a if source is None else source
    return memoryview(owner)


def _start(view):
    info = PyBuffer()
    # PyBUF_FULL_RO requests the address even when the view is strided.
    c.pythonapi.PyObject_GetBuffer(c.py_object(view), c.byref(info), 0x11C)
    try:
        return info.buf
    finally:
        c.pythonapi.PyBuffer_Release(c.byref(info))


def _backing(view):
    """Match a view to a pinned buffer. Never dereference an external address."""
    from .ctypeslib import _buffer_address

    if not view.nbytes:
        return memoryview(bytearray()), 0, view
    start = _start(view)
    low = high = start
    for n, step in zip(view.shape, view.strides, strict=True):
        extent = (n - 1) * step
        low += min(extent, 0)
        high += max(extent, 0)
    high += view.itemsize
    for owner in _active:
        data = owner.data
        base = _buffer_address(data)
        if base <= low and high <= base + data.nbytes:
            return (
                data,
                start - base,
                owner
                if owner.info.buf == start
                and owner.obj.shape == view.shape
                and owner.obj.strides == view.strides
                and owner.info.readonly == view.readonly
                else view,
            )
    if view.c_contiguous:
        return view.cast("B"), 0, view
    try:
        raw = memoryview(view.obj).cast("B")
    except (TypeError, BufferError):
        raw = None
    if raw is not None and raw.nbytes:
        base = _buffer_address(raw)
        if base <= low and high <= base + raw.nbytes:
            return raw, start - base, view
    raise BufferError("cannot locate a contiguous owner for the supplied view")


def import_view(view):
    from math import gcd
    from ._array import ndarray
    from ._core._internal import _dtype_from_pep3118
    from ._storage import Buffer

    if view.suboffsets:
        raise BufferError("NumPy currently does not support buffers with suboffsets")
    if view.format.endswith("O"):
        from ._interop import object_buffer

        return object_buffer(view)
    try:
        dt = _dtype_from_pep3118(view.format)
    except (TypeError, ValueError, NotImplementedError) as exc:
        raise ValueError(
            f"{view.format!r} is not a valid PEP 3118 buffer format string"
        ) from exc
    if dt.itemsize != view.itemsize and isinstance(view.obj, (c.Structure, c.Array)):
        # Older ctypes format strings omit padding. Recover offsets only
        # from an actual ctypes owner with the same fixed-size element.
        from ._core._dtype_ctypes import dtype_from_ctypes_type

        element = type(view.obj)
        while issubclass(element, c.Array):
            element = element._type_
        if issubclass(element, c.Structure) and c.sizeof(element) == view.itemsize:
            dt = dtype_from_ctypes_type(element)
    if dt.hasobject or dt.itemsize != view.itemsize:
        raise ValueError(f"buffer format {view.format!r} does not match its itemsize")
    raw, start, base = _backing(view)
    pitch = gcd(view.itemsize, *view.strides)
    a = object.__new__(ndarray)
    a._shape = view.shape + dt.shape
    a._dtype = dt.base
    pitch = gcd(pitch, dt.base.itemsize)
    a._strides = tuple(s // pitch for s in view.strides) + tuple(
        step * dt.base.itemsize // pitch for step in c_strides(dt.shape)
    )
    a._offset = 0
    a._base = base
    a._storage = Buffer(a.dtype, 0, raw, start, pitch, view.readonly)
    return a
