"""CPU buffer interchange with standard-library ctypes objects."""

import ctypes
from ._array import asarray, ndarray
from ._dtype import dtype as descriptor
from ._io import frombuffer
from ._layout import size_of

c_intp = ctypes.c_ssize_t
_types = {
    "b1": ctypes.c_bool,
    "i1": ctypes.c_int8,
    "u1": ctypes.c_uint8,
    "i2": ctypes.c_int16,
    "u2": ctypes.c_uint16,
    "i4": ctypes.c_int32,
    "u4": ctypes.c_uint32,
    "i8": ctypes.c_int64,
    "u8": ctypes.c_uint64,
    "f4": ctypes.c_float,
    "f8": ctypes.c_double,
}


def as_ctypes_type(dtype):
    return _layout_type(descriptor(dtype), record_buffer=False)


def _layout_type(dt, record_buffer):
    if dt.fields:
        fields = []
        offset = 0
        for i, name in enumerate(dt.names):
            t, start = dt.fields[name][:2]
            if start < offset:
                raise ValueError("overlapping fields")
            if start > offset:
                fields.append((f"_pad{i}", ctypes.c_char * (start - offset)))
            fields.append((name, _layout_type(t, record_buffer)))
            offset = start + t.itemsize
        if offset < dt.itemsize:
            fields.append(("_tail", ctypes.c_char * (dt.itemsize - offset)))
        return type(
            "struct",
            (ctypes.Structure,),
            {"_layout_": "ms", "_pack_": 1, "_fields_": fields},
        )
    if dt.subdtype:
        t = _layout_type(dt.base, record_buffer)
        for d in dt.shape[::-1]:
            t = t * d
        return t
    if record_buffer:
        if dt.kind in "mM" or dt.hasobject:
            raise BufferError("record field cannot be represented by a buffer")
        if dt.kind == "U":
            return _layout_type(descriptor(dt.byteorder + "u4"), True) * (
                dt.itemsize // 4
            )
        if dt.kind in "SV":
            return ctypes.c_char * dt.itemsize
    t = _types.get(dt.kind + str(dt.itemsize))
    if t is None:
        raise NotImplementedError("no matching ctypes scalar")
    return t.__ctype_be__ if dt.order == "big" else t.__ctype_le__


def _record_buffer(dt, raw, offset, shape, readonly):
    """Use a stdlib structure to carry record boundaries and own the export."""
    try:
        layout = _layout_type(dt, record_buffer=True)
    except (NotImplementedError, ValueError) as exc:
        raise BufferError("unsupported record layout") from exc
    if issubclass(layout, ctypes.Array):
        # The bytes of an opaque void scalar form one element.
        layout = type("record", (ctypes.Structure,), {"_fields_": [("data", layout)]})
    if ctypes.sizeof(layout) != dt.itemsize:
        raise BufferError("record layout does not match its storage")
    for length in reversed(shape):
        layout = layout * length
    if memoryview(raw).readonly:
        obj = layout.from_buffer_copy(raw, offset)
        readonly = True
    else:
        obj = layout.from_buffer(raw, offset)
    export = memoryview(obj)
    return export.toreadonly() if readonly else export


def as_ctypes(obj):
    a = asarray(obj)
    if not a.flags.c_contiguous or a._storage.readonly:
        raise TypeError("expected writable C-order storage")
    t = as_ctypes_type(a.dtype)
    for d in a.shape[::-1]:
        t = t * d
    out = t.from_buffer(
        a._storage.raw, a._storage.offset + a._offset * a._storage.pitch
    )
    out._array_owner = a
    return out


def as_array(obj, shape=None):
    if isinstance(obj, ctypes._Pointer):
        if shape is None:
            raise TypeError("pointer operands require a shape")
        t = obj._type_
        for n in reversed(shape):
            t = t * n
        obj = ctypes.cast(obj, ctypes.POINTER(t)).contents
    t = type(obj)
    dims = []
    while issubclass(t, ctypes.Array):
        dims.append(t._length_)
        t = t._type_
    dt = next((name for name, v in _types.items() if v == t), None)
    if dt is None:
        raise TypeError("unknown ctypes element type")
    return frombuffer(obj, dt, size_of(dims)).reshape(tuple(dims))


def ndpointer(dtype=None, ndim=None, shape=None, flags=None):
    dt = descriptor(dtype) if dtype is not None else None
    requirements = flags.split(",") if isinstance(flags, str) else flags or ()

    class ArrayPointer(ctypes.c_void_p):
        @classmethod
        def from_param(cls, obj):
            if not isinstance(obj, ndarray) or dt is not None and obj.dtype != dt:
                raise TypeError("unexpected array type")
            if (
                ndim is not None
                and obj.ndim != ndim
                or shape is not None
                and obj.shape != tuple(shape)
            ):
                raise TypeError("unexpected array shape")
            if not all(obj.flags[name.strip()] for name in requirements):
                raise TypeError("incompatible array layout")
            return as_ctypes(obj)

    return ArrayPointer


def load_library(libname, loader_path):
    """Resolve an explicitly requested library relative to a file or directory."""
    from pathlib import Path
    from importlib.machinery import EXTENSION_SUFFIXES
    import os

    base = Path(os.fsdecode(loader_path)).resolve()
    if not base.is_dir():
        base = base.parent
    name = os.fsdecode(libname)
    for ext in ("", *EXTENSION_SUFFIXES, ".so", ".dylib", ".dll"):
        target = base / (name + ext)
        if target.is_file():
            return ctypes.CDLL(str(target))
    raise OSError(f"no file with expected extension for {name}")


def _buffer_address(buf):
    if memoryview(buf).readonly:

        class PyBuffer(ctypes.Structure):
            _fields_ = [
                ("buf", ctypes.c_void_p),
                ("obj", ctypes.c_void_p),
                ("len", ctypes.c_ssize_t),
                ("itemsize", ctypes.c_ssize_t),
                ("readonly", ctypes.c_int),
                ("ndim", ctypes.c_int),
                ("format", ctypes.c_void_p),
                ("shape", ctypes.c_void_p),
                ("strides", ctypes.c_void_p),
                ("suboffsets", ctypes.c_void_p),
                ("internal", ctypes.c_void_p),
            ]

        info = PyBuffer()
        ctypes.pythonapi.PyObject_GetBuffer(
            ctypes.py_object(buf), ctypes.byref(info), 0
        )
        try:
            start = info.buf
        finally:
            ctypes.pythonapi.PyBuffer_Release(ctypes.byref(info))
    else:
        start = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    return start


class _ArrayCTypes:
    def __init__(self, a):
        self._array = a
        self.shape = self.shape_as(c_intp)
        self.strides = self.strides_as(c_intp)

    @property
    def data(self):
        a = self._array
        if not a.size:
            return 0
        buf = a._storage.raw
        if isinstance(buf, list):
            if a.dtype.kind != "O" or not hasattr(buf, "pointers"):
                raise TypeError("structured object arrays have no packed pointer table")
            buf = buf.pointers()
        start = _buffer_address(buf)
        return start + a._storage.offset + a._offset * a._storage.pitch

    def data_as(self, obj):
        p = ctypes.cast(self.data, obj)
        p._array = self._array
        return p

    def shape_as(self, obj):
        return (
            (obj * self._array.ndim)(*self._array.shape) if self._array.ndim else None
        )

    def strides_as(self, obj):
        return (
            (obj * self._array.ndim)(*self._array.strides) if self._array.ndim else None
        )

    @property
    def _as_parameter_(self):
        return self.data_as(ctypes.c_void_p)
