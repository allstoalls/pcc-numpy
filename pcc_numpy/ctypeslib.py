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
    dt = descriptor(dtype)
    if dt.fields:
        fields = []
        offset = 0
        for i, (name, (t, start)) in enumerate(dt.fields.items()):
            if start < offset:
                raise ValueError("overlapping fields")
            if start > offset:
                fields.append((f"_pad{i}", ctypes.c_char * (start - offset)))
            fields.append((name, as_ctypes_type(t)))
            offset = start + t.itemsize
        if offset < dt.itemsize:
            fields.append(("_tail", ctypes.c_char * (dt.itemsize - offset)))
        return type("struct", (ctypes.Structure,), {"_pack_": 1, "_fields_": fields})
    if dt.subdtype:
        t = as_ctypes_type(dt.base)
        for d in dt.shape[::-1]:
            t = t * d
        return t
    t = _types.get(dt.kind + str(dt.itemsize))
    if t is None:
        raise NotImplementedError("no matching ctypes scalar")
    return t.__ctype_be__ if dt.order == "big" else t.__ctype_le__


def as_ctypes(obj):
    a = asarray(obj)
    if not a.flags.c_contiguous or a._data.readonly:
        raise TypeError("expected writable C-order storage")
    t = as_ctypes_type(a.dtype)
    for d in a.shape[::-1]:
        t = t * d
    out = t.from_buffer(a._data.raw, a._data.offset + a._offset * a._data.pitch)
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
