"""CPU DLPack and array structure exchange using ctypes capsule layouts.

The protocol definitions are in NumPy 2.4.4, _core/src/common/dlpack/dlpack.h.
An unused capsule releases its owner on destruction. A consumer that renames
the capsule instead calls the managed tensor's deleter when finished.
"""

import ctypes as c
import weakref

from ._dtype import dtype as descriptor
from ._io import frombuffer
from ._layout import check_size, size_of


class Device(c.Structure):
    _fields_ = [("type", c.c_int32), ("id", c.c_int32)]


class Type(c.Structure):
    _fields_ = [("code", c.c_uint8), ("bits", c.c_uint8), ("lanes", c.c_uint16)]


class Tensor(c.Structure):
    _fields_ = [
        ("data", c.c_void_p),
        ("device", Device),
        ("ndim", c.c_int32),
        ("dtype", Type),
        ("shape", c.POINTER(c.c_int64)),
        ("strides", c.POINTER(c.c_int64)),
        ("byte_offset", c.c_uint64),
    ]


_Deleter = c.CFUNCTYPE(None, c.c_void_p)


class Managed(c.Structure):
    _fields_ = [("tensor", Tensor), ("context", c.c_void_p), ("deleter", _Deleter)]


class Versioned(c.Structure):
    _fields_ = [
        ("major", c.c_uint32),
        ("minor", c.c_uint32),
        ("context", c.c_void_p),
        ("deleter", _Deleter),
        ("flags", c.c_uint64),
        ("tensor", Tensor),
    ]


# Capsule names must live as long as any capsule that refers to them.
_NAMES = (b"dltensor", b"dltensor_versioned")
_USED = (b"used_dltensor", b"used_dltensor_versioned")
_CODES = {"i": 0, "u": 1, "f": 2, "c": 5, "b": 6}
_new = c.PYFUNCTYPE(c.py_object, c.c_void_p, c.c_char_p, c.c_void_p)(
    ("PyCapsule_New", c.pythonapi)
)
_valid = c.PYFUNCTYPE(c.c_int, c.c_void_p, c.c_char_p)(
    ("PyCapsule_IsValid", c.pythonapi)
)
_pointer = c.PYFUNCTYPE(c.c_void_p, c.c_void_p, c.c_char_p)(
    ("PyCapsule_GetPointer", c.pythonapi)
)
_rename = c.PYFUNCTYPE(c.c_int, c.c_void_p, c.c_char_p)(
    ("PyCapsule_SetName", c.pythonapi)
)
_exports = {}


@_Deleter
def _release(address, owners=_exports):
    owners.pop(address, None)


@c.PYFUNCTYPE(None, c.c_void_p)
def _destroy(capsule, valid=_valid, pointer=_pointer, names=_NAMES, owners=_exports):
    for name in names:
        if valid(capsule, name):
            owners.pop(pointer(capsule, name), None)
            break


def export(a, *, stream, max_version, dl_device, copy):
    if stream is not None:
        raise RuntimeError("CPU tensors do not support streams")
    if dl_device not in (None, (1, 0)):
        raise BufferError("only the CPU device is supported")
    if copy is not None and type(copy) is not bool:
        raise ValueError("copy must be True, False or None")
    if copy:
        a = a.copy("K")
    new = max_version is not None and max_version >= (1, 0)
    if not new and not a.flags.writeable:
        raise BufferError("legacy DLPack cannot signal read-only memory")
    kind = a.dtype.kind
    if (
        kind not in _CODES
        or not a.dtype.isnative
        or (kind in "fc" and a.dtype.component.itemsize > 8)
    ):
        raise BufferError("expected a native-endian numeric DLPack dtype")
    if any(n > 1 and stride % a.itemsize for n, stride in zip(a.shape, a.strides)):
        raise BufferError("strides must be multiples of itemsize")
    vector = c.c_int64 * a.ndim
    dims = vector(*a.shape)
    strides = vector(*(s // a.itemsize for s in a.strides))
    kind = Type(_CODES[kind], a.itemsize * 8, 1)
    tensor = Tensor(a.ctypes.data, Device(1, 0), a.ndim, kind, dims, strides, 0)
    flags = int(not a.flags.writeable) | (2 if copy else 0)
    record = (
        Versioned(1, 0, None, _release, flags, tensor)
        if new
        else Managed(tensor, None, _release)
    )
    address = c.addressof(record)
    # Pin the backing storage separately. Mutations of the Python array
    # must never invalidate the address held by an external consumer.
    _exports[address] = (record, a, memoryview(a._storage.raw))
    try:
        return _new(address, _NAMES[new], _destroy)
    except BaseException:
        _exports.pop(address, None)
        raise


def from_dlpack(x, /, *, device=None, copy=None):
    """Import CPU data, keeping its managed tensor alive until the last view."""
    if device not in (None, "cpu"):
        raise ValueError("only CPU tensors are supported")
    if x.__dlpack_device__()[0] != 1:
        raise BufferError("a CPU tensor is required")
    try:
        capsule = x.__dlpack__(max_version=(1, 0))
    except TypeError:
        capsule = x.__dlpack__()
    versioned = bool(_valid(id(capsule), _NAMES[1]))
    if not versioned and not _valid(id(capsule), _NAMES[0]):
        raise ValueError("expected an unused DLPack capsule")
    address = _pointer(id(capsule), _NAMES[versioned])
    managed = (Versioned if versioned else Managed).from_address(address)
    if versioned and managed.major != 1:
        raise BufferError("unsupported DLPack version")
    readonly = not versioned or bool(managed.flags & 1)
    if address in _exports:
        # An array exported by this package already has an owning Python
        # buffer. Keep its identity for overlap checks and lifetime tracking.
        from ._array import ndarray

        source = _exports[address][1]
        result = ndarray._view(
            source, source.shape, source._strides, source._offset, subok=False
        )
        result._base = source
        _rename(id(capsule), _USED[versioned])
        managed.deleter(address)
        if copy:
            return result.copy("K")
        if readonly:
            result._storage = source._storage.toreadonly()
        return result
    tensor = managed.tensor
    if tensor.device.type != 1 or not 0 <= tensor.ndim <= 64 or tensor.dtype.lanes != 1:
        raise BufferError("unsupported tensor metadata")
    kind = {0: "i", 1: "u", 2: "f", 5: "c", 6: "b"}.get(tensor.dtype.code)
    if not kind or tensor.dtype.bits not in (8, 16, 32, 64, 128):
        raise BufferError("unsupported dtype")
    dt = descriptor(kind + str(tensor.dtype.bits // 8))
    if tensor.ndim and not tensor.shape:
        raise BufferError("missing tensor shape")
    shape = tuple(tensor.shape[i] for i in range(tensor.ndim))
    if any(n < 0 for n in shape):
        raise BufferError("invalid tensor shape")
    check_size(shape, dt.itemsize)
    from ._layout import c_strides

    steps = (
        tuple(tensor.strides[i] for i in range(tensor.ndim))
        if tensor.strides
        else c_strides(shape)
    )
    extents = [(n - 1) * s for n, s in zip(shape, steps)]
    low = sum(min(v, 0) for v in extents)
    span = 1 + sum(abs(v) for v in extents) if size_of(shape) else 0
    if span and tensor.data is None:
        raise BufferError("missing tensor storage")
    start = (tensor.data or 0) + tensor.byte_offset + low * dt.itemsize
    raw = (
        (c.c_ubyte * (span * dt.itemsize)).from_address(start)
        if span
        else (c.c_ubyte * 0)()
    )
    # Transfer ownership only after validating the metadata and span.
    _rename(id(capsule), _USED[versioned])
    if managed.deleter:
        weakref.finalize(raw, managed.deleter, address)
    base = frombuffer(raw, dt)
    view = base._view(shape, steps, -low if span else 0)
    if copy:
        return view.copy("K")
    if readonly:
        view._storage = base._storage.toreadonly()
    return view


class _ArrayStruct(c.Structure):
    """NumPy 2.4.4 PyArrayInterface v2 from _core/include/numpy/ndarraytypes.h."""

    _fields_ = [
        ("two", c.c_int),
        ("nd", c.c_int),
        ("typekind", c.c_char),
        ("itemsize", c.c_int),
        ("flags", c.c_int),
        ("shape", c.POINTER(c.c_ssize_t)),
        ("strides", c.POINTER(c.c_ssize_t)),
        ("data", c.c_void_p),
        ("descr", c.py_object),
    ]


_struct_owners = {}
_object_exports = weakref.WeakValueDictionary()


def object_buffer(view):
    from .ctypeslib import _buffer_address

    owner = _object_exports.get(_buffer_address(view))
    if owner is None or owner.nbytes != view.nbytes:
        raise ValueError("unowned object buffer")
    result = owner._view(owner.shape, owner._strides, owner._offset)
    if view.readonly:
        result._storage = result._storage.toreadonly()
    return result


@c.PYFUNCTYPE(None, c.c_void_p)
def _release_struct(capsule, valid=_valid, pointer=_pointer, owners=_struct_owners):
    if valid(capsule, None):
        owners.pop(pointer(capsule, None), None)


def array_struct(a):
    """Pin a byte buffer and its dimensions for the lifetime of the capsule."""
    if (
        a.dtype.hasobject and not hasattr(a._storage.raw, "pointers")
    ) or a.dtype.kind == "T":
        raise AttributeError("array has no exportable fixed-width buffer")
    vector = c.c_ssize_t * a.ndim
    flags = (
        int(a.flags.c_contiguous)
        | (int(a.flags.f_contiguous) << 1)
        | (int(a.flags.aligned) << 8)
        | (int(a.dtype.isnative) << 9)
        | (
            int(
                not a._storage.readonly
                and not a.dtype.hasobject
                and not getattr(a, "_warn_on_write", False)
            )
            << 10
        )
    )
    fields = a.dtype.descr if a.dtype.fields is not None else None
    if fields is not None:
        flags |= 0x800
    info = _ArrayStruct(
        2,
        a.ndim,
        a.dtype.kind.encode("ascii"),
        a.itemsize,
        flags,
        vector(*a.shape),
        vector(*a.strides),
        a.ctypes.data,
        fields,
    )
    address = c.addressof(info)
    from ._array import ndarray

    owner = ndarray._view(a, a.shape, a._strides, a._offset, subok=False)
    if getattr(a, "_warn_on_write", False):
        owner._storage = a._storage.toreadonly()
    backing = a._storage.raw.pointers() if a.dtype.hasobject else a._storage.raw
    _struct_owners[address] = (info, owner, memoryview(backing))
    try:
        return _new(address, None, _release_struct)
    except BaseException:
        _struct_owners.pop(address, None)
        raise


def from_array_struct(capsule):
    """Only dereference owned buffers, never arbitrary foreign addresses."""
    if not _valid(id(capsule), None):
        raise ValueError("invalid __array_struct__ capsule")
    entry = _struct_owners.get(_pointer(id(capsule), None))
    if entry is None:
        raise ValueError("unowned array interface")
    return entry[1]
