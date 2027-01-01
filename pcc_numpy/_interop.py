"""Read CPU DLPack tensor metadata. No external computational kernels."""

from ._array import ndarray
from ._dtype import dtype as descriptor
from ._io import frombuffer
from ._layout import size_of


def from_dlpack(x, /, *, device=None, copy=None):
    """Read an exported CPU DLTensor. The unconsumed capsule owns the allocation.

    The ctypes declarations describe the DLPack ABI. All arithmetic and array
    operations use the same Python storage and loops as ordinary arrays.
    """
    if device not in (None, "cpu"):
        raise ValueError("only CPU tensors are supported")
    if isinstance(x, ndarray):
        if copy:
            return x.copy()
        view = x.view()
        view._storage = x._storage.toreadonly()
        return view
    if x.__dlpack_device__()[0] != 1:
        raise BufferError("a CPU tensor is required")
    import ctypes

    class Device(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int32), ("id", ctypes.c_int32)]

    class Type(ctypes.Structure):
        _fields_ = [
            ("code", ctypes.c_uint8),
            ("bits", ctypes.c_uint8),
            ("lanes", ctypes.c_uint16),
        ]

    class Tensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", Device),
            ("ndim", ctypes.c_int32),
            ("dtype", Type),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    capsule = x.__dlpack__()
    read = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
        ("PyCapsule_GetPointer", ctypes.pythonapi)
    )
    tensor = Tensor.from_address(read(capsule, b"dltensor"))
    if tensor.device.type != 1 or not 0 <= tensor.ndim <= 64 or tensor.dtype.lanes != 1:
        raise BufferError("unsupported tensor metadata")
    kind = {0: "i", 1: "u", 2: "f", 5: "c", 6: "b"}.get(tensor.dtype.code)
    if not kind or tensor.dtype.bits not in (8, 16, 32, 64, 128):
        raise BufferError("unsupported dtype")
    dt = descriptor(kind + str(tensor.dtype.bits // 8))
    shape = tuple(tensor.shape[i] for i in range(tensor.ndim))
    if any(n < 0 for n in shape):
        raise BufferError("invalid tensor shape")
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
        (ctypes.c_ubyte * (span * dt.itemsize)).from_address(start)
        if span
        else (ctypes.c_ubyte * 0)()
    )
    raw._owner = capsule
    base = frombuffer(raw, dt)
    view = base._view(shape, steps, -low if span else 0)
    if copy:
        return view.copy("K")
    view._storage = base._storage.toreadonly()
    return view
