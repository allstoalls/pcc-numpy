"""Pickle reconstruction for Python-backed scalar values."""

CLIP, WRAP, RAISE = range(3)

_flagdict = {
    "CONTIGUOUS": 1,
    "C_CONTIGUOUS": 1,
    "C": 1,
    "FORTRAN": 2,
    "F_CONTIGUOUS": 2,
    "F": 2,
    "OWNDATA": 4,
    "O": 4,
    "ALIGNED": 256,
    "A": 256,
    "WRITEABLE": 1024,
    "W": 1024,
    "WRITEBACKIFCOPY": 8192,
    "X": 8192,
}


def __getattr__(name):
    if name == "flagsobj":
        from .._construction import Flags

        return Flags
    from .. import _array

    if not name.startswith("__") and hasattr(_array, name):
        return getattr(_array, name)
    raise AttributeError(name)


def dot(a, b, out=None):
    from .._products import dot as product

    return product(a, b, out=out)


def _get_ndarray_c_version():
    """No binary ndarray ABI is exported by the Python backend."""
    return 0


def get_handler_name(a=None):
    """Only owners allocate array storage. Views reuse the parent buffer."""
    if a is not None:
        from .._array import ndarray

        if not isinstance(a, ndarray):
            raise TypeError("expected an ndarray")
        if not a.flags.owndata:
            return None
    return "default_allocator"


def get_handler_version(a=None):
    return 1 if get_handler_name(a) is not None else None


def _reconstruct(shape, dt, order, payload):
    """Restore an owned array from packed values for older pickle protocols."""
    from .._array import ndarray

    if dt.hasobject or dt.kind == "T":
        raise ValueError("a raw pickle cannot contain Python references")
    result = ndarray(shape, dt, order=order)
    if len(payload) != result.nbytes:
        raise ValueError("invalid array byte count")
    result._storage.raw[:] = payload
    if not dt.isnative:
        result = result.byteswap().view(dt.newbyteorder("="))
    elif len(payload) > 1000 and isinstance(payload, bytes):
        # Keep the immutable source alive alongside the writable copy.
        result._base = payload
    return result


def scalar(dtype, obj):
    from .._scalars import void
    from .._storage import Buffer

    if dtype.kind == "O":
        raise TypeError("object scalars cannot be reconstructed from references")
    if dtype.hasobject:
        if not isinstance(obj, tuple) or len(obj) != len(dtype.names):
            raise RuntimeError("invalid object record")
        return void(obj, dtype)
    if not isinstance(obj, bytes) or len(obj) != dtype.itemsize:
        raise ValueError("invalid scalar buffer")
    value = Buffer(dtype, 1, obj)[0]
    if dtype.kind == "V":
        return void(value, dtype)
    return dtype.scalar(value)
