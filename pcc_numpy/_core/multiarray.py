"""Pickle reconstruction for Python-backed scalar values."""

CLIP, WRAP, RAISE = range(3)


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
