"""Expose Python strided loops through NumPy's experimental call-info layout.

The capsule owns metadata only. The caller supplies valid operand pointers and
keeps them live while the loop runs, just as for the buffer protocol. Every
load, scalar operation and conversion is performed by the Python engine.
"""

import ctypes as c
import operator

from ._interop import _new, _pointer, _valid
from ._storage import _decode, _encode

_NAME = b"numpy_1.24_ufunc_call_info"
_CONTEXTS = {}
_Sizes = c.POINTER(c.c_ssize_t)
_Loop = c.PYFUNCTYPE(
    c.c_int, c.c_void_p, c.POINTER(c.c_void_p), _Sizes, _Sizes, c.c_void_p
)


class _CallInfo(c.Structure):
    _fields_ = [
        ("strided_loop", _Loop),
        ("context", c.c_void_p),
        ("auxdata", c.c_void_p),
        ("requires_pyapi", c.c_byte),
        ("no_floatingpoint_errors", c.c_byte),
    ]


@c.PYFUNCTYPE(None, c.c_void_p)
def _release(capsule, valid=_valid, pointer=_pointer, owners=_CONTEXTS, name=_NAME):
    if valid(capsule, name):
        owners.pop(pointer(capsule, name), None)


def resolve(f, dtypes, **kwargs):
    resolved = f.resolve_dtypes(dtypes, **kwargs)
    if (
        f.signature
        or f._function is not None
        or any(t.kind not in "biufc" for t in resolved)
    ):
        raise TypeError("strided exports require fixed-width numeric elementwise loops")
    info = _CallInfo()
    address = c.addressof(info)
    info.context = address
    info.requires_pyapi = 1
    _CONTEXTS[address] = (info, f, resolved)
    try:
        return resolved, _new(address, _NAME, _release)
    except BaseException:
        _CONTEXTS.pop(address, None)
        raise


@_Loop
def _strided(context, data, dimensions, strides, aux):
    from ._ufunc import _run, _store
    from ._errors import report

    if context not in _CONTEXTS or not dimensions or not data or not strides:
        return -1
    _, f, dtypes = _CONTEXTS[context]
    count = dimensions[0]
    if count < 0 or (count and any(not data[k] for k in range(f.nargs))):
        return -1
    flags = set()
    try:
        spans = [c.c_ubyte * dt.itemsize for dt in dtypes]
        for i in range(count):
            buffers = [
                memoryview(span.from_address(data[k] + strides[k] * i)).cast("B")
                for k, span in enumerate(spans)
            ]
            args = [_decode(buffers[k], 0, dtypes[k]) for k in range(f.nin)]
            value = _run(f, args, dtypes[0], flags)
            outputs = (value,) if f.nout == 1 else value
            for k, value in enumerate(outputs, f.nin):
                dt = dtypes[k]
                _encode(buffers[k], 0, dt, _store(value, dt, flags))
        report(flags, f.__name__)
    except Exception:
        return -1
    return 0


def bind(f, capsule, fixed_strides=None):
    if not _valid(id(capsule), _NAME):
        raise ValueError("expected a ufunc call-info PyCapsule")
    address = _pointer(id(capsule), _NAME)
    entry = _CONTEXTS.get(address)
    if entry is None or entry[1] is not f:
        raise TypeError("incompatible context for ufunc")
    info = entry[0]
    if info.strided_loop:
        raise TypeError("context already has a strided loop")
    if fixed_strides is not None:
        if (
            not isinstance(fixed_strides, tuple)
            or len(fixed_strides) != f.nargs
            or any(s is not None and not hasattr(s, "__index__") for s in fixed_strides)
        ):
            raise TypeError("fixed_strides must be a tuple of integer strides or None")
        # The generic loop also works for fixed strides.
        for stride in fixed_strides:
            if stride is not None:
                operator.index(stride)
    info.strided_loop = _strided
