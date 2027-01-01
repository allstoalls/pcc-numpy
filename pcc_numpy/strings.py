"""Broadcast string operations over Python str and bytes values."""

import builtins
from ._array import asarray, ndarray
from ._selection import broadcast_arrays, _values
from ._ufunc import finish


def _string_op(fn, *args, dtype=None, parts=False):
    arrays = broadcast_arrays(*args)
    arrays_shape = arrays[0].shape
    results = [fn(*row) for row in zip(*(_values(a) for a in arrays), strict=True)]
    if parts:
        return tuple(
            asarray([r[i] for r in results], dtype).reshape(arrays_shape)
            for i in range(3)
        )
    if dtype is object:
        out = ndarray(arrays_shape, object)
        for i, x in enumerate(results):
            out._data[i] = x
        return finish(out)
    if not results and dtype is None:
        dtype = arrays[0].dtype
    return finish(asarray(results, dtype).reshape(arrays_shape))


def _method(name):
    def method(a, *args, **kw):
        dt = (
            bool
            if name.startswith("is") or name in ("startswith", "endswith")
            else int
            if name in ("find", "rfind", "index", "rindex", "count")
            else None
        )
        return _string_op(
            lambda x, *rest: getattr(x, name)(*rest, **kw),
            a,
            *args,
            dtype=dt,
            parts=name in ("partition", "rpartition"),
        )

    method.__name__ = name
    return method


def _binary(fn, dt):
    return lambda a, b: _string_op(fn, a, b, dtype=dt)


equal = _binary(lambda a, b: a == b, bool)
not_equal = _binary(lambda a, b: a != b, bool)
less = _binary(lambda a, b: a < b, bool)
greater = _binary(lambda a, b: a > b, bool)
less_equal = _binary(lambda a, b: a <= b, bool)
greater_equal = _binary(lambda a, b: a >= b, bool)
multiply = _binary(lambda a, b: a * b, None)
add = _binary(lambda a, b: a + b, None)
mod = _binary(lambda a, b: a % b, None)


def str_len(a):
    return _string_op(len, a, dtype=int)


def slice(a, start, stop=Ellipsis, step=None):
    key = (
        builtins.slice(start) if stop is Ellipsis else builtins.slice(start, stop, step)
    )
    return _string_op(lambda x: x[key], a)


_methods = "isalpha isdigit isspace isalnum islower isupper istitle isdecimal isnumeric find rfind index rindex count startswith endswith lstrip rstrip strip replace expandtabs center ljust rjust zfill partition rpartition upper lower swapcase capitalize title decode encode translate".split()
for _name in _methods:
    globals()[_name] = _method(_name)
__all__ = (
    _methods
    + "equal not_equal less greater less_equal greater_equal multiply add mod str_len slice".split()
)
