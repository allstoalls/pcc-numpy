"""Universal functions and historical aliases in the core namespace."""

from .. import _ops


def find(a, sub, start=0, end=None):
    from ..strings import find

    return find(a, sub, start, end)


from .._ufunc import ufunc

for _name, _op in vars(_ops).items():
    if isinstance(_op, ufunc) and _name == _op.__name__:
        globals()[_name] = _op

BUFSIZE = _ops.BUFSIZE
true_divide = _ops.divide
conj = _ops.conjugate
mod = _ops.remainder
_ones_like = ufunc("_ones_like", 1)
del _name, _op


def _add_newdoc_ufunc(func, text):
    import warnings

    warnings.warn(
        "Adding docstrings to ufuncs is deprecated", DeprecationWarning, stacklevel=2
    )
    if not isinstance(func, ufunc) or not isinstance(text, str):
        raise TypeError("expected a ufunc and a string")
    if func.__doc__ is not None:
        raise ValueError("cannot replace an existing ufunc docstring")
    func.__doc__ = text
