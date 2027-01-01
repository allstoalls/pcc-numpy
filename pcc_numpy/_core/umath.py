"""Universal functions and historical aliases in the core namespace."""

from .. import _ops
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
