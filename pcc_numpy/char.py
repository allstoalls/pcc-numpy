"""Legacy character-array helpers."""

from . import strings as _s
from ._array import ndarray, array as _array

for _name in _s.__all__:
    if _name != "slice":
        globals()[_name] = getattr(_s, _name)


def _split(name):
    def method(a, *args, **kw):
        return _s._string_op(
            lambda value: getattr(value, name)(*args, **kw), a, dtype=object
        )

    return method


split = _split("split")
rsplit = _split("rsplit")
splitlines = _split("splitlines")


def join(sep, seq):
    return _s._string_op(lambda s, v: s.join(v), sep, seq)


def compare_chararrays(a, b, cmp, rstrip):
    if rstrip:
        a, b = _s.rstrip(a), _s.rstrip(b)
    return {
        "==": _s.equal,
        "!=": _s.not_equal,
        "<": _s.less,
        ">": _s.greater,
        "<=": _s.less_equal,
        ">=": _s.greater_equal,
    }[cmp](a, b)


class chararray(ndarray):
    def __init__(
        self,
        shape,
        itemsize=1,
        unicode=False,
        buffer=None,
        offset=0,
        strides=None,
        order="C",
    ):
        dt = ("U" if unicode else "S") + str(itemsize)
        super().__init__(shape, dt)
        if buffer is not None:
            from ._io import frombuffer

            self.__dict__.update(
                frombuffer(buffer, dt, self.size, offset)
                .reshape(self.shape, order=order)
                .__dict__
            )

    def __getattr__(self, name):
        if name in _s.__all__:
            return lambda *args, **kw: getattr(_s, name)(self, *args, **kw)
        raise AttributeError(name)


def array(obj, itemsize=None, copy=True, unicode=None, order=None):
    a = _array(obj, copy=True if copy else None, order=order or "K")
    kind = "U" if unicode or unicode is None and a.dtype.kind == "U" else "S"
    if itemsize is not None or a.dtype.kind != kind:
        width = itemsize or max([1] + [len(str(x)) for x in a.flat])
        a = a.astype(kind + str(width))
    result = object.__new__(chararray)
    result.__dict__.update(a.__dict__)
    return result


def asarray(obj, itemsize=None, unicode=None, order=None):
    return array(obj, itemsize, False, unicode, order)


__all__ = [
    k for k in _s.__all__ if k != "slice"
] + "join split rsplit splitlines compare_chararrays chararray array asarray".split()


def _comparison(name):
    def compare(x1, x2):
        return getattr(_s, name)(_s.rstrip(x1), _s.rstrip(x2))

    return compare


for _name in "equal not_equal greater greater_equal less less_equal".split():
    globals()[_name] = _comparison(_name)
