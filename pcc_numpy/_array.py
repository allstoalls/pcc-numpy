"""Array ownership, basic indexing and constructors."""

from ._dtype import dtype as _dtype
from ._dtype import float64, int64
from ._layout import (
    broadcast_strides,
    c_strides,
    index_layout,
    normalize_shape,
    offsets,
    reshape_strides,
    size_of,
)


class ndarray:
    """A typed buffer with a shape, an origin and a stride per axis."""

    def __init__(self, shape, dtype=float):
        self._shape = normalize_shape(shape)
        self._dtype = _dtype(dtype)
        self._data = self._dtype.allocate(self.size)
        self._strides = c_strides(self.shape) if self.size else (0,) * self.ndim
        self._offset = 0
        self._base = None

    def _view(self, shape, strides, offset):
        view = object.__new__(ndarray)
        view._shape = shape
        view._dtype = self._dtype
        view._data = self._data
        view._strides = strides
        view._offset = offset
        view._base = self if self._base is None else self._base
        return view

    @property
    def base(self):
        return self._base

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        return size_of(self._shape)

    @property
    def itemsize(self):
        return self._dtype.itemsize

    @property
    def strides(self):
        return tuple(step * self.itemsize for step in self._strides)

    @property
    def T(self):
        return self._view(self._shape[::-1], self._strides[::-1], self._offset)

    def __len__(self):
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self._shape[0]

    def __bool__(self):
        if self.size != 1:
            raise ValueError("the truth value of this array is ambiguous")
        return bool(self._data[self._offset])

    def __getitem__(self, key):
        shape, strides, start, scalar = index_layout(
            self._shape, self._strides, self._offset, key
        )
        if scalar:
            return self._data[start]
        return self._view(shape, strides, start)

    def __setitem__(self, key, value):
        shape, strides, start, scalar = index_layout(
            self._shape, self._strides, self._offset, key
        )
        if type(value) in (int, float):
            number = self.dtype.convert(value)
            for target in offsets(shape, strides, start):
                self._data[target] = number
            return
        source = asarray(value)
        if scalar and source.ndim:
            raise ValueError("cannot assign a sequence to a scalar")
        # All views retain the owner's exact memoryview. Snapshot before writing
        # through a second view of the same allocation, e.g. a[1:] = a[:-1].
        if source._data is self._data:
            source = source.copy()
        steps = broadcast_strides(source.shape, source._strides, shape)
        reads = offsets(shape, steps, source._offset)
        for dest, src in zip(offsets(shape, strides, start), reads, strict=True):
            self._data[dest] = self.dtype.convert(source._data[src])

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        target = normalize_shape(shape, self.size)
        steps = reshape_strides(self._shape, self._strides, target)
        if steps is None:
            return self.copy().reshape(target)
        return self._view(target, steps, self._offset)

    def copy(self):
        return array(self)

    def tolist(self):
        if self.ndim == 0:
            return self._data[self._offset]
        if self.ndim == 1:
            return [
                self._data[i] for i in offsets(self.shape, self._strides, self._offset)
            ]
        return [self[i].tolist() for i in range(len(self))]

    def __repr__(self):
        return f"array({self.tolist()!r}, dtype='{self.dtype}')"

    def __add__(self, other):
        from ._ops import add

        return add(self, other)

    __radd__ = __add__

    def __mul__(self, other):
        from ._ops import multiply

        return multiply(self, other)

    __rmul__ = __mul__

    def __matmul__(self, other):
        from ._ops import matmul

        return matmul(self, other)

    def __rmatmul__(self, other):
        from ._ops import matmul

        return matmul(other, self)


def _flatten(value, flat):
    if type(value) in (int, float):
        flat.append(value)
        return ()
    if not isinstance(value, (list, tuple, range)):
        raise TypeError("expected numbers or nested sequences of numbers")
    inner = None
    for part in value:
        shape = _flatten(part, flat)
        if inner is not None and inner != shape:
            raise ValueError("ragged arrays are unsupported")
        inner = shape
    return (len(value),) + (inner or ())


def array(obj, dtype=None):
    """Create an independent C-order array."""
    if isinstance(obj, ndarray):
        result = ndarray(obj.shape, obj.dtype if dtype is None else dtype)
        result[...] = obj
        return result
    flat = []
    shape = _flatten(obj, flat)
    if dtype is None:
        dtype = float64 if not flat or any(type(x) is float for x in flat) else int64
    result = ndarray(shape, dtype)
    for index, value in enumerate(flat):
        result._data[index] = result.dtype.convert(value)
    return result


def asarray(obj, dtype=None):
    if isinstance(obj, ndarray) and (dtype is None or obj.dtype == _dtype(dtype)):
        return obj
    return array(obj, dtype)


def zeros(shape, dtype=float):
    return ndarray(shape, dtype)


def ones(shape, dtype=float):
    result = ndarray(shape, dtype)
    result[...] = 1
    return result


def arange(start, stop=None, step=1, dtype=int):
    """Create a range with integer bounds and step."""
    if stop is None:
        start, stop = 0, start
    values = range(start, stop, step)
    result = ndarray(len(values), dtype)
    for index, value in enumerate(values):
        result._data[index] = result.dtype.convert(value)
    return result
