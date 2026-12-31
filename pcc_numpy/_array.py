"""Array ownership, basic indexing and constructors."""

from ._axes import normalize_axis_index, normalize_axis_tuple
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


class flatiter:
    """Iterate in logical C order, including views with negative strides."""

    def __init__(self, array):
        self.base = array
        self.index = 0
        self._indices = offsets(array.shape, array._strides, array._offset)

    def __iter__(self):
        return self

    def __next__(self):
        value = self.base._data[next(self._indices)]
        self.index += 1
        return value

    @property
    def coords(self):
        pos = self.index
        result = []
        for length in reversed(self.base.shape):
            pos, coord = divmod(pos, max(1, length))
            result.append(coord)
        return tuple(reversed(result))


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

    @property
    def flat(self):
        return flatiter(self)

    @property
    def real(self):
        return self

    @property
    def imag(self):
        # Both supported dtypes are real. NumPy returns read-only zeros here.
        result = ndarray(self.shape, self.dtype)
        result._data = result._data.toreadonly()
        return result

    def __iter__(self):
        if self.ndim == 0:
            raise TypeError("iteration over a 0-d array")
        return (self[i] for i in range(len(self)))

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
        if self._data.readonly:
            raise ValueError("assignment destination is read-only")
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

    def transpose(self, *axes):
        if not axes or (len(axes) == 1 and axes[0] is None):
            return self.T
        if len(axes) == 1 and isinstance(axes[0], (list, tuple, ndarray)):
            axes = tuple(axes[0])
        if len(axes) != self.ndim:
            raise ValueError("axes don't match array")
        order = normalize_axis_tuple(axes, self.ndim)
        return self._view(
            tuple(self.shape[i] for i in order),
            tuple(self._strides[i] for i in order),
            self._offset,
        )

    def swapaxes(self, axis1, axis2):
        i = normalize_axis_index(axis1, self.ndim, "axis1")
        j = normalize_axis_index(axis2, self.ndim, "axis2")
        order = list(range(self.ndim))
        order[i], order[j] = order[j], order[i]
        return self.transpose(order)

    def squeeze(self, axis=None):
        if axis is None:
            drop = [i for i, n in enumerate(self.shape) if n == 1]
        elif self.ndim == 0 and axis in (0, -1):
            return self
        else:
            drop = normalize_axis_tuple(axis, self.ndim)
            if any(self.shape[i] != 1 for i in drop):
                raise ValueError("cannot squeeze an axis with size other than one")
        if not drop:
            return self
        keep = [i for i in range(self.ndim) if i not in drop]
        return self._view(
            tuple(self.shape[i] for i in keep),
            tuple(self._strides[i] for i in keep),
            self._offset,
        )

    def reshape(self, *shape, order="C", copy=None):
        if order != "C":
            raise NotImplementedError("reshape currently supports C order")
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        target = normalize_shape(shape, self.size)
        steps = reshape_strides(self._shape, self._strides, target)
        if steps is None and copy is False:
            raise ValueError("cannot reshape without copying")
        if steps is None or copy is True:
            return self.copy().reshape(target)
        return self._view(target, steps, self._offset)

    def copy(self):
        return array(self)

    def ravel(self, order="C"):
        if order != "C":
            raise NotImplementedError("ravel currently supports C order")
        result = self.reshape(-1)
        if result.size > 1 and result._strides != (1,):
            return result.copy()
        return result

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
