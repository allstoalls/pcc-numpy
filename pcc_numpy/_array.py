"""Array ownership, indexing and constructors."""

import sys

from ._array_methods import ArrayMethods
from ._advanced import Selection, is_advanced
from ._axes import normalize_axis_index, normalize_axis_tuple
from ._dtype import can_cast, infer_scalar, promote_types, cast_for_write
from ._errors import report
from ._dtype import dtype as _dtype
from ._layout import (
    broadcast_strides,
    c_strides,
    check_size,
    index_layout,
    normalize_shape,
    offsets,
    reshape_strides,
    size_of,
)
from ._scalars import generic, bind_array_methods
from ._time import discover_unit, as_python, rescale, cast_ticks
from .lib.mixins import NDArrayOperatorsMixin


def _cast_field_array(value, source, target, flags):
    """Align subarray dimensions on the right, truncating or zero-filling."""
    if source.subdtype and not target.subdtype:
        if target.kind == "O":
            result = ndarray(source.shape, source.base)
            for i, v in enumerate(value):
                result._storage[i] = v
            return result
        return _cast_element(value[0], source.base, target, flags)
    if not source.subdtype:
        return tuple(
            _cast_element(value, source, target.base, flags)
            for _ in range(size_of(target.shape))
        )
    if source.shape == target.shape:
        return tuple(_cast_element(x, source.base, target.base, flags) for x in value)
    src = ((1,) * len(target.shape) + source.shape)[-len(target.shape) :]
    steps = c_strides(src)
    values = []
    for i in range(size_of(target.shape)):
        offset = 0
        for n, limit, step in zip(
            reversed(target.shape), reversed(src), reversed(steps)
        ):
            i, k = divmod(i, n)
            if limit == 1:
                continue
            if k >= limit:
                values.append(
                    None if target.base.kind == "O" else target.base.convert(0, True)
                )
                break
            offset += k * step
        else:
            values.append(_cast_element(value[offset], source.base, target.base, flags))
    return tuple(values)


def _cast_element(value, source, target, flags):
    """Convert a stored element for assignment or masked copy."""
    if source.subdtype or target.subdtype:
        return _cast_field_array(value, source, target, flags)
    if source.fields is not None and target.fields is not None:
        if source == target:
            return value
        if len(source.names) != len(target.names):
            raise TypeError(
                "Cannot cast array data between records with different numbers of fields"
            )
        return tuple(
            _cast_element(x, src, dst, flags)
            for x, (src, _), (dst, _) in zip(
                value, source._field_layout(), target._field_layout(), strict=True
            )
        )
    if source.fields is not None and target.kind == "O" and target.fields is None:
        # A cast to object owns copies of subarrays. Scalar item() instead
        # exposes live field views for as long as the parent array exists.
        return tuple(
            array(x, dtype=field.base).reshape(field.shape).copy()
            if field.subdtype
            else x
            for (field, _), x in zip(source._field_layout(), value, strict=True)
        )
    if source.fields is not None and target.kind != "V":
        if len(source.names) != 1:
            raise TypeError("cannot convert a multi-field record to a scalar")
        return _cast_element(value[0], source[0], target, flags)
    if source.kind == "V" and target.kind == "b":
        return any(value)
    if source.kind == "V" and target.kind in "mM":
        raise ValueError("cannot convert void to a date or time")
    if target.kind == "V" and target.fields is None and source.kind in "biufcmM":
        from ._storage import _encode

        raw = bytearray(source.itemsize)
        _encode(raw, 0, source, value)
        return bytes(raw[: target.itemsize]).ljust(target.itemsize, b"\0")
    if getattr(source.type, "_object_scalar", False) and target.kind in "iu":
        return target.convert(int(value))
    if source.kind == "T":
        missing = source.matches_na(value)
        if target.kind in "mM" and (
            missing or isinstance(value, str) and value.lower() in ("nat", "")
        ):
            from ._time import NAT

            value = NAT
        elif target.kind == "T" and missing:
            value = getattr(target, "na_object", str(value))
        elif target.kind == "b" and missing:
            value = source.nan_like()
        elif target.kind == "V" and target.fields is None:
            value = str(value).encode("utf-8")
        elif target.kind in "iu":
            value = target.convert(value)
    elif target.kind == "T" and source.kind not in "OU":
        if source.kind in "SV":
            value = bytes(value).rstrip(b"\0").decode("utf8")
        elif source.kind in "mM":
            from ._time import NAT

            if value == NAT:
                value = getattr(target, "na_object", "NaT")
            elif source.kind == "M":
                value = str(source.scalar(value))
            else:
                value = str(value)
        elif source.kind in "fc":
            from ._printing import scalar_string

            if value != value and target.nan_like():
                value = target.na_object
            else:
                value = scalar_string(value, source)
        else:
            value = str(value)
    elif source.kind in "mM" and target.kind == "O":
        value = as_python(value, source.unit, source.kind == "M")
    elif source.kind == "M" and target.kind in "SU":
        value = str(source.scalar(value))
    elif source.kind in "fc" and target.kind in "SU":
        from ._printing import scalar_string

        value = scalar_string(value, source)
    if source.kind in "mM" and target.kind in "mM":
        value = cast_ticks(value, source.unit, target.unit, source.kind == "M")
    return cast_for_write(target, value, flags, casting=True)


class flatiter:
    """Iterate in logical C order, including views with negative strides."""

    __slots__ = ("base", "_view", "_index", "_indices")

    @property
    def index(self):
        """Current flat index into the array."""
        return self._index

    def copy(self, /):
        return self._view.flatten()

    def __array__(self, /, dtype=None, copy=None):
        if copy is False and not self._view.flags.c_contiguous:
            raise ValueError(
                "unable to expose a non-contiguous flat iterator without a copy"
            )
        result = asarray(self._view.ravel(), dtype=dtype, copy=copy)
        if not self._view.flags.c_contiguous and copy is not True:
            result.flags.writeable = False
        return result

    def __init__(self, array):
        self.base = array
        self._view = array
        self._reset()

    def __delitem__(self, key):
        raise TypeError("cannot delete elements from a flat iterator")

    def _reset(self):
        self._index = 0
        a = self._view
        self._indices = offsets(a.shape, a._strides, a._offset)

    def __iter__(self):
        return self

    def __next__(self):
        value = self._view._scalar(next(self._indices))
        self._index += 1
        return value

    def __len__(self):
        return self._view.size

    def _normalize(self, key, assign):
        from ._scalars import bool_
        import warnings

        invalid = "only integers, slices (`:`), ellipsis (`...`) and integer or boolean arrays are valid indices"
        if isinstance(key, tuple):
            if not key:
                if assign:
                    raise IndexError(
                        "Assigning to a flat iterator with a 0-D index is not supported"
                    )
                return slice(None)
            if len(key) > 1:
                raise IndexError(
                    f"too many indices for flat iterator: flat iterator is 1-dimensional, but {len(key)} were indexed"
                )
            key = key[0]
        if key is Ellipsis:
            return slice(None)
        if isinstance(key, slice):
            return key
        if (
            isinstance(key, (bool, bool_))
            or isinstance(key, ndarray)
            and not key.ndim
            and key.dtype.kind == "b"
        ):
            warnings.warn(
                "Indexing flat iterators with a 0-dimensional boolean index is deprecated",
                DeprecationWarning,
                stacklevel=3,
            )
            return 0 if key else slice(0)
        if not isinstance(key, ndarray) and hasattr(key, "__index__"):
            return key.__index__()
        if key is None:
            raise IndexError(invalid)
        if isinstance(key, flatiter):
            key = key.copy() if len(key) else []
        indices = asarray(key)
        if not isinstance(key, ndarray):
            if not indices.size:
                return indices.astype(int)
            if indices.dtype.kind == "b":
                raise IndexError("boolean indices for iterators are not supported")
            if indices.dtype.kind == "f":
                warnings.warn(
                    "Invalid non-array indices for iterator objects are deprecated",
                    DeprecationWarning,
                    stacklevel=3,
                )
                return indices.astype(int)
        if indices.dtype.kind == "b":
            if indices.shape != (len(self),):
                raise IndexError("boolean index did not match indexed flat iterator")
        elif indices.dtype.kind not in "iu":
            raise IndexError(invalid)
        return indices

    def __getitem__(self, key):
        key = self._normalize(key, False)
        value = asarray(self._view).reshape(-1)[key]
        if type(self.base) is not ndarray and isinstance(value, ndarray):
            from ._classes import matrix

            if isinstance(self.base, matrix):
                value = value.view(type(self.base))
        return (
            value.copy()
            if isinstance(value, ndarray) and isinstance(key, slice)
            else value
        )

    def __setitem__(self, key, value):
        from ._selection import put

        key = self._normalize(key, True)
        if self._view.dtype.kind == "O" and isinstance(key, int):
            import operator

            k = operator.index(key)
            if not -self._view.size <= k < self._view.size:
                raise IndexError("flat index out of bounds")
            k %= self._view.size
            pos = self._view._offset
            for length, step in zip(
                reversed(self._view.shape), reversed(self._view._strides)
            ):
                k, r = divmod(k, length)
                pos += r * step
            self._view._storage[pos] = value
            return
        if isinstance(key, slice):
            key = range(self._view.size)[key]
        elif isinstance(key, ndarray) and key.dtype.kind == "b":
            from ._advanced import coordinates

            key = coordinates(key)[0]
        put(self._view, key, value)

    @property
    def coords(self):
        pos = self.index
        result = []
        for length in reversed(self._view.shape):
            pos, coord = divmod(pos, max(1, length))
            result.append(coord)
        if result and pos:
            result[-1] += pos * self._view.shape[0]
        return tuple(reversed(result))[: self.base.ndim]


def _initial_object_value(dt):
    if dt.fields is not None:
        return tuple(_initial_object_value(field) for field, _ in dt._field_layout())
    if dt.subdtype:
        return (_initial_object_value(dt.base),) * size_of(dt.shape)
    if dt.kind == "O" and not getattr(dt.type, "_object_scalar", False):
        return None
    return dt.convert(0)


def _discover_void(values):
    """Infer unsized void from buffers or structured scalars without padding."""
    result = None
    for value in values:
        dt = getattr(value, "dtype", None)
        if dt is None or dt.kind != "V":
            dt = _dtype(f"V{memoryview(value).nbytes}")
        if result is None:
            result = dt
        elif dt != result:
            result = promote_types(result, dt)
    return _dtype("V8") if result is None else result


def _priority_binary(method):
    def binary(self, other):
        if self._defer_compare(other):
            return NotImplemented
        return method(self, other)

    binary.__name__ = method.__name__
    return binary


class ndarray(ArrayMethods, NDArrayOperatorsMixin):
    """A typed buffer with a shape, an origin and a stride per axis."""

    __array_priority__ = 0.0
    __add__ = _priority_binary(NDArrayOperatorsMixin.__add__)
    __sub__ = _priority_binary(NDArrayOperatorsMixin.__sub__)
    __mul__ = _priority_binary(NDArrayOperatorsMixin.__mul__)
    __truediv__ = _priority_binary(NDArrayOperatorsMixin.__truediv__)
    __floordiv__ = _priority_binary(NDArrayOperatorsMixin.__floordiv__)

    def __pow__(self, other, modulo=None):
        if self._defer_compare(other) or modulo is not None:
            return NotImplemented
        if type(other) is int and other == 2 and self.dtype.fields is not None:
            from ._ops import square

            return square(self)
        return super().__pow__(other)

    def __imatmul__(self, other):
        from ._ops import matmul

        if self.ndim < 1 or getattr(other, "ndim", 2) < 2:
            raise ValueError(
                "in-place matrix multiplication requires a matrix on the right"
            )
        return matmul(self, other, out=self)

    __divmod__ = _priority_binary(NDArrayOperatorsMixin.__divmod__)
    __mod__ = _priority_binary(NDArrayOperatorsMixin.__mod__)
    __and__ = _priority_binary(NDArrayOperatorsMixin.__and__)
    __or__ = _priority_binary(NDArrayOperatorsMixin.__or__)
    __xor__ = _priority_binary(NDArrayOperatorsMixin.__xor__)
    __lshift__ = _priority_binary(NDArrayOperatorsMixin.__lshift__)
    __rshift__ = _priority_binary(NDArrayOperatorsMixin.__rshift__)
    __matmul__ = _priority_binary(NDArrayOperatorsMixin.__matmul__)

    def __class_getitem__(cls, key):
        from types import GenericAlias

        if isinstance(key, tuple) and not 1 <= len(key) <= 2:
            msg = "few" if not key else "many"
            raise TypeError(f"Too {msg} arguments for {cls.__name__}")
        return GenericAlias(cls, key)

    def __new__(cls, *args, **kwargs):
        result = object.__new__(cls)
        if (
            cls is not ndarray
            and cls.__new__ is not ndarray.__new__
            and (args or "shape" in kwargs)
        ):
            # A subclass may explicitly allocate via ndarray.__new__ and
            # work with the storage before its own constructor returns.
            ndarray.__init__(result, *args, **kwargs)
        return result

    def __init__(
        self,
        shape=None,
        dtype=float,
        buffer=None,
        offset=0,
        strides=None,
        order="C",
        **kwargs,
    ):
        if type(self) is not ndarray and "_storage" in self.__dict__:
            return
        if shape is None:
            raise TypeError("ndarray requires a shape")
        if kwargs:
            raise TypeError("unsupported ndarray constructor arguments")
        if order not in ("C", "F", None):
            raise ValueError("order must be C or F")
        self._shape = normalize_shape(shape)
        self._dtype = dtype if isinstance(dtype, _dtype) else _dtype(dtype)
        if self._dtype.subdtype:
            self._shape += self._dtype.shape
            self._dtype = self._dtype.base
        check_size(self.shape, self.itemsize)
        self._strides = c_strides(self.shape) if self.size else (0,) * self.ndim
        if order == "F" and self.size:
            self._strides = c_strides(self.shape[::-1])[::-1]
        if strides is not None:
            if hasattr(strides, "__index__") and not getattr(strides, "ndim", 0):
                strides = (strides,)
            strides = tuple(s.__index__() for s in strides)
            if len(strides) != self.ndim or any(
                n != 1 and s % self.itemsize for n, s in zip(self.shape, strides)
            ):
                raise ValueError(
                    "strides must be integral element offsets matching ndim"
                )
            self._strides = tuple(s // self.itemsize for s in strides)
        self._base = buffer
        self._offset = 0
        if buffer is None:
            try:
                self._storage = self._dtype.allocate(self.size)
                if self.dtype.hasobject and self.dtype.kind != "T":
                    self._storage.raw[:] = [
                        _initial_object_value(self.dtype)
                    ] * self.size
            except (MemoryError, OverflowError):
                from ._core._exceptions import _ArrayMemoryError

                raise _ArrayMemoryError(self.shape, self.dtype) from None
            length = self.nbytes
        else:
            from ._storage import Buffer

            raw = memoryview(
                buffer.data if isinstance(buffer, ndarray) else buffer
            ).cast("B")
            length = len(raw)
            if offset < 0 or offset > length:
                raise ValueError("invalid buffer offset")
            if self.dtype.hasobject:
                # An immutable, all-zero pointer table contains only NULL
                # slots. Never dereference bytes supplied by a caller.
                if (
                    self.dtype.kind != "O"
                    or not raw.readonly
                    or strides is not None
                    or any(raw[offset : offset + self.nbytes])
                ):
                    raise TypeError("cannot interpret raw memory as Python objects")
                if self.nbytes > length - offset:
                    raise ValueError("object array exceeds the supplied buffer")
                self._storage = Buffer(self.dtype, 0, [None] * self.size, readonly=True)
            else:
                self._storage = Buffer(
                    self.dtype, 0, raw, offset, readonly=raw.readonly
                )
        if (strides is not None or buffer is not None) and self.size:
            spans = [
                (d - 1) * s * self.itemsize for d, s in zip(self.shape, self._strides)
            ]
            if (
                offset + sum(min(0, s) for s in spans) < 0
                or offset + self.itemsize + sum(max(0, s) for s in spans) > length
            ):
                raise ValueError("strides are incompatible with shape and buffer")

    def __array_finalize__(self, obj, /):
        """Subclasses can copy metadata from the source of a new view."""

    def __array__(self, /, dtype=None, copy=None):
        return asarray(self, dtype, copy=copy)

    def _equality_fallback(self, other, value):
        if isinstance(other, (ndarray, generic, str, bytes, int, float, complex)):
            from ._loops import comparable

            other_dt = (
                other.dtype
                if isinstance(other, (ndarray, generic))
                else _dtype(type(other))
            )
            if self.dtype.kind == other_dt.kind == "V":
                promote_types(self.dtype, other_dt)
            if not comparable(self.dtype, other_dt):
                b = asarray(other)
                from ._layout import broadcast_shape
                from ._ufunc import finish

                result = full(broadcast_shape(self.shape, b.shape), value, dtype=bool)
                owner = self if type(self) is not ndarray else other
                if isinstance(owner, ndarray) and type(owner) is not ndarray:
                    return owner.__array_wrap__(result, None, not result.ndim)
                return finish(result)
        return NotImplemented

    def _defer_compare(self, other):
        if isinstance(other, (ndarray, generic)) or hasattr(other, "__array_ufunc__"):
            return False
        try:
            priority = float(getattr(other, "__array_priority__", -1e6))
        except Exception:
            priority = -1e6
        return priority > self.__array_priority__

    def __lt__(self, other):
        return NotImplemented if self._defer_compare(other) else super().__lt__(other)

    def __le__(self, other):
        return NotImplemented if self._defer_compare(other) else super().__le__(other)

    def __gt__(self, other):
        return NotImplemented if self._defer_compare(other) else super().__gt__(other)

    def __ge__(self, other):
        return NotImplemented if self._defer_compare(other) else super().__ge__(other)

    def __eq__(self, other):
        if self._defer_compare(other):
            return NotImplemented
        answer = self._equality_fallback(other, False)
        return super().__eq__(other) if answer is NotImplemented else answer

    def __ne__(self, other):
        if self._defer_compare(other):
            return NotImplemented
        answer = self._equality_fallback(other, True)
        return super().__ne__(other) if answer is NotImplemented else answer

    def __array_function__(self, /, func, types, args, kwargs):
        from ._dispatch import ARRAY_FUNCTIONS

        if not isinstance(args, tuple):
            raise TypeError("args must be a tuple")
        if not isinstance(kwargs, dict):
            raise TypeError("kwargs must be a dict")
        if not all(issubclass(t, ndarray) for t in types):
            return NotImplemented
        if func not in ARRAY_FUNCTIONS:
            return func(*args, **kwargs)
        if (
            func.__name__ in ("trace", "all", "any", "argsort")
            and args
            and args[0] is self
        ):
            name = func.__name__
            if getattr(type(self), name) is not getattr(ndarray, name):
                return getattr(self, name)(*args[1:], **kwargs)
        if (
            func.__name__ == "sum"
            and args
            and args[0] is self
            and type(self).sum is not ndarray.sum
        ):
            options = dict(kwargs)
            if len(args) < 2:
                options.setdefault("axis", None)
            if len(args) < 4:
                options.setdefault("out", None)
            return self.sum(*args[1:], **options)
        return func.__wrapped__(*args, **kwargs)

    def __bytes__(self):
        return self.tobytes()

    def __array_ufunc__(self, ufunc, method, /, *inputs, **kwargs):
        from ._ufunc import ufunc as ufunc_type, _override_candidates

        if not isinstance(ufunc, ufunc_type) or method not in (
            "__call__",
            "reduce",
            "accumulate",
            "reduceat",
            "outer",
            "at",
        ):
            raise TypeError("expected a ufunc and a valid ufunc method")
        if _override_candidates(inputs, kwargs):
            return NotImplemented
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __array_wrap__(self, obj, context=None, return_scalar=False, /):
        if type(self) is ndarray and return_scalar and not obj.ndim:
            return obj[()]
        if type(obj) is type(self):
            return obj
        result = obj.view(type(self))
        if hasattr(result, "__array_finalize__"):
            result.__array_finalize__(self)
        return result

    def _view(self, shape, strides, offset, *, subok=True):
        # Specializations wrapping a base slice opt out of implicit views.
        cls = (
            type(self)
            if subok and not getattr(type(self), "_wraps_slices", False)
            else ndarray
        )
        view = object.__new__(cls)
        view._shape = shape
        view._dtype = self._dtype
        view._storage = self._storage
        view._strides = strides
        view._offset = offset
        view._base = (
            self if self._base is None or type(self) is not ndarray else self._base
        )
        if hasattr(view, "__array_finalize__"):
            view.__array_finalize__(self)
        return view

    @property
    def base(self):
        return self._base

    @property
    def flags(self):
        from ._construction import Flags

        return Flags(self)

    @property
    def dtype(self):
        return self._dtype

    @dtype.setter
    def dtype(self, value):
        if self.dtype == value:
            return
        plain = self._view(self.shape, self._strides, self._offset, subok=False)
        view = plain.view(value)
        self._dtype = view.dtype
        self._shape = view.shape
        self._strides = view._strides
        self._offset = view._offset
        self._storage = view._storage

    @property
    def shape(self):
        return self._shape

    @shape.setter
    def shape(self, shape):
        try:
            view = self.reshape(shape, copy=False)
        except ValueError as exc:
            if "avoid creating a copy" in str(exc):
                raise AttributeError(
                    "Incompatible shape for in-place modification. Use reshape() to make a copy."
                ) from exc
            raise
        self._shape, self._strides = view.shape, view._strides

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
        return tuple(step * self._storage.pitch for step in self._strides)

    @strides.setter
    def strides(self, steps):
        import warnings
        from .lib.stride_tricks import as_strided

        warnings.warn(
            "Setting the strides on a NumPy array has been deprecated. Create a view with the required strides instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if steps is None:
            raise TypeError("strides must be a tuple of integers")
        if hasattr(steps, "__index__") and not getattr(steps, "ndim", 0):
            steps = (steps,)
        view = as_strided(self, strides=steps)
        if getattr(view._storage, "unbacked", False):
            from ._overlap import _bounds

            # Metadata-only views can be rearranged inside their existing span.
            lower, upper = _bounds(self)
            lo, hi = _bounds(view)
            if (
                not getattr(self._storage, "unbacked", False)
                or lo < lower
                or hi > upper
            ):
                raise ValueError("strides would exceed the array buffer")
        self._strides = view._strides
        self._storage = view._storage
        self._offset = view._offset

    @property
    def nbytes(self):
        return self.itemsize * self.size

    def _scalar(self, i):
        if self.dtype.kind == "O" and self.dtype.fields is not None:
            return self._storage[i][0]
        if self.dtype.fields is not None:
            from ._scalars import void
            from ._classes import record

            if self.dtype.type is record:
                return record(self, i)
            return void._from_view(self._view((), (), i, subok=False))
        if self.dtype.kind in "mM":
            return self.dtype.type._from_ticks(self._storage[i], self.dtype.unit)
        return self.dtype.scalar(self._storage[i])

    def view(self, /, dtype=None, type=None):
        import builtins

        if isinstance(dtype, builtins.type) and issubclass(dtype, ndarray):
            type, dtype = dtype, None
        if type is not None:
            if not issubclass(type, ndarray):
                raise TypeError("expected ndarray subclass")
            base = self._view(self.shape, self._strides, self._offset, subok=False)
            if dtype is not None:
                base = ndarray.view(base, dtype)
            result = object.__new__(type)
            result.__dict__.update(base.__dict__)
            finalize = getattr(type, "__array_finalize__", None)
            if finalize is not None:
                finalize(result, self)
            return result
        if dtype is None:
            return self._view(self.shape, self._strides, self._offset)
        dt = _dtype(dtype)
        if self.dtype.hasobject or dt.hasobject:
            raise TypeError("cannot reinterpret object references")
        if dt.itemsize == self.itemsize:
            return self._field(dt, 0)
        if (
            not self.ndim
            or (self.size and self.shape[-1] > 1 and self.strides[-1] != self.itemsize)
            or self._storage.pitch != self.itemsize
        ):
            raise ValueError(
                "When changing to a different dtype, the last axis must be contiguous"
            )
        if dt.itemsize < self.itemsize and (
            not dt.itemsize or self.itemsize % dt.itemsize
        ):
            raise ValueError(
                "When changing to a smaller dtype, its size must be a divisor of the original dtype"
            )
        if not dt.itemsize or self.shape[-1] * self.itemsize % dt.itemsize:
            raise ValueError(
                "When changing to a larger dtype, its size must divide the last axis in bytes"
            )
        from ._storage import Buffer

        start = self._offset * self.itemsize + self._storage.offset
        if start % dt.itemsize or any(x % dt.itemsize for x in self.strides[:-1]):
            return self._byte_view(
                dt,
                self.shape[:-1] + (self.shape[-1] * self.itemsize // dt.itemsize,),
                self.strides[:-1] + (dt.itemsize,),
            )
        shape = self.shape[:-1] + (self.shape[-1] * self.itemsize // dt.itemsize,)
        steps = tuple(x // dt.itemsize for x in self.strides[:-1]) + (1,)
        result = self._view(shape, steps, start // dt.itemsize)
        result._dtype = dt
        result._storage = Buffer(
            dt, 0, self._storage.raw, readonly=self._storage.readonly
        )
        return result

    def _byte_view(self, dt, shape, strides, offset=0):
        """Represent byte strides exactly, even for unaligned records."""
        from math import gcd
        from ._storage import Buffer

        start = self._storage.offset + self._offset * self._storage.pitch + offset
        pitch = gcd(dt.itemsize, *strides) or 1
        view = self._view(
            shape, tuple(step // pitch for step in strides), 0, subok=False
        )
        view._dtype = dt
        view._storage = Buffer(
            dt, 0, self._storage.raw, start, pitch, self._storage.readonly
        )
        return view

    def _field(self, dt, offset):
        if dt.subdtype:
            if isinstance(self._storage.raw, list):
                from ._storage import Buffer

                n = size_of(dt.shape)
                shape = self.shape + dt.shape
                strides = tuple(n * s for s in self._strides) + c_strides(dt.shape)
                view = self._view(shape, strides, n * self._offset, subok=False)
                field = self._storage.field(dt, offset)
                view._storage = Buffer(dt.base, 0, field.raw, readonly=field.readonly)
                view._storage.path = field.path + (slice(n),)
                view._dtype = dt.base
                return view
            shape, strides = self.shape, self.strides
            while dt.subdtype:
                shape += dt.shape
                strides += tuple(i * dt.base.itemsize for i in c_strides(dt.shape))
                dt = dt.base
            return self._byte_view(dt, shape, strides, offset)
        result = self._view(self.shape, self._strides, self._offset)
        result._dtype = dt
        result._storage = self._storage.field(dt, offset)
        return result

    def item(self, /, *args):
        if not args:
            if self.size != 1:
                raise ValueError(
                    "can only convert an array of size 1 to a Python scalar"
                )
            return self._item_value(self._offset)
        if len(args) == 1 and isinstance(args[0], int):
            return self.reshape(-1)._data_item(args[0])
        return self._data_item(args[0] if len(args) == 1 else args)

    def _data_item(self, key):
        _, _, start, scalar = index_layout(self.shape, self._strides, self._offset, key)
        if not scalar:
            raise ValueError("incorrect number of indices")
        return self._item_value(start)

    def _item_value(self, offset):
        value = self._storage[offset]
        if self.dtype.kind == "O" and self.dtype.fields:
            return value[0]
        if self.dtype.fields and any(
            self.dtype[name].subdtype for name in self.dtype.names
        ):
            view = self._view((), (), offset, subok=False)
            return tuple(
                view[key] if self.dtype[key].subdtype else part
                for key, part in zip(self.dtype.names, value, strict=True)
            )
        if self.dtype.kind in "mM":
            return as_python(value, self.dtype.unit, self.dtype.kind == "M")
        return value

    def astype(self, /, dtype, order="K", casting="unsafe", subok=True, copy=True):
        from ._globals import _CopyMode

        if isinstance(copy, _CopyMode):
            raise ValueError("copy must be a boolean")
        if isinstance(dtype, type) and issubclass(dtype, _dtype):
            if dtype is _dtype:
                raise TypeError("Cannot convert np.dtype into a dtype")
            dtype = (
                _dtype(dtype.type) if dtype._parametric and dtype._legacy else dtype()
            )
        target = dtype if isinstance(dtype, _dtype) else _dtype(dtype)
        if target.subdtype:
            return _expand_subarray(self, target, order)
        if (
            target.kind == "V"
            and target.fields is None
            and self.dtype.fields
            and len(self.dtype.names) > 1
        ):
            raise TypeError("cannot cast a multi-field record to a scalar void")
        if target.kind == "V" and not target.itemsize and target.fields is None:
            target = (
                _discover_void(self.flat)
                if self.dtype.kind == "O"
                else _dtype(f"V{self.itemsize}")
            )
        if target.kind in "mM" and target.unit == "generic":
            if self.dtype.kind in "mM":
                unit = self.dtype.unit
            elif self.dtype.kind in "OSUT":
                unit = discover_unit(self.flat, target.kind == "M")
            else:
                unit = "generic"
            target = _dtype(f"{target.kind}8[{unit}]")
        if target.kind in "mM" and self.dtype.kind in "mM":
            from ._time import unpack, _FACTORS

            src, dst = unpack(self.dtype.unit)[0], unpack(target.unit)[0]
            if "generic" not in (src, dst):
                factors = {
                    **_FACTORS,
                    "Y": _FACTORS["D"] * 365,
                    "M": _FACTORS["D"] * 30,
                }
                x, y = sorted((factors[src], factors[dst]))
                if y // x >= (1 << 56):
                    raise OverflowError("datetime conversion factor overflow")
        if target.kind in "SU" and not target.itemsize:
            from ._dtype import _chars

            target = _dtype(
                target.byteorder
                + target.kind
                + str(
                    _chars(self.dtype)
                    or max(
                        1,
                        max(
                            (
                                len(x) if isinstance(x, bytes) else len(str(x))
                                for x in self.flat
                            ),
                            default=1,
                        ),
                    )
                )
            )
        if self.dtype.kind == "M" and target.kind in "SU":
            limit = target.itemsize // (4 if target.kind == "U" else 1)
            if any(len(str(x)) > limit for x in self.flat):
                raise RuntimeError(
                    "datetime string is too long for the requested dtype"
                )
        if casting == "same_value":
            if self.dtype.kind not in "biufc" or target.kind not in "biufc":
                raise TypeError("same_value casting requires numeric dtypes")
            from ._dtype import check_same_value

            for pos in offsets(self.shape, self._strides, self._offset):
                check_same_value(self._storage[pos], target)
        elif not can_cast(self.dtype, target, casting):
            raise TypeError("cannot cast according to the requested rule")
        from ._construction import arranged

        if (
            not copy
            and target == self.dtype
            and (target.kind != "T" or target is self.dtype)
            and (order in ("A", "K") or order in ("C", "F") and self.flags[order])
        ):
            return self if subok else asarray(self)
        result = arranged(self, order, target)
        if subok and type(self) is not ndarray:
            result = result._finalize_as(self)
        return result

    def _finalize_as(self, source):
        """Finalize newly allocated array storage against its original owner."""
        result = object.__new__(type(source))
        result.__dict__.update(self.__dict__)
        if hasattr(result, "__array_finalize__"):
            result.__array_finalize__(source)
        return result

    def tobytes(self, /, order="C"):
        if order == "F" or (order == "A" and self.flags.f_contiguous):
            return self.T.tobytes("C")
        if order == "A":
            order = "C"
        if (
            order == "C"
            and self.dtype.kind == "O"
            and hasattr(self._storage.raw, "pointers")
        ):
            buf = self._storage.raw.pointers()
            width = self.itemsize
            return b"".join(
                buf[i * width : (i + 1) * width]
                for i in offsets(self.shape, self._strides, self._offset)
            )
        if (
            order == "C"
            and self.dtype.hasobject
            and (self.dtype.fields is not None or self.dtype.kind == "O")
        ):
            from ._storage import _encode

            raw = bytearray(self.nbytes)
            for i, source in enumerate(
                offsets(self.shape, self._strides, self._offset)
            ):
                _encode(raw, i * self.itemsize, self.dtype, self._storage[source])
            return bytes(raw)
        if order != "C" or self.dtype.hasobject:
            raise NotImplementedError(
                "tobytes requires a C-order traversal of non-object values"
            )
        data = self._storage
        if (
            not isinstance(data.raw, list)
            and data.pitch == self.itemsize
            and self._strides == c_strides(self.shape)
        ):
            start = self._offset * self.itemsize + data.offset
            return bytes(data.raw[start : start + self.nbytes])
        return bytes(self.copy()._storage.raw)

    def fill(self, /, value):
        if self.dtype.kind == "O" and self.dtype.type is _dtype(object).type:
            if self._storage.readonly:
                raise ValueError("assignment destination is read-only")
            for pos in offsets(self.shape, self._strides, self._offset):
                self._storage[pos] = value
        else:
            self[...] = value

    @property
    def T(self):
        return self._view(self._shape[::-1], self._strides[::-1], self._offset)

    @property
    def flat(self):
        """Return a one-dimensional iterator over the elements in C order."""
        if self.ndim > 32:
            raise RuntimeError(
                f"flat iterator supports at most 32 dimensions but the array has {self.ndim}"
            )
        return flatiter(self)

    @flat.setter
    def flat(self, values):
        flatiter(self)[:] = values

    @property
    def real(self):
        if self.dtype.kind == "c":
            return self._field(self.dtype.component, 0)
        return self

    @real.setter
    def real(self, values):
        self.real[...] = values

    def _wrap_method_result(self, value, out=None):
        if (
            out is None
            and type(self) is not ndarray
            and type(value) is ndarray
            and type(self).__getitem__ is ndarray.__getitem__
        ):
            return self.__array_wrap__(value)
        return value

    @property
    def imag(self):
        if self.dtype.kind == "c":
            return self._field(self.dtype.component, self.itemsize // 2)
        # Real inputs have a read-only imaginary part.
        result = ndarray(self.shape, self.dtype)
        result._storage = result._storage.toreadonly()
        return self._wrap_method_result(result)

    @imag.setter
    def imag(self, values):
        if self.dtype.kind != "c":
            raise TypeError("array does not have imaginary part to set")
        self.imag[...] = values

    def __iter__(self):
        if self.ndim == 0:
            raise TypeError("iteration over a 0-d array")
        return (self[i] for i in range(len(self)))

    def __len__(self):
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self._shape[0]

    def __index__(self):
        if self.ndim or self.dtype.kind not in "iu":
            raise TypeError("only integer scalar arrays can be used as indices")
        return self._storage[self._offset]

    def _number(self, cast):
        if self.ndim:
            raise TypeError(
                "only 0-dimensional arrays can be converted to Python scalars"
            )
        return cast(self.item())

    def __int__(self):
        return self._number(int)

    def __float__(self):
        return self._number(float)

    def __complex__(self, /):
        if self.dtype.kind in "mMSUTV":
            raise TypeError(f"Unable to convert dtype {self.dtype} to complex")
        return self._number(complex)

    def __contains__(self, value):
        return bool(asarray(self == value).any())

    def __bool__(self):
        if self.size != 1:
            if not self.size:
                raise ValueError("The truth value of an empty array is ambiguous.")
            raise ValueError(
                "The truth value of an array with more than one element is ambiguous."
            )
        if self.dtype.kind == "V" and self.dtype.fields is None:
            return any(self._storage[self._offset])
        return bool(self._storage[self._offset])

    def _fields_view(self, keys):
        for key in keys:
            if key not in self.dtype.names:
                raise KeyError(key)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate field")
        view = self._view(self.shape, self._strides, self._offset)
        view._dtype = self.dtype[keys]
        view._storage = self._storage.field(view.dtype, 0)
        return view

    def __getitem__(self, key):
        if (
            self.dtype.fields is not None
            and isinstance(key, list)
            and key
            and all(isinstance(k, str) for k in key)
        ):
            return self._fields_view(key)
        if isinstance(key, str) and self.dtype.fields is not None:
            if key not in self.dtype.fields:
                raise ValueError(f"no field of name {key}")
            dt, offset = self.dtype.fields[key][:2]
            return self._field(dt, offset)
        if is_advanced(key):
            result = Selection(self, key).gather(self)
            if (
                isinstance(result, ndarray)
                and type(self) is not ndarray
                and type(self).__getitem__ is ndarray.__getitem__
            ):
                from ._ufunc import _wrap_output

                return _wrap_output(self, result, None, False)
            return result
        shape, strides, start, scalar = index_layout(
            self._shape, self._strides, self._offset, key
        )
        if scalar:
            return self._scalar(start)
        return self._view(shape, strides, start)

    def __setitem__(self, key, value):
        if self.dtype.fields is not None and (
            isinstance(key, str)
            or isinstance(key, list)
            and key
            and all(isinstance(k, str) for k in key)
        ):
            self[key][...] = value
            return
        if self._storage.readonly:
            raise ValueError("assignment destination is read-only")
        if getattr(self, "_warn_on_write", False):
            import warnings

            warnings.warn(
                "Writing to overlapping broadcast arrays is deprecated. Make a copy before writing.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._warn_on_write = False
        full_mask = False
        if is_advanced(key):
            selection = Selection(self, key)
            shape, scalar = selection.shape, selection.scalar
            full_mask = selection.full_mask
            targets = selection.positions()
        else:
            shape, strides, start, scalar = index_layout(
                self._shape, self._strides, self._offset, key
            )
            targets = offsets(shape, strides, start)
        if scalar and isinstance(value, ndarray) and not value.ndim:
            if self.dtype.kind in "iu" and type(value).__int__ is not ndarray.__int__:
                value = int(value)
            elif (
                self.dtype.kind == "f"
                and type(value).__float__ is not ndarray.__float__
            ):
                value = float(value)
        if (
            not scalar
            and not isinstance(value, (ndarray, generic))
            and hasattr(value, "__array__")
        ):
            value = asarray(value)
        if isinstance(value, memoryview) and self.dtype.kind != "O":
            value = value.tolist()
        if (
            self.dtype.kind in "SU"
            and scalar
            and not isinstance(value, (str, bytes, generic, ndarray))
            and hasattr(value, "__getitem__")
        ):
            raise ValueError("setting an array element with a sequence")
        if (
            not scalar
            and self.dtype.kind != "O"
            and not isinstance(
                value, (str, bytes, list, tuple, range, generic, ndarray)
            )
            and hasattr(value, "__getitem__")
        ):
            value = _nested_view(value)
        if self.dtype.char == "c" and isinstance(value, (str, bytes)) and shape:
            value = [value[i : i + 1] for i in range(len(value))]
        if (
            not isinstance(value, (ndarray, list, tuple, range))
            or (isinstance(value, tuple) and self.dtype.fields is not None)
            or (scalar and self.dtype.hasobject)
        ):
            flags = set()
            number = cast_for_write(self.dtype, value, flags)
            if flags:
                report(flags, "cast")
            if (
                key is Ellipsis
                and self.size > 1
                and self._storage.pitch == self.itemsize
                and not isinstance(self._storage.raw, list)
                and not self.dtype.hasobject
                and (self.flags.c_contiguous or self.flags.f_contiguous)
            ):
                self._storage[self._offset] = number
                pos = self._offset * self.itemsize + self._storage.offset
                raw = self._storage.raw
                raw[pos : pos + self.nbytes] = (
                    bytes(raw[pos : pos + self.itemsize]) * self.size
                )
                return
            for target in targets:
                self._storage[target] = number
            return
        if (self.dtype.fields is not None or self.dtype.kind == "O") and not isinstance(
            value, ndarray
        ):
            if (
                self.dtype.kind == "O"
                and len(shape) == 1
                and isinstance(value, (list, tuple))
            ):
                source = ndarray((len(value),), object)
                source._storage.raw[:] = value
            else:
                source = asarray(value, self.dtype)
        else:
            source = asarray(value)
        if full_mask and source.ndim > 1:
            raise TypeError(
                "boolean assignment requires a scalar or one-dimensional input"
            )
        if (
            scalar
            and source.ndim
            and not (
                self.dtype.fields is not None
                and source.dtype.fields is not None
                and source.size == 1
            )
        ):
            raise ValueError("cannot assign a sequence to a scalar")
        # All views retain the owner's exact memoryview. Snapshot before writing
        # through a second view of the same allocation, e.g. a[1:] = a[:-1].
        if source._storage.raw is self._storage.raw:
            source = source.copy()
        while source.ndim > len(shape) and source.shape[0] == 1:
            source = source.squeeze(0)
        if source.dtype.kind == "c" and self.dtype.kind in "iuf":
            import warnings
            from .exceptions import ComplexWarning

            warnings.warn(
                "Casting complex values to real discards the imaginary part",
                ComplexWarning,
                stacklevel=2,
            )
        try:
            steps = broadcast_strides(source.shape, source._strides, shape)
        except ValueError:
            target_shape = str(shape).replace(" ", "")
            raise ValueError(
                f"could not broadcast input array from shape {source.shape} into shape {target_shape}"
            ) from None
        if (
            key is Ellipsis
            and self.shape == source.shape
            and self.dtype.kind in "biufcMm"
            and self.dtype == source.dtype
            and _copy_packed(self, source)
        ):
            return
        reads = offsets(shape, steps, source._offset)
        if self.dtype.kind == "\0" or source.dtype.kind == "\0":
            if self.dtype.char in ("\0", "d") and source.dtype.char in ("\0", "d"):
                # Apply a single ratio to raw doubles. Decoding the source
                # and re-encoding the target would introduce extra rounding.
                scaled = self.dtype if self.dtype.kind == "\0" else source.dtype
                factor = scaled._factor(source.dtype, self.dtype)
                dest_data = self.view(float)._storage
                src_data = source.view(float)._storage
                for dest, src in zip(targets, reads, strict=True):
                    dest_data[dest] = src_data[src] * factor
                return
        flags = set()
        for dest, src in zip(targets, reads, strict=True):
            value = source._storage[src]
            self._storage[dest] = _cast_element(value, source.dtype, self.dtype, flags)
        if flags:
            report(flags, "cast")

    def transpose(self, /, *axes):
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

    def swapaxes(self, /, axis1, axis2):
        i = normalize_axis_index(axis1, self.ndim, "axis1")
        j = normalize_axis_index(axis2, self.ndim, "axis2")
        order = list(range(self.ndim))
        order[i], order[j] = order[j], order[i]
        return self.transpose(order)

    def squeeze(self, /, axis=None):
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

    def reshape(self, /, *shape, order="C", copy=None):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        target = normalize_shape(shape, self.size)
        if order == "F" or (order == "A" and self.flags.f_contiguous):
            return self.T.reshape(target[::-1], copy=copy).T
        if order not in ("C", "A"):
            raise ValueError("reshape order must be C, F or A")
        steps = reshape_strides(self._shape, self._strides, target)
        if steps is None and copy is False:
            raise ValueError("Unable to avoid creating a copy while reshaping.")
        if steps is None or copy is True:
            return self.copy().reshape(target)
        return self._view(target, steps, self._offset)

    def copy(self, /, order="C"):
        from ._construction import arranged

        result = arranged(self, "K" if order is None else order)
        if type(self) is ndarray:
            return result
        result = result._finalize_as(self)
        if getattr(result, "_sharedmask", False):
            result.unshare_mask()
        return result

    def flatten(self, /, order="C"):
        return self.ravel(order).copy()

    def repeat(self, /, repeats, axis=None):
        from ._construction import repeat

        return self._wrap_method_result(repeat(self, repeats, axis))

    def clip(self, /, min=None, max=None, out=None, **kwargs):
        from ._math_extra import clip

        return clip(self, min, max, out=out, **kwargs)

    def round(self, /, decimals=0, out=None):
        from ._math_extra import round

        return self._wrap_method_result(round(self, decimals, out=out), out)

    def __round__(self, ndigits=0):
        return self.round(ndigits)

    def ravel(self, /, order="C"):
        if isinstance(order, str):
            order = order.upper()
        if order == "K":
            from ._sorting import _merge

            return self.transpose(_merge([-abs(s) for s in self._strides])).ravel()
        if order == "F" or order == "A" and self.flags.f_contiguous:
            return self.T.ravel()
        if order not in ("C", "A"):
            raise ValueError("invalid order")
        if not self.flags.c_contiguous:
            result = self.copy(order="C")
            result._shape = (self.size,)
            result._strides = (1,)
            return result
        if (
            self._storage.pitch != self.itemsize
            and self.itemsize
            and not self.dtype.hasobject
        ):
            return self._byte_view(self.dtype, (self.size,), (self.itemsize,))
        return self.reshape(-1)

    def tolist(self, /):
        if self.ndim == 0:
            return self._item_value(self._offset)
        if self.ndim == 1 and self.dtype.kind in "mM":
            return [
                self._item_value(i)
                for i in offsets(self.shape, self._strides, self._offset)
            ]
        if self.ndim == 1:
            if (
                self.dtype.kind in "SU"
                and self.strides == (self.itemsize,)
                and self.itemsize
                and not isinstance(self._storage.raw, list)
            ):
                raw = self.tobytes()
                width = self.itemsize
                zero = b"\0"
                if self.dtype.kind == "U":
                    raw = raw.decode(
                        "utf-32-le" if self.dtype.order == "little" else "utf-32-be"
                    )
                    width //= 4
                    zero = "\0"
                return [
                    raw[i : i + width].rstrip(zero) for i in range(0, len(raw), width)
                ]
            return [
                self._storage[i]
                for i in offsets(self.shape, self._strides, self._offset)
            ]
        return [self[i].tolist() for i in range(len(self))]

    def __sizeof__(self, /):
        # Shape and stride tuples are per-array. Only the owner accounts for
        # the backing data, so transposes and other views do not count it twice.
        metadata = self._shape.__sizeof__() + self._strides.__sizeof__()
        return (
            object.__sizeof__(self)
            + metadata
            + (self.nbytes if self.flags.owndata else 0)
        )

    def __repr__(self):
        from ._printing import array_repr

        if self.dtype.fields is not None and self.dtype.kind in "biufc":
            from ._printing import array2string

            body = array2string(
                self.view(self.dtype.type), separator=", ", prefix="array("
            )
            return f"array({body}, dtype={self.dtype})"
        return array_repr(self)

    def __format__(self, spec):
        if self.ndim == 0:
            return format(ndarray.__getitem__(self, ()), spec)
        return object.__format__(self, spec)

    def __str__(self):
        from ._printing import array_str

        return array_str(self)

    def conj(self, /, out=None):
        return self.conjugate(out)

    def conjugate(self, /, out=None):
        from ._ops import conjugate

        try:
            return conjugate(self, out=out)
        except AttributeError as error:
            if self.dtype.kind != "O":
                raise
            raise TypeError("object does not support conjugate") from error

    def sort(self, /, axis=-1, kind=None, order=None, *, stable=None):
        from ._sorting import _arrange, _kind

        return _arrange(self, axis, _kind(kind, stable), order, inplace=True)

    def argsort(self, /, axis=-1, kind=None, order=None, *, stable=None):
        from ._sorting import argsort

        return self._wrap_method_result(argsort(self, axis, kind, order, stable=stable))

    def partition(self, /, kth, axis=-1, kind="introselect", order=None):
        from ._sorting import _partition

        return _partition(self, kth, axis, kind, order, inplace=True)

    def argpartition(self, /, kth, axis=-1, kind="introselect", order=None):
        from ._sorting import argpartition

        return argpartition(self, kth, axis, kind, order)

    def searchsorted(self, /, v, side="left", sorter=None):
        from ._sorting import searchsorted

        return searchsorted(self, v, side, sorter)

    def nonzero(self, /):
        from ._selection import nonzero

        return nonzero(self)

    def take(self, /, indices, axis=None, out=None, mode="raise"):
        from ._selection import take

        return self._wrap_method_result(take(self, indices, axis, out, mode), out)

    def put(self, /, indices, values, mode="raise"):
        from ._selection import put

        return put(self, indices, values, mode)

    def choose(self, /, choices, *more, out=None, mode="raise"):
        from ._selection import choose

        return self._wrap_method_result(
            choose(self, (choices, *more) if more else choices, out, mode), out
        )

    def compress(self, /, condition, axis=None, out=None):
        from ._selection import compress

        return self._wrap_method_result(compress(condition, self, axis, out), out)

    def dot(self, /, b, out=None):
        from ._products import dot

        return dot(self, b, out=out)

    def diagonal(self, /, offset=0, axis1=0, axis2=1):
        from ._products import diagonal

        return self._wrap_method_result(diagonal(self, offset, axis1, axis2))

    def trace(self, /, offset=0, axis1=0, axis2=1, dtype=None, out=None):
        from ._products import trace

        return self._wrap_method_result(
            trace(self, offset, axis1, axis2, dtype, out), out
        )

    def sum(self, /, *args, **kwargs):
        from ._reductions import sum

        return sum(self, *args, **kwargs)

    def prod(self, /, *args, **kwargs):
        from ._reductions import prod

        return prod(self, *args, **kwargs)

    def all(self, /, *args, **kwargs):
        from ._reductions import all

        if "dtype" in kwargs:
            from ._ops import logical_and

            return logical_and.reduce(self, *args, **kwargs)
        return all(self, *args, **kwargs)

    def any(self, /, *args, **kwargs):
        from ._reductions import any

        if "dtype" in kwargs:
            from ._ops import logical_or

            return logical_or.reduce(self, *args, **kwargs)
        return any(self, *args, **kwargs)

    def min(self, /, *args, **kwargs):
        from ._reductions import min

        return min(self, *args, **kwargs)

    def max(self, /, *args, **kwargs):
        from ._reductions import max

        return max(self, *args, **kwargs)

    def mean(self, /, *args, **kwargs):
        from ._reductions import mean

        return mean(self, *args, **kwargs)

    def var(self, /, *args, **kwargs):
        from ._reductions import var

        return var(self, *args, **kwargs)

    def std(self, /, *args, **kwargs):
        from ._reductions import std

        return std(self, *args, **kwargs)

    def argmin(self, /, *args, **kwargs):
        from ._reductions import argmin

        return argmin(self, *args, **kwargs)

    def argmax(self, /, *args, **kwargs):
        from ._reductions import argmax

        return argmax(self, *args, **kwargs)

    def cumsum(self, /, *args, **kwargs):
        from ._reductions import cumsum

        return cumsum(self, *args, **kwargs)

    def cumprod(self, /, *args, **kwargs):
        from ._reductions import cumprod

        return cumprod(self, *args, **kwargs)

    def ptp(self, *args, **kwargs):
        from ._reductions import ptp

        return ptp(self, *args, **kwargs)


def _has_buffer(value):
    if (
        isinstance(
            value,
            (
                ndarray,
                generic,
                str,
                bytes,
                type,
                list,
                tuple,
                int,
                float,
                complex,
                dict,
                range,
            ),
        )
        or value is None
    ):
        return False
    if isinstance(value, memoryview):
        return True
    if sys.version_info >= (3, 12):
        from collections.abc import Buffer

        return isinstance(value, Buffer)
    try:
        memoryview(value)
    except TypeError:
        return False
    return True


def _nested_view(value):
    if (
        isinstance(
            value,
            (
                generic,
                str,
                bytes,
                type,
                int,
                float,
                complex,
                ndarray,
                list,
                tuple,
                range,
                dict,
            ),
        )
        or value is None
    ):
        return value
    if _has_buffer(value) or any(
        hasattr(value, k)
        for k in ("__array__", "__array_struct__", "__array_interface__")
    ):
        return asarray(value)
    if hasattr(value, "__getitem__") and hasattr(value, "__len__"):
        try:
            n = len(value)
        except (MemoryError, RecursionError):
            raise
        except Exception:
            return value
        if hasattr(value, "__iter__"):
            return list(value)
        parts = []
        for i in range(n):
            try:
                parts.append(value[i])
            except IndexError:
                break
            except KeyError:
                return value
        return parts
    return value


def _copy_packed(dst, src):
    """Copy complete elements without interpreting floats or changing padding."""
    if not src.size:
        return True
    a, b = src._storage, dst._storage
    if (
        isinstance(a.raw, list)
        or isinstance(b.raw, list)
        or getattr(a, "unbacked", False)
        or getattr(b, "unbacked", False)
    ):
        return False
    start = a.offset + a.pitch * src._offset
    dest = b.offset + b.pitch * dst._offset
    if src.strides == dst.strides and src.flags.forc and dst.flags.forc:
        size = src.nbytes
        b.raw[dest : dest + size] = a.raw[start : start + size]
        return True
    if src.ndim == 1:
        step, write = src.strides[0], dst.strides[0]
        count = src.size
        if not step or abs(write) < src.itemsize:
            return False
        if (
            a.typed is not None
            and b.typed is not None
            and a.typed.format == b.typed.format
        ):
            b.typed[dst._offset :: dst._strides[0]][:count] = a.typed[
                src._offset :: src._strides[0]
            ][:count]
        else:
            srcbytes, dstbytes = (
                memoryview(a.raw).cast("B"),
                memoryview(b.raw).cast("B"),
            )
            for lane in range(src.itemsize):
                dstbytes[dest + lane :: write][:count] = srcbytes[start + lane :: step][
                    :count
                ]
        return True
    return False


def _flatten(value, flat, record, depth=0):
    original = value
    value = _nested_view(value)
    if isinstance(value, ndarray):
        if depth + value.ndim > 64:
            raise ValueError(
                "requested array would exceed the maximum number of dimensions"
            )
        if value.size > sys.maxsize // 8:
            raise MemoryError("array is too large for a Python list")
        if depth and not value.ndim:
            if isinstance(original, memoryview):
                raise ValueError("cannot nest a scalar memoryview")
            if (
                type(value).__float__ is not ndarray.__float__
                and value.dtype.kind == "f"
            ):
                flat.append(float(value))
                return ()
        flat.extend(flatiter(value))
        return value.shape
    if (
        not isinstance(value, (tuple, list, range))
        or record
        and isinstance(value, tuple)
    ):
        flat.append(value)
        return ()
    if depth >= 64:
        raise ValueError(
            "requested array would exceed the maximum number of dimensions"
        )
    # Keep a stable set of operands across shape discovery and conversion.
    # List entries may be replaced or removed while another thread reads.
    parts = value.copy() if type(value) is list else value
    length = len(parts)
    inner = None
    cached = []
    for i, part in enumerate(parts):
        if isinstance(part, ndarray):
            cached.append((i, part))
        shape = _flatten(part, flat, record, depth + 1)
        if type(value) is list and len(value) != length:
            raise RuntimeError(
                "Inconsistent object during array creation? Sequence changed length."
            )
        if inner is not None and inner != shape:
            raise ValueError(
                f"setting an array element with a sequence. The detected shape was ({length},) + inhomogeneous part."
            )
        inner = shape
    # Mixed sequences can invoke arbitrary Python callbacks. In that case
    # reject any invalidation of an array already inspected by a callback.
    if cached and len(cached) != length:
        current = value.copy() if type(value) is list else value
        if len(current) != length or any(current[i] is not item for i, item in cached):
            raise RuntimeError(
                "Inconsistent object during array creation? Array changed during conversion."
            )
    return (length,) + (inner or ())


def _object_shape(value, ndmax=64):
    # Unpack only complete levels. Keep original objects if the next
    # level is ragged, even for objects providing an array protocol.
    items = [value]
    shape = ()
    while len(shape) < ndmax and items:
        rows = [_nested_view(x) for x in items]
        if not all(
            isinstance(x, (list, tuple, range, ndarray)) and getattr(x, "ndim", 1) > 0
            for x in rows
        ):
            break
        n = len(rows[0])
        if any(len(x) != n for x in rows):
            break
        ranks = {x.ndim for x in rows if isinstance(x, ndarray)}
        if len(ranks) > 1 or (
            not n
            and ranks
            and max(ranks) > 1
            and any(not isinstance(x, ndarray) for x in rows)
        ):
            raise ValueError(
                "could not broadcast a nested array into an object sequence"
            )
        shape += (n,)
        items = [v for x in rows for v in x]
    if len(shape) == 64:
        items = [
            v.item() if isinstance(v, ndarray) and v.size == 1 else v for v in items
        ]
    return shape, items


def _inferred(flat):
    if not flat:
        return _dtype(float)
    dt = infer_scalar(flat[0])
    for value in flat[1:]:
        try:
            dt = promote_types(dt, infer_scalar(value))
        except TypeError:
            return _dtype(object)
    return dt


def _expand_subarray(obj, dt, order):
    result = ndarray(obj.shape + dt.shape, dt.base, order="F" if order == "F" else "C")
    result[...] = obj.reshape(obj.shape + (1,) * len(dt.shape))
    return result


def array(
    object,
    dtype=None,
    *,
    copy=True,
    order="K",
    subok=False,
    ndmin=0,
    ndmax=None,
    like=None,
):
    from ._globals import _CopyMode
    import operator

    obj = object
    if like is not None and not hasattr(like, "__array_function__"):
        raise TypeError("like must implement __array_function__")
    if isinstance(copy, _CopyMode):
        copy = None if copy is _CopyMode.IF_NEEDED else bool(copy)
    elif copy is not None and not isinstance(copy, str):
        copy = bool(copy)
    ndmax = 64 if ndmax is None else operator.index(ndmax)
    if not 0 <= ndmax <= 64:
        raise ValueError("ndmax must be in the range 0 to 64")
    if ndmin > ndmax:
        raise ValueError("ndmin must be <= ndmax")
    if isinstance(obj, ndarray) and obj.ndim > ndmax:
        raise ValueError("object too deep for desired array")
    if isinstance(copy, str):
        raise ValueError(
            "strings are not allowed for 'copy' keyword. Use True/False/None instead."
        )
    if isinstance(dtype, type) and issubclass(dtype, _dtype):
        if dtype is _dtype:
            raise TypeError("Cannot convert np.dtype into a dtype")
        dtype = _dtype(dtype.type) if dtype._parametric and dtype._legacy else dtype()
    if (
        isinstance(obj, generic)
        and hasattr(obj, "_view")
        and obj.dtype.fields is not None
        and (dtype is None or obj.dtype == dtype)
    ):
        scalar = obj
        obj = obj._view
        if dtype is None and copy is not True:
            obj = obj._view(obj.shape, obj._strides, obj._offset)
            obj._base = scalar
        elif dtype is not None and copy is None:
            copy = True
    if isinstance(dtype, str) and dtype == "c":

        def split_chars(item, depth):
            if depth > 64:
                raise ValueError(
                    "requested array would exceed the maximum number of dimensions"
                )
            if isinstance(item, (bytes, str)):
                return [item[i : i + 1] for i in range(len(item))]
            if isinstance(item, (tuple, list)):
                return [split_chars(v, depth + 1) for v in item]
            return item

        obj = split_chars(obj, 0)
    if order is None:
        order = "K"
    if order not in ("K", "C", "A", "F"):
        raise ValueError("invalid order")
    dt = (
        (dtype if isinstance(dtype, _dtype) else _dtype(dtype))
        if dtype is not None
        else None
    )
    if (
        type(obj) in (list, tuple)
        and obj
        and type(obj[0]) is ndarray
        and obj[0].ndim < ndmax
        and obj[0].dtype.kind in "biufcO"
        and obj[0].dtype.isnative
        and (dt is None or dt == obj[0].dtype)
        and copy is not False
        and order != "F"
        and ndmin in (0, 1)
        and all(
            type(a) is ndarray and a.shape == obj[0].shape and a.dtype == obj[0].dtype
            for a in obj
        )
    ):
        # Stacking homogeneous numeric arrays need not expand every item
        # into a Python scalar. Copy each contiguous row as one byte span.
        first = obj[0]
        result = ndarray((len(obj),) + first.shape, first.dtype)
        if first.dtype.kind == "O":
            for i, a in enumerate(obj):
                result[i, ...] = a
            return result
        row = first.nbytes
        for i, a in enumerate(obj):
            result._storage.raw[i * row : (i + 1) * row] = a.tobytes()
        return result
    if (
        dt is None
        and copy is not False
        and ndmin in (0, 1)
        and type(obj) in (list, tuple)
        and obj
        and ndmax > 0
        and type(obj[0]) is bool
        and all(type(v) is bool for v in obj)
    ):
        result = ndarray((len(obj),), bool)
        result._storage.raw[:] = bytes(obj)
        return result
    if _has_buffer(obj):
        from ._buffer import import_view

        obj = import_view(memoryview(obj))
    if (
        not isinstance(obj, (ndarray, generic))
        and not hasattr(obj, "__array__")
        and hasattr(obj, "__array_struct__")
    ):
        from ._interop import from_array_struct

        obj = from_array_struct(obj.__array_struct__)
    if (
        not isinstance(obj, ndarray)
        and not hasattr(obj, "__array__")
        and hasattr(obj, "__array_interface__")
    ):
        interface = obj.__array_interface__
        provider = obj
        if not isinstance(interface, dict):
            raise TypeError("__array_interface__ must be a dictionary")
        if "shape" not in interface and "data" in interface:
            raise ValueError("Missing __array_interface__ shape")
        shape = interface.get("shape", ())
        if not isinstance(shape, tuple):
            raise TypeError("shape must be a tuple")
        if len(shape) > 64:
            raise ValueError("number of dimensions must be within [0, 64]")
        shape = normalize_shape(shape)
        steps = interface.get("strides")
        if steps is not None:
            if not isinstance(steps, tuple):
                raise TypeError("strides must be a tuple")
            if len(steps) != len(shape):
                raise ValueError("strides and shape must have the same length")
        payload = interface.get("data")
        base = getattr(
            obj, "base", getattr(interface, "owner", getattr(payload, "owner", None))
        )
        if "typestr" not in interface:
            raise ValueError("Missing __array_interface__ typestr")
        typestr = interface["typestr"]
        if not isinstance(typestr, str) or not typestr.isascii():
            raise TypeError("invalid array interface typestr")
        if "data" not in interface:
            if size_of(shape) != 1:
                raise ValueError("scalar interface must describe one element")
            obj = ndarray(shape, typestr)
            obj._storage[0] = obj.dtype.convert(provider)
        elif payload is None:
            raise TypeError("array interface data must be a buffer or pointer tuple")
        elif isinstance(payload, tuple) and payload[0] == 0:
            if size_of(shape) and _dtype(typestr).itemsize:
                raise ValueError("data is NULL but array contains data")
            obj = ndarray(shape, typestr)
            obj._base = provider
            obj._owns_empty_data = True
        elif isinstance(base, ndarray) and isinstance(payload, tuple):
            address, readonly = payload
            if address != base.ctypes.data:
                raise ValueError("array interface does not match the supplied owner")
            fields = interface.get("descr")
            if fields == [("", interface["typestr"])]:
                fields = None
            view_dt = _dtype(fields or interface["typestr"])
            # StringDType headers hold offsets into Python-owned storage.
            # Only their read-only byte layout can be exposed as a view.
            if (
                (view_dt.hasobject or (base.dtype.hasobject and base.dtype.kind != "T"))
                and view_dt != base.dtype
            ) or view_dt.itemsize > base.itemsize:
                raise TypeError("incompatible record layout")
            strides = interface.get("strides")
            if shape != base.shape and (
                not base.flags.c_contiguous or view_dt.hasobject
            ):
                raise ValueError("array interface shape differs from the owner")
            if strides is not None and tuple(strides) != base.strides:
                raise ValueError("array interface strides differ from the owner")
            if shape != base.shape:
                if (
                    strides is not None
                    or size_of(shape) * view_dt.itemsize > base.nbytes
                ):
                    raise ValueError("array interface would exceed the supplied buffer")
                strides = tuple(n * view_dt.itemsize for n in c_strides(shape))
            obj = (
                base._view(base.shape, base._strides, base._offset)
                if view_dt.hasobject
                else base._byte_view(
                    view_dt, shape, base.strides if strides is None else strides
                )
            )
            obj._base = provider
            if readonly or base.dtype.kind == "T":
                obj._storage = obj._storage.toreadonly()
        elif (
            isinstance(interface, dict)
            and "data" in interface
            and not isinstance(interface["data"], tuple)
        ):
            obj = ndarray(
                interface["shape"],
                interface["typestr"],
                buffer=interface["data"],
                offset=interface.get("offset", 0),
                strides=interface.get("strides"),
            )
        else:
            raise ValueError("invalid or unsupported array interface")
    if not isinstance(obj, (ndarray, generic, type)) and hasattr(obj, "__array__"):
        method = obj.__array__
        args = () if dt is None else (dt,)
        if copy is None:
            obj = method(*args)
        else:
            try:
                obj = method(*args, copy=copy)
            except TypeError:
                import inspect
                import warnings

                try:
                    inspect.signature(method).bind(*args, copy=copy)
                except TypeError:
                    warnings.warn(
                        "__array__ implementation must implement the 'copy' keyword",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                    if copy is False:
                        raise ValueError(
                            "Unable to avoid copy. See https://numpy.org/doc/stable/numpy_2_0_migration_guide.html"
                        ) from None
                    obj = method(*args)
                else:
                    raise
            else:
                # A producer accepting copy owns the requested copy.
                copy = None if copy else False
        if not isinstance(obj, ndarray):
            raise ValueError("object __array__ method not producing an array")
    if isinstance(obj, ndarray):
        if dt is not None and not dt.itemsize and dt.kind in "SU":
            from ._dtype import _chars

            width = _chars(obj.dtype) or max(
                (len(v) if isinstance(v, bytes) else len(str(v)) for v in obj.flat),
                default=0,
            )
            dt = _dtype(dt.kind + str(width or obj.itemsize or 1))
        dt = dt or obj.dtype
        if dt.subdtype:
            if copy is False:
                raise ValueError("subarray conversion requires a copy")
            return _expand_subarray(obj, dt, order)

        if (
            copy is not True
            and dt == obj.dtype
            and (dt.kind != "T" or dt is obj.dtype)
            and (order in ("K", "A") or obj.flags[order])
        ):
            if (subok or type(obj) is ndarray) and (
                dt is obj.dtype
                or not isinstance(dtype, _dtype)
                and dt.char == obj.dtype.char
            ):
                result = obj
            else:
                result = ndarray._view(
                    obj, obj.shape, obj._strides, obj._offset, subok=False
                )
                result._base = obj
                result._dtype = dt
        else:
            if copy is False:
                raise ValueError(
                    "Unable to avoid copy while creating an array as requested"
                )
            from ._construction import arranged

            result = arranged(obj, order, dt)
            if subok and type(obj) is not ndarray:
                result = result._finalize_as(obj)
    else:
        if copy is False:
            raise ValueError(
                "Unable to avoid copy while creating an array as requested"
            )
        flat = []
        if dt is not None and dt.kind == "O":
            shape, flat = _object_shape(obj, ndmax)
        else:
            shape = _flatten(
                obj,
                flat,
                dt is not None and (dt.fields is not None or dt.subdtype is not None),
            )
        if len(shape) > ndmax:
            raise ValueError(
                f"setting an array element with a sequence. The requested array would exceed the maximum number of dimension of {ndmax}."
            )
        if dt is None:
            dt = _inferred(flat)
            if dt.kind == "O":
                # Preserve zero-dimensional arrays as objects during discovery.
                shape, flat = _object_shape(obj, ndmax)
        if (
            dt.kind == "V"
            and not dt.itemsize
            and dt.fields is None
            and dt.subdtype is None
        ):
            dt = _discover_void(flat)
        if dt.kind in "SU" and not dt.itemsize:
            dt = _dtype(
                dt.kind
                + str(
                    max(
                        [1]
                        + [
                            len(v) if isinstance(v, bytes) else len(str(v))
                            for v in flat
                        ]
                    )
                )
            )
        if dt.kind in "mM" and dt.unit == "generic":
            unit = discover_unit(flat, dt.kind == "M")
            dt = _dtype(f"{dt.kind}8[{unit}]")
        if dt.subdtype:
            from ._indexing import ndindex

            result = ndarray(
                shape + dt.shape, dt.base, order="F" if order == "F" else "C"
            )
            for idx, cell in zip(ndindex(shape), flat, strict=True):
                result[idx] = cell
            return result
        result = ndarray(shape, dt)
        flags = set()
        scalar_cast = (
            isinstance(obj, generic)
            and dt.kind in "biufcmM"
            and dt.kind != obj.dtype.kind
        )
        for index, value in enumerate(flat):
            result._storage[index] = cast_for_write(
                dt, value, flags, casting=scalar_cast
            )
        if flags:
            report(flags, "cast")
    if order == "F" and not result.flags.f_contiguous:
        result = result.copy("F")
    if result.ndim < ndmin:
        return result.reshape((1,) * (ndmin - result.ndim) + result.shape)
    return result


def asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None):
    if device not in (None, "cpu"):
        raise ValueError(
            f'Device not understood. Only "cpu" is allowed, but received: {device}'
        )
    return array(a, dtype, order=order or "K", copy=copy, like=like)


def _creation_dtype(spec):
    if isinstance(spec, type) and issubclass(spec, _dtype) and spec is not _dtype:
        spec = _dtype(spec.type) if spec._parametric and spec._legacy else spec()
    dt = _dtype(spec)
    if dt.kind in "SU" and not dt.itemsize:
        dt = _dtype(dt.kind + "1")
    return dt


def empty(shape, dtype=None, order="C", *, device=None, like=None):
    if device not in (None, "cpu"):
        raise ValueError(
            f'Device not understood. Only "cpu" is allowed, but received: {device}'
        )
    if like is not None:
        raise TypeError("like must implement array dispatch")
    dtype = _creation_dtype(dtype)
    if order not in ("C", "F"):
        raise ValueError("order must be C or F")
    a = ndarray(shape, dtype)
    if order == "F" and a.size:
        a._strides = c_strides(a.shape[::-1])[::-1]
    return a


def _zero_objects(a):
    if a.dtype.hasobject and a.dtype.kind != "T":
        a._storage.raw[:] = [a.dtype.convert(0)] * a.size
    return a


def zeros(shape, dtype=None, order="C", *, device=None, like=None):
    return _zero_objects(empty(shape, dtype, order, device=device, like=like))


def full(shape, fill_value, dtype=None, order="C", *, device=None, like=None):
    if dtype is None:
        dtype = asarray(fill_value).dtype
    result = empty(shape, dtype, order, device=device, like=like)
    if (
        result.dtype.kind in "mMV"
        and result.dtype.fields is None
        and isinstance(fill_value, (bool, int, float, complex))
    ):
        # full() fills via an unsafe cast, unlike direct scalar assignment.
        result[...] = asarray(fill_value)
    else:
        result[...] = fill_value
    return result


def ones(shape, dtype=None, order="C", *, device=None, like=None):
    return full(shape, 1, _creation_dtype(dtype), order, device=device, like=like)


def empty_like(
    prototype, /, dtype=None, order="K", subok=True, shape=None, *, device=None
):
    if device not in (None, "cpu"):
        raise ValueError(
            f'Device not understood. Only "cpu" is allowed, but received: {device}'
        )
    source = prototype
    a = asarray(prototype)
    if order not in ("C", "K", "A", "F"):
        raise ValueError("invalid order")
    out = ndarray(
        a.shape if shape is None else shape,
        a.dtype if dtype is None else _creation_dtype(dtype),
    )
    if out.size:
        if order == "F" or (
            order == "A" and a.flags.f_contiguous and not a.flags.c_contiguous
        ):
            out._strides = c_strides(out.shape[::-1])[::-1]
        elif order == "K" and out.ndim == a.ndim:
            from ._layout import compact_strides

            out._strides = compact_strides(out.shape, a._strides)
    if subok and isinstance(source, ndarray) and type(source) is not ndarray:
        out = out._finalize_as(source)
        if getattr(out, "_sharedmask", False):
            out.unshare_mask()
    return out


def full_like(a, fill_value, dtype=None, order="K", subok=True, shape=None):
    from ._selection import copyto

    result = empty_like(a, dtype, order, subok, shape)
    copyto(result, fill_value, casting="unsafe")
    return result


def ones_like(a, dtype=None, order="K", subok=True, shape=None):
    return full_like(a, 1, dtype, order, subok, shape)


def zeros_like(a, dtype=None, order="K", subok=True, shape=None):
    return _zero_objects(empty_like(a, dtype, order, subok, shape))


_NO_START = object()


def arange(
    start_or_stop=_NO_START,
    /,
    stop=None,
    step=1,
    dtype=None,
    *,
    device=None,
    like=None,
    **kwargs,
):
    if device not in (None, "cpu"):
        raise ValueError(
            f'Device not understood. Only "cpu" is allowed, but received: {device}'
        )
    if kwargs.keys() - {"start"} or (
        "start" in kwargs and start_or_stop is not _NO_START
    ):
        raise TypeError("invalid arguments to arange")
    if start_or_stop is _NO_START and stop is None:
        raise TypeError("arange() requires stop to be specified")
    start = kwargs.get("start", 0) if start_or_stop is _NO_START else start_or_stop
    values = (start, stop, step)
    for v in values:
        if isinstance(v, (list, tuple)):
            asarray(v)
    if dtype is None and any(isinstance(v, (str, bytes)) for v in values):
        dtype = str if any(isinstance(v, str) for v in values) else bytes
    if dtype is not None and _dtype(dtype).kind in "SUVT":
        raise TypeError(
            f"arange() not supported for inputs of DType {type(_dtype(dtype))}"
        )
    if dtype is None:
        kinds = [getattr(getattr(x, "dtype", None), "kind", None) for x in values]
        if "M" in kinds or "m" in kinds:
            dtype = "M" if "M" in kinds else "m"
    if dtype is not None and _dtype(dtype).kind in "mM":
        from ._time import common_unit, time_parts, NAT, timedelta64

        dt = _dtype(dtype)
        date = dt.kind == "M"
        if stop is None:
            if date:
                raise ValueError("arange requires a start and a stop for datetime")
            start, stop = 0, start
        start, stop, step = (
            x[()] if isinstance(x, ndarray) and not x.ndim else x
            for x in (start, stop, step)
        )
        relative = date and isinstance(stop, (int, timedelta64))
        a, ua = time_parts(start, date)
        b, ub = time_parts(stop, date and not relative)
        c, uc = time_parts(step, False)
        if NAT in (a, b, c):
            raise ValueError("arange cannot use NaT")
        unit = dt.unit
        if unit == "generic":
            unit = common_unit(common_unit(ua, ub, date and not relative), uc, False)
            dtype = _dtype(f"{dt.kind}8[{unit}]")
        start = rescale(a, ua, unit, date)
        stop = rescale(b, ub, unit, date and not relative) + (start if relative else 0)
        step = rescale(c, uc, unit, False)
        if not step:
            raise ValueError("arange step cannot be zero")
    elif stop is None:
        start, stop = 0, start
    if step == 0:
        raise ZeroDivisionError("division by zero")
    if dtype is None:
        dtype = float if any(isinstance(x, float) for x in (start, stop, step)) else int
    if all(isinstance(x, int) for x in (start, stop, step)):
        try:
            count = len(range(start, stop, step))
        except OverflowError:
            raise ValueError("Maximum allowed size exceeded") from None
    else:
        distance = (stop - start) / step
        if distance != distance:
            raise ValueError("arange: cannot compute length")
        if distance == 0:
            count = int((stop > start and step > 0) or (stop < start and step < 0))
        elif abs(distance) > sys.maxsize:
            raise ValueError("Maximum allowed size exceeded")
        else:
            count = max(0, int(distance) + (int(distance) < distance))
    result = ndarray(count, dtype)
    if result.dtype.kind == "b" and count > 2:
        raise TypeError("arange with boolean dtype is limited to length two")
    if count:
        first = result.dtype.convert(start)
        result._storage[0] = first
    if count > 1:
        delta = result.dtype.convert(start + step) - first
        for i in range(1, count):
            result._storage[i] = result.dtype.convert(first + i * delta, casting=True)
    return result


def astype(x, dtype, /, *, copy=True, device=None):
    if not isinstance(x, (ndarray, generic)):
        raise TypeError("Input should be a NumPy array or scalar")
    if device not in (None, "cpu"):
        raise ValueError(
            f'Device not understood. Only "cpu" is allowed, but received: {device}'
        )
    return x.astype(dtype, copy=copy)


# Adapted from NumPy 2.4.4, numpy/_core/numeric.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
def isscalar(element):
    import numbers
    from ._math_extra import ScalarType

    return (
        isinstance(element, generic)
        or type(element) in ScalarType
        or isinstance(element, numbers.Number)
    )


def iscomplexobj(x):
    from ._scalars import complexfloating

    try:
        return issubclass(x.dtype.type, complexfloating)
    except (AttributeError, TypeError):
        return asarray(x).dtype.kind == "c"


def isrealobj(x):
    return not iscomplexobj(x)


bind_array_methods(ndarray)
