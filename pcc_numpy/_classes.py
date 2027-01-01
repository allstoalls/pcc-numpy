# Adapted from NumPy 2.4.4, numpy/matrixlib/defmatrix.py and numpy/_core/records.py.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import ast
import operator
import sys
from ._array import array, asarray, ndarray
from ._dtype import dtype as descriptor
from ._layout import c_strides
from ._scalars import generic
from ._join import concatenate
from ._products import dot
from .linalg import LinAlgError


def _adopt(obj, a):
    obj.__dict__.update(a.__dict__)
    if obj._base is None:
        obj._base = a


class matrix(ndarray):
    """A two-dimensional array with matrix product semantics for *."""

    _wraps_slices = True

    def __array_finalize__(self, obj):
        if self.ndim < 2:
            self._strides = (0,) * (2 - self.ndim) + self._strides
            self._shape = (1,) * (2 - self.ndim) + self.shape
        elif self.ndim > 2:
            raise ValueError("matrix must be two-dimensional")

    def diagonal(self, offset=0, axis1=0, axis2=1):
        return asmatrix(super().diagonal(offset, axis1, axis2))

    @property
    def real(self):
        return asmatrix(self.A.real)

    @property
    def imag(self):
        return asmatrix(self.A.imag)

    def __init__(self, data, dtype=None, copy=True):
        if isinstance(data, str):
            data = data.strip().removeprefix("[").removesuffix("]")
            data = [
                [ast.literal_eval(v) for v in row.replace(",", " ").split()]
                for row in data.split(";")
            ]
        a = array(data, dtype, copy=True if copy else None, ndmin=2)
        if a.ndim != 2:
            raise ValueError("matrix must be two-dimensional")
        _adopt(self, a)

    def view(self, dtype=None, type=None):
        import builtins

        if type is None and not (
            isinstance(dtype, builtins.type) and issubclass(dtype, ndarray)
        ):
            type = matrix
        return self.A.view(dtype, type)

    def __reduce__(self):
        return matrix, (self.tolist(), self.dtype)

    def __setitem__(self, key, value):
        # Integer column indexing preserves a column when reading a
        # matrix but the corresponding base array target is one-dimensional.
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], slice)
            and isinstance(key[1], int)
        ):
            source = asarray(value)
            if source.ndim == 2 and source.shape[1] == 1:
                value = source[:, 0]
        super().__setitem__(key, value)

    def __getitem__(self, key):
        x = super().__getitem__(key)
        if not isinstance(x, ndarray):
            return x
        if (
            x.ndim == 1
            and isinstance(key, tuple)
            and len(key) == 2
            and not isinstance(key[1], ndarray)
            and hasattr(key[1], "__index__")
            and not isinstance(key[0], int)
        ):
            x = x.reshape(-1, 1)
        return asmatrix(x)

    @property
    def A(self):
        return self._view(self.shape, self._strides, self._offset)

    @property
    def A1(self):
        return self.A.ravel()

    @property
    def T(self):
        return asmatrix(self.A.T)

    @property
    def H(self):
        return asmatrix(self.A.T.conj())

    @property
    def I(self):
        a = self.A
        if self.shape[0] != self.shape[1]:
            return (
                (self.H * self).I * self.H
                if self.shape[0] > self.shape[1]
                else self.H * (self * self.H).I
            )
        n = self.shape[0]
        rows = [
            list(row) + [float(i == j) for j in range(n)]
            for i, row in enumerate(a.tolist())
        ]
        for i in range(n):
            best = max(range(i, n), key=lambda j: abs(rows[j][i]))
            rows[i], rows[best] = rows[best], rows[i]
            pivot = rows[i][i]
            if not pivot:
                raise LinAlgError("singular matrix")
            rows[i] = [v / pivot for v in rows[i]]
            for j in range(n):
                if j != i:
                    factor = rows[j][i]
                    rows[j] = [x - factor * y for x, y in zip(rows[j], rows[i])]
        return matrix([row[n:] for row in rows])

    def tolist(self):
        return self.A.tolist()

    def __mul__(self, other):
        return asmatrix(
            self.A * other
            if not asarray(other).ndim
            else dot(self.A, asmatrix(other).A)
        )

    def __rmul__(self, other):
        return asmatrix(
            self.A * other if not asarray(other).ndim else dot(other, self.A)
        )

    def __matmul__(self, other):
        return asmatrix(dot(self.A, other))

    def __rpow__(self, other):
        return NotImplemented

    def __ipow__(self, n):
        self[:] = self**n
        return self

    def __imul__(self, other):
        self[:] = self * other
        return self

    def __pow__(self, n):
        from ._grid import eye

        n = operator.index(n)
        if self.shape[0] != self.shape[1]:
            raise LinAlgError("expected square matrix")
        a = self.I if n < 0 else self
        result = asmatrix(eye(a.shape[0], dtype=a.dtype))
        n = abs(n)
        while n:
            if n % 2:
                result = result * a
            n //= 2
            if n:
                a = a * a
        return result

    def sum(self, axis=None, dtype=None, out=None):
        x = self.A.sum(axis=axis, dtype=dtype, out=out, keepdims=axis is not None)
        return x if axis is None or out is not None else asmatrix(x)


def _matrix_method(name):
    from functools import wraps

    method = getattr(ndarray, name)

    @wraps(method)
    def apply(self, *args, **kwargs):
        result = method(self.A, *args, **kwargs)
        return asmatrix(result)

    return apply


for _name in (
    "argsort byteswap clip compress conj conjugate copy cumprod cumsum dot flatten ravel repeat reshape round squeeze swapaxes transpose trace"
).split():
    setattr(matrix, _name, _matrix_method(_name))


def asmatrix(data, dtype=None):
    if isinstance(data, matrix) and (dtype is None or data.dtype == dtype):
        return data
    return matrix(data, dtype=dtype, copy=False)


def bmat(obj, ldict=None, gdict=None):
    if isinstance(obj, str):
        frame = sys._getframe(1)
        local = frame.f_locals if gdict is None else ldict
        global_ = frame.f_globals if gdict is None else gdict

        def resolve(k):
            if k in local:
                return local[k]
            if k in global_:
                return global_[k]
            raise NameError(k)

        obj = [
            [resolve(k) for k in row.replace(",", " ").split()]
            for row in obj.split(";")
        ]
    if isinstance(obj, ndarray):
        return matrix(obj)
    rows = obj if isinstance(obj[0], (tuple, list)) else [obj]
    return asmatrix(
        concatenate([concatenate([asmatrix(x).A for x in row], axis=1) for row in rows])
    )


class record(generic):
    """A writable scalar reference to a member of a structured array."""

    _record_type = True

    def __init__(self, owner, index):
        self._owner = owner
        self._index = index

    @property
    def dtype(self):
        return self._owner.dtype

    def _array_view(self):
        return self._owner._view((), (), self._index)

    def pprint(self):
        return str(dict(zip(self.dtype.names, self.item())))

    def __getitem__(self, name):
        if not isinstance(name, str):
            name = self.dtype.names[name]
        dt, offset = self.dtype.fields[name][:2]
        if dt.fields is not None:
            return record(self._owner._field(dt, offset).view(recarray), self._index)
        if dt.subdtype:
            return self._array_view()[name]
        return dt.scalar(self._owner._storage.field(dt, offset)[self._index])

    def __setitem__(self, name, value):
        if not isinstance(name, str):
            name = self.dtype.names[name]
        dt, offset = self.dtype.fields[name][:2]
        self._owner._storage.field(dt, offset)[self._index] = dt.convert(value)

    def __getattr__(self, name):
        if "_owner" in self.__dict__ and name in self.dtype.names:
            return self[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        elif name in self.dtype.names:
            self[name] = value
        else:
            raise AttributeError(name)

    def item(self):
        return self._owner._storage[self._index]

    def tolist(self):
        return self.item()

    def __reduce__(self):
        return _restore_record, (self.dtype, self.item())

    def __eq__(self, other):
        if isinstance(other, record):
            return self.item() == other.item()
        return self.item() == other

    def __repr__(self):
        from ._core.printoptions import format_options

        legacy = format_options.get()["legacy"] == 113
        text = _record_repr(self.item(), self.dtype, legacy=legacy)
        if legacy:
            return text
        return f"np.record({text}, dtype={self.dtype.descr!r})"


def _restore_record(dt, values):
    return array(values, dt).view(recarray)[()]


def _record_repr(values, dt, legacy=False, scalar=True):
    from ._printing import format_float_positional
    from ._time import datetime64

    parts = []
    for key, v in zip(dt.names, values, strict=True):
        t = dt[key]
        if t.fields is not None:
            text = _record_repr(v, t, legacy, scalar)
        elif t.kind == "M":
            text = str(datetime64(v, t.unit))
            if legacy and t.unit in ("Y", "M", "D"):
                year, month, day = map(int, (text + "-01-01").split("-")[:3])
                text = f"datetime.date({year}, {month}, {day})"
            else:
                text = repr(text)
        elif t.kind == "f" and not scalar:
            text = format_float_positional(t.scalar(v))
        else:
            text = repr(v)
        parts.append(text)
    return "(" + ", ".join(parts) + ("," if len(parts) == 1 else "") + ")"


class recarray(ndarray):
    _wraps_slices = True

    def __init__(
        self,
        shape,
        dtype=None,
        buf=None,
        offset=0,
        strides=None,
        formats=None,
        names=None,
        titles=None,
        byteorder=None,
        aligned=False,
        order="C",
    ):
        if dtype is None:
            if formats is None:
                raise ValueError("specify a dtype or formats")
            if isinstance(formats, str):
                formats = [t.strip() for t in formats.split(",")]
            if isinstance(names, str):
                names = [t.strip() for t in names.split(",")]
            if names is None:
                names = [f"f{i}" for i in range(len(formats))]
            dtype = list(zip(names, formats, strict=True))
        dt = descriptor(dtype, align=aligned)
        if byteorder:
            dt = dt.newbyteorder(byteorder)
        super().__init__(shape, dt)
        self.dtype = self._dtype
        if buf is not None:
            from ._io import frombuffer

            _adopt(self, frombuffer(buf, dt, self.size, offset).reshape(self.shape))
        if order == "F":
            self._strides = c_strides(self.shape[::-1])[::-1]
        if strides is not None:
            if any(s % self.itemsize for s in strides):
                raise ValueError("invalid record stride")
            steps = tuple(s // self.itemsize for s in strides)
            if (
                any(s < 0 for s in steps)
                or sum((n - 1) * s for n, s in zip(self.shape, steps, strict=True))
                >= self.size
            ):
                raise ValueError("strides exceed the supplied buffer")
            self._strides = steps

    @property
    def dtype(self):
        return self._dtype

    @dtype.setter
    def dtype(self, spec):
        dt = descriptor(spec, copy=True)
        if dt.kind == "V" and dt.names is not None:
            dt.type = record
        if "_dtype" in self.__dict__ and self._dtype.itemsize != dt.itemsize:
            raise ValueError("record layout size must be unchanged")
        self._dtype = dt

    def __array_finalize__(self, source):
        self.dtype = self._dtype

    def view(self, dtype=None, type=None):
        import builtins

        if isinstance(dtype, builtins.type) and issubclass(dtype, ndarray):
            type, dtype = dtype, None
        if type is None:
            type = self.__class__
        src = ndarray._view(self, self.shape, self._strides, self._offset, subok=False)
        if type is ndarray and dtype is None and self.dtype.type is record:
            src._dtype = descriptor(self.dtype, copy=True)
            from ._scalars import void

            src._dtype.type = void
        return src.view(dtype, type=type)

    def __repr__(self):
        if self.dtype.names is None:
            return "rec." + repr(asarray(self))

        def render(a):
            if not a.ndim:
                return _record_repr(a.item(), a.dtype, scalar=False)
            return "[" + ", ".join(render(a[i, ...]) for i in range(len(a))) + "]"

        return (
            "rec.array("
            + render(self)
            + ",\n          dtype="
            + repr(self.dtype.descr)
            + ")"
        )

    def __reduce__(self):
        from .rec import array as rec_array

        return rec_array, (asarray(self),)

    def field(self, attr, val=None):
        if not isinstance(attr, str):
            attr = self.dtype.names[attr]
        if val is not None:
            self[attr] = val
            return
        return self[attr]

    def _scalar(self, i):
        return record(self, i) if self.dtype.names is not None else super()._scalar(i)

    def __getattr__(self, name):
        if "_dtype" in self.__dict__ and name in (self.dtype.names or ()):
            return self[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name == "shape" and self.dtype.names and name in self.dtype.names:
            try:
                object.__setattr__(self, name, value)
                return
            except (ValueError, TypeError):
                pass
        if (
            name != "dtype"
            and not name.startswith("_")
            and name in (self.dtype.names or ())
        ):
            self[name] = value
        else:
            object.__setattr__(self, name, value)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if isinstance(value, ndarray) and value.dtype.names is not None:
            return value.view(type(self))
        return value
