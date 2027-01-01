# Adapted from NumPy 2.4.4. See licenses/NUMPY-MA.txt.
# Copyright (c) 2006, University of Georgia and Pierre G.F. Gerard-Marchant. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import builtins
import warnings


# numpy/ma/core.py
class MaskedArrayFutureWarning(FutureWarning):
    pass


class MAError(Exception):
    """Class for masked array related errors."""

    pass


class MaskError(MAError):
    """Class for mask related errors."""

    pass


def is_string_or_list_of_strings(val):
    return isinstance(val, str) or (
        isinstance(val, list) and val and builtins.all(isinstance(s, str) for s in val)
    )


import sys

np = umath = sys.modules[__package__.rpartition(".")[0]]
MaskType = bool_ = np.bool_
nomask = np.False_


def make_mask_descr(ndtype):
    t = np.dtype(ndtype)
    if t.names:
        return np.dtype([(k, make_mask_descr(t[k])) for k in t.names])
    if t.shape:
        return np.dtype((make_mask_descr(t.base), t.shape))
    return np.dtype(bool)


def _dtype(value):
    if isinstance(value, (np.dtype, type)):
        return np.dtype(value)
    return np.asarray(value).dtype


def default_fill_value(obj):
    t = _dtype(obj)
    if t.names:
        return tuple(default_fill_value(t[k]) for k in t.names)
    if t.subdtype:
        return default_fill_value(t.base)
    return {
        "b": True,
        "i": 999999,
        "u": 999999,
        "f": 1.0e20,
        "c": 1.0e20 + 0j,
        "S": b"N/A",
        "U": "N/A",
        "O": "?",
        "V": b"",
    }.get(t.kind, "NaT")


def minimum_fill_value(obj):
    dt = _dtype(obj)
    if dt.kind in "iu":
        return np.iinfo(dt).max
    if dt.kind == "b":
        return True
    if dt.kind in "fc":
        return np.inf
    if dt.kind in "SU":
        return ("\U0010ffff" if dt.kind == "U" else b"\xff") * dt.itemsize
    raise TypeError("unsupported minimum fill value")


def maximum_fill_value(obj):
    dt = _dtype(obj)
    if dt.kind in "iu":
        return np.iinfo(dt).min
    if dt.kind == "b":
        return False
    if dt.kind in "fc":
        return -np.inf
    if dt.kind in "SU":
        return "" if dt.kind == "U" else b""
    raise TypeError("unsupported maximum fill value")


def getdata(a, subok=True):
    return (
        a.data
        if isinstance(a, MaskedArray)
        else (np.asanyarray if subok else np.asarray)(a)
    )


def getmask(a):
    return a.mask if isinstance(a, MaskedArray) else nomask


def isMaskedArray(x):
    return isinstance(x, MaskedArray)


isMA = isarray = isMaskedArray


def is_mask(m):
    return hasattr(m, "dtype") and m.dtype == make_mask_descr(m.dtype)


def flatten_structured_array(a):
    a = np.asarray(a)
    if not a.dtype.names:
        return a.ravel()
    return np.asarray([x for row in a.ravel().tolist() for x in _flat(row)])


def _flat(row):
    if isinstance(row, tuple):
        for item in row:
            yield from _flat(item)
    else:
        yield row


def flatten_mask(mask):
    return flatten_structured_array(mask).astype(bool, copy=False)


def make_mask(m, copy=False, shrink=True, dtype=MaskType):
    if m is nomask:
        return nomask
    result = np.array(
        filled(m, True), dtype=make_mask_descr(dtype), copy=True if copy else None
    )
    return nomask if shrink and not flatten_mask(result).any() else result


def mask_or(m1, m2, copy=False, shrink=True):
    if m1 is nomask or m2 is nomask:
        other = m1 if m2 is nomask else m2
        return make_mask(other, copy, shrink, getattr(other, "dtype", bool))
    a, b = np.broadcast_arrays(m1, m2)
    if a.dtype.names:
        result = a.copy()
        for k in a.dtype.names:
            result[k] = mask_or(a[k], b[k], shrink=False)
    else:
        result = np.logical_or(a, b)
    return make_mask(result, False, shrink, result.dtype)


def _clean(x):
    if x is masked:
        return 0.0, True
    if isinstance(x, MaskedArray):
        return x.data, x._mask
    if isinstance(x, list):
        parts = [_clean(i) for i in x]
        return [p[0] for p in parts], [p[1] for p in parts]
    return x, False


def _mask_for(a, m):
    dt = make_mask_descr(a.dtype)
    if m is globals().get("masked", nomask) and m is not nomask:
        m = True
    if m is nomask or m is None:
        return np.zeros(a.shape, dt)
    if dt.names and getattr(getattr(m, "dtype", None), "names", None) is None:
        result = np.empty(a.shape, dt)
        record = m
        while isinstance(record, list) and record:
            record = record[0]
        if isinstance(record, tuple):
            return np.asarray(m, dt).reshape(a.shape)
        for k in dt.names:
            result[k] = m
        return result
    mask = np.asarray(m, dt)
    if mask.shape != a.shape:
        if mask.size == a.size:
            return mask.reshape(a.shape)
        if mask.size != 1:
            raise MaskError("mask and data have incompatible sizes")
        return np.full(a.shape, mask.item(), dt)
    return mask


class _MaskedFlat:
    """Use the data subclass's flat iterator and index its mask in lockstep."""

    def __init__(self, a):
        self.base = a
        data = a.data
        self.matrix = isinstance(data, np.matrix)
        self.values = np.asarray(data).flat if self.matrix else data.flat
        self.masks = a._mask.flat
        self.index = 0

    def __len__(self):
        return self.base.size

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= len(self):
            raise StopIteration
        x = self[self.index]
        self.index += 1
        return x

    def __getitem__(self, key):
        mask = self.masks[key]
        if not isinstance(mask, np.ndarray) and mask:
            return masked
        value = self.values[key]
        if not isinstance(value, np.ndarray):
            return value
        if self.matrix:
            value = np.asmatrix(value)
        return self.base._wrap(value, mask)

    def __setitem__(self, key, x):
        value, mask = _clean(x)
        if x is not masked:
            self.values[key] = value
        self.masks[key] = mask
        self.base._shrink = False


class MaskedArray(np.ndarray):
    """An array and a boolean validity mask with matching indexing semantics."""

    _wraps_slices = True

    def __new__(cls, *args, **kwargs):
        # Subclasses can attach state immediately after super().__new__.
        if cls.__init__ is not MaskedArray.__init__:
            return object.__new__(cls)
        data = args[0] if args else kwargs.get("data")
        subok = args[4] if len(args) > 4 else kwargs.get("subok", True)
        if cls is MaskedArray and isinstance(data, MaskedArray) and subok:
            cls = type(data)
        obj = object.__new__(cls)
        MaskedArray._initialize(obj, *args, **kwargs)
        return obj

    def __init__(self, *args, **kwargs):
        if "_storage" not in self.__dict__:
            self._initialize(*args, **kwargs)

    @property
    def baseclass(self):
        return self._baseclass

    @property
    def sharedmask(self):
        return self._sharedmask

    @property
    def hardmask(self):
        return self._hardmask

    @hardmask.setter
    def hardmask(self, value):
        self._hardmask = bool(value)

    @property
    def fill_value(self):
        if isinstance(self._fill_value, np.ndarray) and not self._fill_value.ndim:
            return self._fill_value.item()
        return self._fill_value

    @fill_value.setter
    def fill_value(self, value):
        self._fill_value = (
            np.array(value, dtype=object)
            if self.dtype.kind == "O" and not isinstance(value, tuple)
            else value
        )

    @property
    def recordmask(self):
        if not self.dtype.names:
            return self.mask
        result = np.ones(self.shape, bool)
        for name in self.dtype.names:
            result &= self._mask[name]
        return result

    @recordmask.setter
    def recordmask(self, value):
        self.mask = value

    def get_imag(self):
        return self.imag

    def get_real(self):
        return self.real

    def iscontiguous(self):
        return self.flags.c_contiguous

    def product(self, *args, **kw):
        return self.prod(*args, **kw)

    def toflex(self):
        result = np.empty(
            self.shape, [("data", self.dtype), ("mask", self._mask.dtype)]
        )
        result["data"] = self.data
        result["mask"] = self._mask
        return result

    torecords = toflex

    def _initialize(
        self,
        data=None,
        mask=nomask,
        dtype=None,
        copy=False,
        subok=True,
        ndmin=0,
        fill_value=None,
        keep_mask=True,
        hard_mask=None,
        shrink=True,
        order=None,
        **options,
    ):
        source = data
        if (
            isinstance(source, MaskedArray)
            or hasattr(source, "_mask")
            and hasattr(source, "data")
        ):
            data = source.data
            if keep_mask:
                mask = (
                    mask_or(mask, source.mask, shrink=False)
                    if mask is not nomask
                    else source._mask
                )
            if fill_value is None:
                fill_value = source.fill_value
            if hard_mask is None:
                hard_mask = source.hardmask
        elif isinstance(data, list):
            data, embedded = _clean(data)
            if builtins.any(isinstance(v, MaskedArray) for v in _walk(source)):
                mask = mask_or(mask, embedded, shrink=False)
        a = np.array(
            data,
            dtype=dtype,
            copy=True if copy else None,
            ndmin=ndmin,
            order=order or "K",
        )
        self.__dict__.update(a.__dict__)
        self._base = data if isinstance(data, np.ndarray) and not copy else a
        self._baseclass = (
            type(data)
            if subok
            and isinstance(data, np.ndarray)
            and not isinstance(data, MaskedArray)
            else np.ndarray
        )
        self._optinfo = dict(getattr(source, "_optinfo", {}))
        if isinstance(data, np.ndarray) and subok:
            self._optinfo.update(
                {key: v for key, v in vars(data).items() if not key.startswith("_")}
            )
            self.__dict__.update(self._optinfo)
        m = _mask_for(a, mask)
        self._sharedmask = (
            not copy and mask is not nomask and isinstance(mask, np.ndarray)
        )
        self._mask = m.copy() if copy else m
        self._shrink = mask is nomask and shrink
        self.fill_value = default_fill_value(a) if fill_value is None else fill_value
        self.hardmask = bool(hard_mask)

    def __array_finalize__(self, other):
        self._baseclass = getattr(other, "_baseclass", np.ndarray)
        self._optinfo = dict(getattr(other, "_optinfo", {}))
        self.__dict__.update(self._optinfo)
        self._sharedmask = hasattr(other, "_mask")
        m = getattr(other, "_mask", nomask)
        if getattr(m, "shape", None) != self.shape:
            m = nomask
        self._mask = _mask_for(self, m)
        self._shrink = m is nomask
        self.fill_value = getattr(other, "fill_value", default_fill_value(self.dtype))
        self.hardmask = getattr(other, "hardmask", False)

    @property
    def data(self):
        a = np.ndarray._view(self, self.shape, self._strides, self._offset, subok=False)
        if self._baseclass is not np.ndarray:
            a = a.view(self._baseclass)
            a.__dict__.update(self._optinfo)
            if hasattr(self, "info"):
                a.info = self.info
        return a

    # NumPy exposes the unmasked array view through both names.
    _data = data

    @property
    def mask(self):
        if self._shrink and not self.dtype.names and not flatten_mask(self._mask).any():
            return nomask
        return self._mask

    @mask.setter
    def mask(self, x):
        m = _mask_for(self, x)
        self._mask[...] = mask_or(self._mask, m, shrink=False) if self.hardmask else m
        self._shrink = x is nomask

    @property
    def T(self):
        return self.transpose()

    @property
    def real(self):
        return self._wrap(self.data.real, self._mask)

    @property
    def imag(self):
        return self._wrap(self.data.imag, self._mask)

    @property
    def flat(self):
        return _MaskedFlat(self)

    @flat.setter
    def flat(self, values):
        self.flat[:] = values

    def view(self, dtype=None, type=None, fill_value=None):
        if isinstance(dtype, builtins.type) and issubclass(dtype, np.ndarray):
            type, dtype = dtype, None
        cls = type or self.__class__
        data = np.asarray(self).view(dtype)
        if not issubclass(cls, MaskedArray):
            return data.view(cls)
        mask = self._mask
        maskdt = make_mask_descr(data.dtype)
        if mask.dtype != maskdt:
            if mask.dtype.names is None and maskdt.names:
                mask = _mask_for(data, mask)
            else:
                mask = mask.view(maskdt)
        if mask.shape != data.shape:
            mask = mask.reshape(data.shape)
        result = cls(data, mask=mask, hard_mask=self.hardmask, fill_value=fill_value)
        if dtype is None and fill_value is None:
            result.fill_value = self.fill_value
        return result

    def _set_mask(self, mask):
        self.mask = mask

    def _wrap(self, data, mask):
        result = object.__new__(type(self))
        MaskedArray._initialize(
            result, data, mask=mask, fill_value=self.fill_value, hard_mask=self.hardmask
        )
        result._optinfo.update(self._optinfo)
        result.__dict__.update(result._optinfo)
        return result

    def __getitem__(self, key):
        data = self.data[key]
        mask = self._mask[key]
        if not isinstance(mask, np.ndarray):
            if isinstance(mask, (tuple, np.void)):
                return mvoid(data, mask=mask, dtype=self.dtype)
            return masked if mask else data
        if isinstance(key, str):
            return MaskedArray(data, mask=mask, hard_mask=self.hardmask)
        return self._wrap(data, mask)

    def __setitem__(self, key, x):
        if isinstance(key, MaskedArray) and key.dtype.kind == "b":
            key = key.filled(False)
        if x is masked:
            self._mask[key] = True
        else:
            a, m = _clean(x)
            if self.hardmask:
                old = self._mask[key]
                a = np.where(old, self.data[key], a)
                m = mask_or(old, m, shrink=False)
            self.data[key] = a
            self._mask[key] = m
        self._shrink = False

    def __reduce__(self):
        if self is masked:
            return "masked"
        return (
            _restore_masked,
            (type(self), self.data, self._mask, self.hardmask, self.fill_value),
        )

    def __repr__(self):
        name = "array" if self._baseclass is np.ndarray else self._baseclass.__name__
        return (
            "masked_"
            + name
            + "(data="
            + str(self.tolist()).replace("None", str(masked_print_option))
            + ", mask="
            + str(self.mask)
            + ", fill_value="
            + repr(self.fill_value)
            + ")"
        )

    def __str__(self):
        if self is masked:
            return str(masked_print_option)
        shown = np.asarray(self.tolist(), dtype=object)
        if self._baseclass is not np.ndarray:
            shown = shown.view(self._baseclass)
        return str(shown).replace("None", str(masked_print_option))

    def __int__(self):
        if self.size != 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        if is_masked(self):
            raise MaskError("Cannot convert masked element to a Python int.")
        return int(self.item())

    def __float__(self):
        if self.size != 1:
            raise TypeError("Only length-1 arrays can be converted to Python scalars")
        if is_masked(self):
            import warnings

            warnings.warn(
                "Warning: converting a masked element to nan.",
                UserWarning,
                stacklevel=2,
            )
            return float("nan")
        return float(self.item())

    def choose(self, choices, *more, out=None, mode="raise"):
        return choose(self, (choices, *more) if more else choices, out, mode)

    def __bool__(self):
        if self is masked:
            return False
        return bool(self.data)

    def tolist(self, fill_value=None):
        if fill_value is not None:
            return self.filled(fill_value).tolist()

        def pair(v, m):
            if isinstance(m, list):
                return [pair(x, y) for x, y in zip(v, m)]
            if isinstance(m, tuple):
                return tuple(pair(x, y) for x, y in zip(v, m))
            return None if m else v

        return pair(self.data.tolist(), self._mask.tolist())

    def filled(self, fill_value=None):
        if not is_masked(self):
            return self.data
        fill = self.fill_value if fill_value is None else fill_value
        a = self.data.copy()
        if self.dtype.names:

            def fill_fields(data, mask, replacement):
                if data.dtype.names:
                    for j, k in enumerate(data.dtype.names):
                        fill_fields(
                            data[k],
                            mask[k],
                            replacement[j]
                            if isinstance(replacement, tuple)
                            else replacement,
                        )
                else:
                    data[mask] = data.dtype.convert(
                        replacement, casting=fill_value is None
                    )

            fill_fields(a, self._mask, fill)
        else:
            a[self._mask] = self.dtype.convert(fill, casting=fill_value is None)
        return a

    def compressed(self):
        return self.data[~self._mask]

    def harden_mask(self):
        self.hardmask = True
        return self

    def soften_mask(self):
        self.hardmask = False
        return self

    def shrink_mask(self):
        self._shrink = True
        return self

    def unshare_mask(self):
        self._mask = self._mask.copy()
        return self

    def set_fill_value(self, value=None):
        self.fill_value = default_fill_value(self) if value is None else value

    def get_fill_value(self):
        return self.fill_value

    def ids(self):
        return self.data.ctypes.data, self._mask.ctypes.data

    def count(self, axis=None, keepdims=False):
        if issubclass(self._baseclass, np.matrix) and axis is not None:
            keepdims = True
        return (~self._mask).sum(axis=axis, keepdims=keepdims)

    def nonzero(self):
        return self.filled(0).nonzero()

    def astype(self, dtype, *args, **kw):
        return self._wrap(self.data.astype(dtype, *args, **kw), self._mask.copy())

    def __array_ufunc__(self, ufunc, method, *args, **kw):
        if builtins.any(
            hasattr(type(x), "__array_ufunc__") and not isinstance(x, np.ndarray)
            for x in args
        ):
            return NotImplemented
        return _apply(ufunc, method, *args, **kw)


def _restore_masked(cls, data, mask, hardmask, fill):
    return cls(data, mask=mask, hard_mask=hardmask, fill_value=fill)


class mvoid(MaskedArray):
    def __init__(self, data, mask=nomask, dtype=None, **kw):
        if isinstance(mask, tuple):
            mask = np.asarray(mask, make_mask_descr(dtype))
        super().__init__(data, mask=mask, dtype=dtype, **kw)


def _walk(data):
    if isinstance(data, list):
        for v in data:
            yield from _walk(v)
    else:
        yield data


class _MaskedPrintOption:
    def __init__(self):
        self._display = "--"
        self._enabled = True

    def set_display(self, value):
        self._display = value

    def display(self):
        return self._display

    def enable(self, shrink=True):
        self._enabled = shrink

    def enabled(self):
        return self._enabled

    def __str__(self):
        return self._display


masked_print_option = _MaskedPrintOption()
masked_array = MaskedArray


class MaskedConstant(MaskedArray):
    """A missing scalar shared by masked array operations."""


masked = masked_singleton = MaskedConstant(0.0, mask=True)
masked._storage = masked._storage.toreadonly()
masked._mask.setflags(write=False)


def array(
    data,
    dtype=None,
    copy=False,
    order=None,
    mask=nomask,
    fill_value=None,
    keep_mask=True,
    hard_mask=False,
    shrink=True,
    subok=True,
    ndmin=0,
):
    return MaskedArray(
        data,
        mask,
        dtype,
        copy,
        subok,
        ndmin,
        fill_value,
        keep_mask,
        hard_mask,
        shrink,
        order,
    )


def asarray(a, dtype=None, order=None):
    if type(a) is MaskedArray and dtype is None and order is None:
        return a
    return MaskedArray(a, dtype=dtype, order=order, subok=False)


def asanyarray(a, dtype=None, order=None):
    if isinstance(a, MaskedArray) and dtype is None and order is None:
        return a
    return MaskedArray(a, dtype=dtype, order=order)


def filled(a, fill_value=None):
    return a.filled(fill_value) if isMaskedArray(a) else np.asarray(a)


def compressed(x):
    return asarray(x).compressed()


def common_fill_value(a, b):
    x, y = getattr(a, "fill_value", None), getattr(b, "fill_value", None)
    return x if x is not None and x == y else None


def harden_mask(a):
    return asarray(a).harden_mask()


def soften_mask(a):
    return asarray(a).soften_mask()


def set_fill_value(a, fill_value):
    if isMaskedArray(a):
        a.set_fill_value(fill_value)


def ids(a):
    return asarray(a).ids()


def count(a, axis=None, keepdims=False):
    return asarray(a).count(axis, keepdims)


def is_masked(x):
    return isMaskedArray(x) and bool(flatten_mask(x._mask).any())


def masked_where(condition, a, copy=True):
    c = np.asarray(filled(condition, True), bool)
    if c.ndim and c.shape != np.shape(a):
        raise IndexError("inconsistent condition and input shapes")
    return MaskedArray(a, mask=c, copy=copy)


def fix_invalid(a, mask=nomask, copy=True, fill_value=None):
    x = masked_invalid(array(a, mask=mask), copy=copy)
    x.data[~np.isfinite(x.data)] = x.fill_value if fill_value is None else fill_value
    return x


def _result(a, m, out=None):
    if isinstance(out, tuple):
        out = out[0]
    if out is not None:
        out[...] = a
        if isMaskedArray(out):
            out.mask = m
        return out
    a = np.asarray(a)
    if not a.ndim:
        return masked if bool(m) else a[()]
    return MaskedArray(a, mask=m)


def _apply(fn, method, *args, **kw):
    out = kw.pop("out", None)
    name = fn.__name__
    if method == "reduce":
        kw.setdefault("axis", 0)
        return _reduce(
            dict(
                add="sum",
                multiply="prod",
                maximum="max",
                minimum="min",
                fmin="min",
                fmax="max",
                logical_and="all",
                logical_or="any",
            )[name],
            args[0],
            *args[1:],
            out=out,
            **kw,
        )
    if method == "accumulate":
        return _scan(
            "cumsum" if name == "add" else "cumprod", args[0], *args[1:], out=out, **kw
        )
    xs = [getdata(x) if isMaskedArray(x) else x for x in args]
    masks = [getmaskarray(x) for x in args]
    owner = next(
        (v for v in args if isinstance(v, MaskedArray) and v is not masked), None
    )
    if method == "outer":
        if builtins.any(isinstance(v, np.matrix) for v in xs):
            raise TypeError("matrix arguments cannot be used with outer")
        return _apply(
            fn,
            "__call__",
            asanyarray(args[0]).ravel()[:, None],
            asanyarray(args[1]).ravel()[None, :],
            out=out,
            **kw,
        )
    if name == "matmul":
        from .extras import dot

        return dot(*args, out=out)
    mask = masks[0]
    for m in masks[1:]:
        mask = np.logical_or(mask, m)
    with np.errstate(all="ignore"):
        y = getattr(fn, method)(*xs, **kw)
    if name in (
        "log",
        "log10",
        "log2",
        "sqrt",
        "arccosh",
        "arctanh",
        "arcsin",
        "arccos",
        "divide",
        "true_divide",
        "power",
        "tan",
    ):
        mask = np.logical_or(mask, ~np.isfinite(y))
    if name in ("floor_divide", "remainder", "fmod", "mod"):
        mask = np.logical_or(mask, np.asarray(xs[1]) == 0)
    if isinstance(y, tuple):
        return tuple(_result(v, mask) for v in y)
    if owner is not None and out is None and np.ndim(y):
        return owner._wrap(y, mask)
    return _result(y, mask, out)


class _Operation:
    def __init__(self, fn):
        self.f = fn
        self.__name__ = fn.__name__

    def __call__(self, *args, **kw):
        return _apply(self.f, "__call__", *args, **kw)

    def reduce(self, a, axis=np._globals._NoValue, **kw):
        if axis is np._globals._NoValue:
            axis = 0
            if self.f.__name__ in ("minimum", "maximum"):
                axis = None
                if np.ndim(a) > 1:
                    warnings.warn(
                        "The default axis of masked extrema will change to 0",
                        MaskedArrayFutureWarning,
                        stacklevel=2,
                    )
        return _apply(self.f, "reduce", a, axis=axis, **kw)

    def accumulate(self, a, axis=0, **kw):
        return _apply(self.f, "accumulate", a, axis=axis, **kw)

    def outer(self, a, b):
        return _apply(self.f, "outer", a, b)


absolute = _Operation(np.absolute)
add = _Operation(np.add)
arccos = _Operation(np.arccos)
arccosh = _Operation(np.arccosh)
arcsin = _Operation(np.arcsin)
arcsinh = _Operation(np.arcsinh)
arctan = _Operation(np.arctan)
arctan2 = _Operation(np.arctan2)
arctanh = _Operation(np.arctanh)
bitwise_and = _Operation(np.bitwise_and)
bitwise_or = _Operation(np.bitwise_or)
bitwise_xor = _Operation(np.bitwise_xor)
ceil = _Operation(np.ceil)
conjugate = _Operation(np.conjugate)
cos = _Operation(np.cos)
cosh = _Operation(np.cosh)
divide = _Operation(np.divide)
equal = _Operation(np.equal)
exp = _Operation(np.exp)
fabs = _Operation(np.fabs)
floor = _Operation(np.floor)
floor_divide = _Operation(np.floor_divide)
fmod = _Operation(np.fmod)
greater = _Operation(np.greater)
greater_equal = _Operation(np.greater_equal)
hypot = _Operation(np.hypot)
left_shift = _Operation(np.left_shift)
less = _Operation(np.less)
less_equal = _Operation(np.less_equal)
log = _Operation(np.log)
log10 = _Operation(np.log10)
log2 = _Operation(np.log2)
logical_and = _Operation(np.logical_and)
logical_not = _Operation(np.logical_not)
logical_or = _Operation(np.logical_or)
logical_xor = _Operation(np.logical_xor)
maximum = _Operation(np.maximum)
minimum = _Operation(np.minimum)
mod = _Operation(np.mod)
multiply = _Operation(np.multiply)
negative = _Operation(np.negative)
not_equal = _Operation(np.not_equal)
power = _Operation(np.power)
remainder = _Operation(np.remainder)
right_shift = _Operation(np.right_shift)
sin = _Operation(np.sin)
sinh = _Operation(np.sinh)
sqrt = _Operation(np.sqrt)
subtract = _Operation(np.subtract)
tan = _Operation(np.tan)
tanh = _Operation(np.tanh)
true_divide = _Operation(np.true_divide)
abs = absolute


def _reduce(name, a, axis=None, dtype=None, out=None, keepdims=False, **kw):
    x = asanyarray(a)
    if issubclass(x._baseclass, np.matrix) and axis is not None:
        keepdims = True
    valid = ~x._mask
    if "where" in kw:
        valid = valid & kw.pop("where")
    if name in ("sum", "prod", "std", "var", "mean") and dtype is not None:
        kw["dtype"] = dtype
    n = valid.sum(axis=axis, keepdims=keepdims)
    if name in ("min", "max", "argmin", "argmax"):
        fill = kw.pop("fill_value", None)
        if fill is None:
            fill = (minimum_fill_value if "min" in name else maximum_fill_value)(
                x.dtype
            )
        y = getattr(np, name)(x.filled(fill), axis=axis, keepdims=keepdims, **kw)
        if name.startswith("arg"):
            return y
    else:
        with np.errstate(all="ignore"):
            if name in ("mean", "std", "var"):
                from .._reductions import _stats, _ddof

                # Invalid groups have a mask bit, so the ordinary empty-slice
                # diagnostic does not apply to these reductions.
                kw["ddof"] = _ddof(kw.get("ddof", 0), kw.get("correction"))
                y = _stats(
                    x.data,
                    axis,
                    dtype,
                    None,
                    keepdims,
                    valid,
                    name,
                    ddof=kw["ddof"],
                    center=kw.get("mean"),
                    warn_empty=False,
                )
            else:
                y = getattr(np, name)(
                    x.data, axis=axis, keepdims=keepdims, where=valid, **kw
                )
    invalid = n <= kw.get("ddof", 0)
    if name in ("var", "std") and out is not None and np.ndim(y) == 0 and invalid:
        y = 0
    return _result(y, invalid, out)


def _reducer(name):
    def reduce(a, axis=None, dtype=None, out=None, keepdims=False, **kw):
        return _reduce(name, a, axis, dtype, out, keepdims, **kw)

    return reduce


max = _reducer("max")
MaskedArray.max = max
min = _reducer("min")
MaskedArray.min = min
argmax = _reducer("argmax")
MaskedArray.argmax = argmax
argmin = _reducer("argmin")
MaskedArray.argmin = argmin
sum = _reducer("sum")
MaskedArray.sum = sum
prod = _reducer("prod")
MaskedArray.prod = prod
mean = _reducer("mean")
MaskedArray.mean = mean
std = _reducer("std")
MaskedArray.std = std
var = _reducer("var")
MaskedArray.var = var
all = _reducer("all")
MaskedArray.all = all
any = _reducer("any")
MaskedArray.any = any
amax = max
amin = min
product = prod
alltrue = all
sometrue = any


def ptp(a, axis=None, out=None, keepdims=False):
    v = max(a, axis=axis, keepdims=keepdims) - min(a, axis=axis, keepdims=keepdims)
    return _result(getdata(v), getmaskarray(v), out)


def anomalies(a, axis=None):
    x = asarray(a)
    return x - x.mean(axis=axis, keepdims=True)


anom = anomalies


def _scan(name, a, axis=None, dtype=None, out=None):
    x = asarray(a)
    y = getattr(np, name)(
        x.filled(0 if name == "cumsum" else 1), axis=axis, dtype=dtype
    )
    return _result(y, x._mask.ravel() if axis is None else x._mask, out)


def cumsum(a, axis=None, dtype=None, out=None):
    return _scan("cumsum", a, axis, dtype, out)


def cumprod(a, axis=None, dtype=None, out=None):
    return _scan("cumprod", a, axis, dtype, out)


# numpy/ma/core.py
def getmaskarray(arr):
    """Return the mask of a masked array, or full boolean array of False."""
    mask = getmask(arr)
    if mask is nomask:
        mask = make_mask_none(np.shape(arr), getattr(arr, "dtype", None))
    return mask


def make_mask_none(newshape, dtype=None):
    """Return a boolean mask of the given shape, filled with False."""
    if dtype is None:
        result = np.zeros(newshape, dtype=MaskType)
    else:
        result = np.zeros(newshape, dtype=make_mask_descr(dtype))
    return result


def masked_greater(x, value, copy=True):
    """Mask an array where greater than a given value."""
    return masked_where(greater(x, value), x, copy=copy)


def masked_greater_equal(x, value, copy=True):
    """Mask an array where greater than or equal to a given value."""
    return masked_where(greater_equal(x, value), x, copy=copy)


def masked_less(x, value, copy=True):
    """Mask an array where less than a given value."""
    return masked_where(less(x, value), x, copy=copy)


def masked_less_equal(x, value, copy=True):
    """Mask an array where less than or equal to a given value."""
    return masked_where(less_equal(x, value), x, copy=copy)


def masked_not_equal(x, value, copy=True):
    """Mask an array where *not* equal to a given value."""
    return masked_where(not_equal(x, value), x, copy=copy)


def masked_equal(x, value, copy=True):
    """Mask an array where equal to a given value."""
    output = masked_where(equal(x, value), x, copy=copy)
    output.fill_value = value
    return output


def masked_inside(x, v1, v2, copy=True):
    """Mask an array inside a given interval."""
    if v2 < v1:
        v1, v2 = (v2, v1)
    xf = filled(x)
    condition = (xf >= v1) & (xf <= v2)
    return masked_where(condition, x, copy=copy)


def masked_outside(x, v1, v2, copy=True):
    """Mask an array outside a given interval."""
    if v2 < v1:
        v1, v2 = (v2, v1)
    xf = filled(x)
    condition = (xf < v1) | (xf > v2)
    return masked_where(condition, x, copy=copy)


def masked_invalid(a, copy=True):
    """Mask an array where invalid values occur (NaNs or infs)."""
    a = np.array(a, copy=None, subok=True)
    res = masked_where(~np.isfinite(a), a, copy=copy)
    if res._mask is nomask:
        res._mask = make_mask_none(res.shape, res.dtype)
    return res


def masked_object(x, value, copy=True, shrink=True):
    """Mask the array `x` where the data are exactly equal to value."""
    if isMaskedArray(x):
        condition = umath.equal(x.data, value)
        mask = x._mask
    else:
        condition = umath.equal(np.asarray(x), value)
        mask = nomask
    mask = mask_or(mask, make_mask(condition, shrink=shrink))
    return masked_array(x, mask=mask, copy=copy, fill_value=value)


def masked_values(x, value, rtol=1e-05, atol=1e-08, copy=True, shrink=True):
    """Mask using floating point equality."""
    xnew = filled(x, value)
    if np.issubdtype(xnew.dtype, np.floating):
        mask = np.isclose(xnew, value, atol=atol, rtol=rtol)
    else:
        mask = umath.equal(xnew, value)
    ret = masked_array(xnew, mask=mask, copy=copy, fill_value=value)
    if shrink:
        ret.shrink_mask()
    return ret


def _create(name):
    def create(*args, **kw):
        return MaskedArray(getattr(np, name)(*args, **kw))

    return create


arange = _create("arange")
empty = _create("empty")
empty_like = _create("empty_like")
frombuffer = _create("frombuffer")
fromfunction = _create("fromfunction")
identity = _create("identity")
indices = _create("indices")
ones = _create("ones")
ones_like = _create("ones_like")
zeros = _create("zeros")
zeros_like = _create("zeros_like")
ndim = np.ndim
shape = np.shape
size = np.size


def fromflex(fxarray, **kw):
    return MaskedArray(fxarray["data"], mask=fxarray["mask"], **kw)


def _view_function(name):
    def fn(a, *args, **kw):
        x = asarray(a)
        op = getattr(np, name)
        return x._wrap(op(x.data, *args, **kw), op(x._mask, *args, **kw))

    return fn


copy = _view_function("copy")
diag = _view_function("diag")
diagonal = _view_function("diagonal")
expand_dims = _view_function("expand_dims")
ravel = _view_function("ravel")
repeat = _view_function("repeat")
reshape = _view_function("reshape")
resize = _view_function("resize")
squeeze = _view_function("squeeze")
swapaxes = _view_function("swapaxes")
take = _view_function("take")
transpose = _view_function("transpose")


def _method(name):
    def fn(self, *args, **kw):
        return self._wrap(
            getattr(self.data, name)(*args, **kw),
            getattr(self._mask, name)(*args, **kw),
        )

    return fn


for _name in (
    "copy flatten ravel reshape squeeze swapaxes transpose take repeat diagonal".split()
):
    setattr(MaskedArray, _name, _method(_name))


def _map(name):
    def op(a, *args, **kw):
        out = kw.pop("out", None)
        return _result(getattr(np, name)(getdata(a), *args, **kw), getmaskarray(a), out)

    return op


angle = _map("angle")
around = round = round_ = _map("round")
clip = _map("clip")


def concatenate(arrays, axis=0, **kw):
    return MaskedArray(
        np.concatenate([getdata(a) for a in arrays], axis, **kw),
        mask=np.concatenate([getmaskarray(a) for a in arrays], axis),
    )


def append(a, b, axis=None):
    return concatenate([a, b], axis=axis)


def compress(condition, a, axis=None, out=None):
    condition = filled(condition, False)
    return _result(
        np.compress(condition, getdata(a), axis=axis),
        np.compress(condition, getmaskarray(a), axis=axis),
        out,
    )


def nonzero(a):
    return asarray(a).nonzero()


def choose(indices, choices, out=None, mode="raise"):
    ix = filled(indices, 0)
    return _result(
        np.choose(ix, [getdata(a) for a in choices], mode=mode),
        np.choose(ix, [getmaskarray(a) for a in choices], mode=mode)
        | getmaskarray(indices),
        out,
    )


def where(condition, x=None, y=None):
    c = filled(condition, False)
    if x is None and y is None:
        return np.where(c)
    left, right = getdata(x), getdata(y)
    if x is masked:
        left = np.zeros((), right.dtype)
    if y is masked:
        right = np.zeros((), left.dtype)
    a = np.where(c, left, right)
    m = np.where(c, getmaskarray(x), getmaskarray(y)) | getmaskarray(condition)
    return _result(a, make_mask(m))


def put(a, indices, values, mode="raise"):
    np.put(getdata(a), indices, getdata(values), mode)
    if isMaskedArray(a):
        np.put(a._mask, indices, getmaskarray(values), mode)


def putmask(a, mask, values):
    np.putmask(getdata(a), mask, getdata(values))
    if isMaskedArray(a):
        np.putmask(a._mask, mask, getmaskarray(values))


def argsort(
    a,
    axis=np._globals._NoValue,
    kind=None,
    order=None,
    endwith=True,
    fill_value=None,
    *,
    stable=None,
):
    if axis is np._globals._NoValue:
        axis = None
        if np.ndim(a) > 1:
            warnings.warn(
                "The default axis of masked argsort will change to -1",
                MaskedArrayFutureWarning,
                stacklevel=2,
            )
    if fill_value is None:
        fill_value = (minimum_fill_value if endwith else maximum_fill_value)(a)
    return np.argsort(
        filled(a, fill_value), axis=axis, kind=kind, order=order, stable=stable
    )


def sort(
    a, axis=-1, kind=None, order=None, endwith=True, fill_value=None, *, stable=None
):
    ix = argsort(a, axis, kind, order, endwith, fill_value, stable=stable)
    return MaskedArray(
        np.take_along_axis(getdata(a), ix, axis),
        mask=np.take_along_axis(getmaskarray(a), ix, axis),
    )


def _sort_inplace(a, *args, **kw):
    a[...] = sort(a, *args, **kw)


MaskedArray.sort = _sort_inplace


def trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None):
    return diagonal(a, offset, axis1, axis2).sum(axis=-1, dtype=dtype, out=out)


def diff(a, n=1, axis=-1, prepend=np._globals._NoValue, append=np._globals._NoValue):
    opts = {
        k: v
        for k, v in (("prepend", prepend), ("append", append))
        if v is not np._globals._NoValue
    }
    x = asarray(a)
    if opts:
        d = np.diff(x.data, 0, axis=axis)
        for k, v in opts.items():
            y = asarray(v)
            if not y.ndim:
                sh = list(d.shape)
                sh[axis] = 1
                y = MaskedArray(np.full(sh, y.data.item()), mask=bool(y._mask))
            x = concatenate([x, y] if k == "append" else [y, x], axis)
    axis = np.lib.array_utils.normalize_axis_index(axis, x.ndim)
    if n < 0:
        raise ValueError("negative difference order")
    prefix = (slice(None),) * axis
    for _ in range(n):
        x = x[prefix + (slice(1, None),)] - x[prefix + (slice(None, -1),)]
    return x


def _signal(op, a, v, mode, propagate_mask):
    data = op(filled(a, 0), filled(v, 0), mode)
    masks = [getmaskarray(x).astype(int) for x in (a, v)]
    total = op(np.ones_like(masks[0]), np.ones_like(masks[1]), mode)
    valid = op(1 - masks[0], 1 - masks[1], mode)
    return MaskedArray(data, mask=valid < total if propagate_mask else valid == 0)


def convolve(a, v, mode="full", propagate_mask=True):
    return _signal(np.convolve, a, v, mode, propagate_mask)


def correlate(a, v, mode="valid", propagate_mask=True):
    return _signal(np.correlate, a, v, mode, propagate_mask)


def inner(a, b):
    return np.inner(filled(a, 0), filled(b, 0))


innerproduct = inner


def outer(a, b):
    return MaskedArray(
        np.outer(getdata(a), getdata(b)),
        mask=getmaskarray(a).ravel()[:, None] | getmaskarray(b).ravel(),
    )


outerproduct = outer


def allequal(a, b, fill_value=True):
    return bool(np.all(filled(equal(a, b), fill_value)))


def allclose(a, b, masked_equal=True, rtol=1.0e-5, atol=1.0e-8):
    ok = np.isclose(getdata(a), getdata(b), rtol=rtol, atol=atol)
    return bool(np.all(np.where(getmaskarray(a) | getmaskarray(b), masked_equal, ok)))


for _name in "cumsum cumprod ptp anomalies anom argsort trace put clip round".split():
    setattr(MaskedArray, _name, globals()[_name])

__all__ = [
    "MAError",
    "MaskError",
    "MaskType",
    "MaskedArray",
    "abs",
    "absolute",
    "add",
    "all",
    "allclose",
    "allequal",
    "alltrue",
    "amax",
    "amin",
    "angle",
    "anom",
    "anomalies",
    "any",
    "append",
    "arange",
    "arccos",
    "arccosh",
    "arcsin",
    "arcsinh",
    "arctan",
    "arctan2",
    "arctanh",
    "argmax",
    "argmin",
    "argsort",
    "around",
    "array",
    "asanyarray",
    "asarray",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bool_",
    "ceil",
    "choose",
    "clip",
    "common_fill_value",
    "compress",
    "compressed",
    "concatenate",
    "conjugate",
    "convolve",
    "copy",
    "correlate",
    "cos",
    "cosh",
    "count",
    "cumprod",
    "cumsum",
    "default_fill_value",
    "diag",
    "diagonal",
    "diff",
    "divide",
    "empty",
    "empty_like",
    "equal",
    "exp",
    "expand_dims",
    "fabs",
    "filled",
    "fix_invalid",
    "flatten_mask",
    "flatten_structured_array",
    "floor",
    "floor_divide",
    "fmod",
    "frombuffer",
    "fromflex",
    "fromfunction",
    "getdata",
    "getmask",
    "getmaskarray",
    "greater",
    "greater_equal",
    "harden_mask",
    "hypot",
    "identity",
    "ids",
    "indices",
    "inner",
    "innerproduct",
    "isMA",
    "isMaskedArray",
    "is_mask",
    "is_masked",
    "isarray",
    "left_shift",
    "less",
    "less_equal",
    "log",
    "log10",
    "log2",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "make_mask",
    "make_mask_descr",
    "make_mask_none",
    "mask_or",
    "masked",
    "masked_array",
    "masked_equal",
    "masked_greater",
    "masked_greater_equal",
    "masked_inside",
    "masked_invalid",
    "masked_less",
    "masked_less_equal",
    "masked_not_equal",
    "masked_object",
    "masked_outside",
    "masked_print_option",
    "masked_singleton",
    "masked_values",
    "masked_where",
    "max",
    "maximum",
    "maximum_fill_value",
    "mean",
    "min",
    "minimum",
    "minimum_fill_value",
    "mod",
    "multiply",
    "mvoid",
    "ndim",
    "negative",
    "nomask",
    "nonzero",
    "not_equal",
    "ones",
    "ones_like",
    "outer",
    "outerproduct",
    "power",
    "prod",
    "product",
    "ptp",
    "put",
    "putmask",
    "ravel",
    "remainder",
    "repeat",
    "reshape",
    "resize",
    "right_shift",
    "round",
    "round_",
    "set_fill_value",
    "shape",
    "sin",
    "sinh",
    "size",
    "soften_mask",
    "sometrue",
    "sort",
    "sqrt",
    "squeeze",
    "std",
    "subtract",
    "sum",
    "swapaxes",
    "take",
    "tan",
    "tanh",
    "trace",
    "transpose",
    "true_divide",
    "var",
    "where",
    "zeros",
    "zeros_like",
]
