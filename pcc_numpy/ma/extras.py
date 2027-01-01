# Adapted from NumPy 2.4.4. See licenses/NUMPY-MA.txt.
# Copyright (c) 2006, University of Georgia and Pierre G.F. Gerard-Marchant. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


from .._array import ndarray


# numpy/ma/extras.py
def issequence(seq):
    """Is seq a sequence (ndarray, list or tuple)?"""
    return isinstance(seq, (ndarray, tuple, list))


def flatten_inplace(seq):
    """Flatten a sequence in place."""
    k = 0
    while k != len(seq):
        while isinstance(seq[k], (tuple, list, ndarray)):
            seq[k : (k + 1)] = seq[k]
            if k == len(seq):
                return seq
        k += 1
    return seq


import sys
import itertools
import warnings
from functools import wraps
from .._globals import _NoValue
from . import core as ma
from .core import getmask, getmaskarray, nomask, asarray, masked, MaskedArray

np = sys.modules[__package__.rpartition(".")[0]]


def masked_all(shape, dtype=float):
    return MaskedArray(np.empty(shape, dtype), mask=True)


def masked_all_like(arr):
    return masked_all(arr.shape, arr.dtype)


def count_masked(arr, axis=None, keepdims=False):
    return getmaskarray(arr).sum(axis=axis, keepdims=keepdims)


def _join(name):
    @wraps(getattr(np, name), assigned=("__name__", "__qualname__", "__doc__"))
    def join(tup, *args, **kw):
        op = getattr(np, name)
        return MaskedArray(
            op([ma.getdata(a) for a in tup], *args, **kw),
            mask=op([getmaskarray(a) for a in tup], *args, **kw),
        )

    return join


column_stack = _join("column_stack")
dstack = _join("dstack")
hstack = _join("hstack")
row_stack = _join("row_stack")
stack = _join("stack")
vstack = _join("vstack")


def _atleast(name):
    @wraps(getattr(np, name), assigned=("__name__", "__qualname__", "__doc__"))
    def expand(*args):
        vals = [ma._view_function(name)(a) for a in args]
        return vals[0] if len(vals) == 1 else tuple(vals)

    return expand


atleast_1d = _atleast("atleast_1d")
atleast_2d = _atleast("atleast_2d")
atleast_3d = _atleast("atleast_3d")


@wraps(np.diagflat, assigned=("__name__", "__qualname__", "__doc__"))
def diagflat(v, k=0):
    return ma._view_function("diagflat")(v, k)


def hsplit(ary, indices_or_sections):
    vals = np.hsplit(ma.getdata(ary), indices_or_sections)
    flags = np.hsplit(getmaskarray(ary), indices_or_sections)
    return [MaskedArray(v, mask=m) for v, m in zip(vals, flags)]


def average(a, axis=None, weights=None, returned=False, *, keepdims=False):
    x = asarray(a)
    if weights is None:
        w = np.ones(x.shape)
    else:
        w = ma.filled(weights, 0)
        if w.shape != x.shape:
            if axis is None:
                raise TypeError(
                    "Axis must be specified when shapes of a and weights differ."
                )
            axes = np.lib.array_utils.normalize_axis_tuple(axis, x.ndim)
            if w.shape != tuple(x.shape[k] for k in axes):
                raise ValueError(
                    "Shape of weights must be consistent with shape of a along specified axis."
                )
            w = w.transpose(tuple(sorted(range(len(axes)), key=axes.__getitem__)))
            w = w.reshape(tuple(n if i in axes else 1 for i, n in enumerate(x.shape)))
    w = np.where(x._mask, 0.0, w)
    total = w.sum(axis=axis, keepdims=keepdims)
    with np.errstate(all="ignore"):
        result = ma._result(
            np.divide((w * x.filled(0)).sum(axis=axis, keepdims=keepdims), total),
            (total == 0) | ~np.isfinite(total),
        )
    return (result, total) if returned else result


def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    x = asarray(a)
    _axes(x, axis)
    if not ma.is_masked(x):
        y = np.median(x.data, axis=axis, keepdims=keepdims)
        return ma._result(y, False, out)
    from .._reductions import _median

    # The mask describes empty slices. Leave other warnings visible.
    y = _median(
        np.where(x._mask, np.nan, x.data), axis, None, keepdims, True, warn_empty=False
    )
    if x.dtype.kind in "fc":
        has_nan = (np.isnan(x.data) & ~x._mask).any(axis=axis, keepdims=keepdims)
        y = np.where(has_nan, np.nan, y)
    return ma._result(y, x._mask.all(axis=axis, keepdims=keepdims), out)


def dot(a, b, strict=False, out=None):
    val = np.dot(ma.filled(a, 0), ma.filled(b, 0))
    valid = np.dot((~getmaskarray(a)).astype(int), (~getmaskarray(b)).astype(int))
    flag = valid == 0
    if strict:
        flag = valid < np.dot(np.ones(np.shape(a), int), np.ones(np.shape(b), int))
    return ma._result(val, flag, out)


MaskedArray.dot = dot


def _axes(a, axis):
    return (
        range(a.ndim)
        if axis is None
        else np.lib.array_utils.normalize_axis_tuple(axis, a.ndim)
    )


def compress_nd(x, axis=None):
    x = asarray(x)
    result = x.data
    for k in _axes(x, axis):
        keep = ~x._mask.any(axis=tuple(i for i in range(x.ndim) if i != k))
        result = np.compress(keep, result, axis=k)
    return result


def mask_rowcols(a, axis=None):
    x = asarray(a)
    if x.ndim != 2:
        raise NotImplementedError("only two-dimensional arrays are supported")
    mask = x._mask.copy()
    for k in _axes(x, axis):
        mask |= x._mask.any(axis=1 - k, keepdims=True)
    return MaskedArray(x.data, mask=mask)


def mask_rows(a, axis=_NoValue):

    if axis is not _NoValue:
        # remove the axis argument when this deprecation expires
        # NumPy 1.18.0, 2019-11-28
        warnings.warn(
            "The axis argument has always been ignored, in future passing it "
            "will raise TypeError",
            DeprecationWarning,
            stacklevel=2,
        )
    return mask_rowcols(a, 0)


def mask_cols(a, axis=_NoValue):

    if axis is not _NoValue:
        # remove the axis argument when this deprecation expires
        # NumPy 1.18.0, 2019-11-28
        warnings.warn(
            "The axis argument has always been ignored, in future passing it "
            "will raise TypeError",
            DeprecationWarning,
            stacklevel=2,
        )
    return mask_rowcols(a, 1)


def compress_rowcols(x, axis=None):
    return compress_nd(x, axis)


def compress_rows(a):
    return compress_nd(a, 0)


def compress_cols(a):
    return compress_nd(a, 1)


def apply_along_axis(func1d, axis, arr, *args, **kwargs):
    x = asarray(arr)
    k = np.lib.array_utils.normalize_axis_index(axis, x.ndim)

    def call(index):
        return func1d(x[index[:k] + (slice(None),) + index[k:]], *args, **kwargs)

    outer = x.shape[:k] + x.shape[k + 1 :]
    vals = [asarray(call(i)) for i in np.ndindex(outer)]
    if not vals:
        raise ValueError("empty iteration dimensions")
    v = stack(vals).reshape(outer + vals[0].shape)
    p = tuple(range(k)) + tuple(range(len(outer), v.ndim)) + tuple(range(k, len(outer)))
    return v.transpose(p)


def apply_over_axes(func, a, axes):
    x = asarray(a)
    for axis in _axes(x, axes):
        y = asarray(func(x, axis))
        if y.ndim == x.ndim - 1:
            y = ma.expand_dims(y, axis)
        if y.ndim != x.ndim:
            raise ValueError("invalid number of dimensions")
        x = y
    return x


def ndenumerate(a, compressed=True):
    x = asarray(a)
    for key in np.ndindex(x.shape):
        val = x[key]
        if val is not masked or not compressed:
            yield key, val


def notmasked_edges(a, axis=None):

    a = asarray(a)
    if axis is None or a.ndim == 1:
        return flatnotmasked_edges(a)
    m = getmaskarray(a)
    idx = ma.array(np.indices(a.shape), mask=np.asarray([m] * a.ndim))
    return [
        tuple(idx[i].min(axis).compressed() for i in range(a.ndim)),
        tuple(idx[i].max(axis).compressed() for i in range(a.ndim)),
    ]


def flatnotmasked_contiguous(a):

    m = getmask(a)
    if m is nomask:
        return [slice(0, a.size)]
    i = 0
    result = []
    for k, g in itertools.groupby(m.ravel()):
        n = len(list(g))
        if not k:
            result.append(slice(i, i + n))
        i += n
    return result


def notmasked_contiguous(a, axis=None):
    # noqa: E501
    a = asarray(a)
    nd = a.ndim
    if nd > 2:
        raise NotImplementedError("Currently limited to at most 2D array.")
    if axis is None or nd == 1:
        return flatnotmasked_contiguous(a)
    #
    result = []
    #
    other = (axis + 1) % 2
    idx = [0, 0]
    idx[axis] = slice(None, None)
    #
    for i in range(a.shape[other]):
        idx[other] = i
        result.append(flatnotmasked_contiguous(a[tuple(idx)]))
    return result


def _pair_stats(x, y, rowvar, allow_masked, ddof, correlation):
    a = atleast_2d(x)
    if not rowvar and a.shape[0] != 1:
        a = a.T
    if y is not None:
        b = atleast_2d(y)
        if not rowvar and b.shape[0] != 1:
            b = b.T
        if a.shape == b.shape:
            common_mask = a._mask | b._mask
            a = MaskedArray(a.data, mask=common_mask)
            b = MaskedArray(b.data, mask=common_mask)
        a = vstack([a, b])
    if not allow_masked and ma.is_masked(a):
        raise ValueError("masked data are not allowed")
    n = len(a)
    out = masked_all((n, n), np.result_type(a, float))
    for i in range(n):
        for j in range(n):
            valid = ~(a._mask[i] | a._mask[j])
            if valid.sum() > ddof:
                fn = np.corrcoef if correlation else np.cov
                opts = {} if correlation else {"ddof": ddof}
                out[i, j] = fn(a.data[i, valid], a.data[j, valid], **opts)[0, 1]
    return out.squeeze()


def _covhelper(x, y=None, rowvar=True, allow_masked=True):
    """
    Private function for the computation of covariance and correlation
    coefficients.

    """
    x = ma.array(x, ndmin=2, copy=True, dtype=float)
    xmask = ma.getmaskarray(x)
    # Quick exit if we can't process masked data
    if not allow_masked and xmask.any():
        raise ValueError("Cannot process masked data.")
    #
    if x.shape[0] == 1:
        rowvar = True
    # Make sure that rowvar is either 0 or 1
    rowvar = int(bool(rowvar))
    axis = 1 - rowvar
    if rowvar:
        tup = (slice(None), None)
    else:
        tup = (None, slice(None))
    #
    if y is None:
        # Check if we can guarantee that the integers in the (N - ddof)
        # normalisation can be accurately represented with single-precision
        # before computing the dot product.
        if x.shape[0] > 2**24 or x.shape[1] > 2**24:
            xnm_dtype = np.float64
        else:
            xnm_dtype = np.float32
        xnotmask = np.logical_not(xmask).astype(xnm_dtype)
    else:
        y = ma.array(y, copy=False, ndmin=2, dtype=float)
        ymask = ma.getmaskarray(y)
        if not allow_masked and ymask.any():
            raise ValueError("Cannot process masked data.")
        if xmask.any() or ymask.any():
            if y.shape == x.shape:
                # Define some common mask
                common_mask = np.logical_or(xmask, ymask)
                if common_mask is not nomask:
                    xmask = x._mask = y._mask = ymask = common_mask
                    x._sharedmask = False
                    y._sharedmask = False
        x = ma.concatenate((x, y), axis)
        # Check if we can guarantee that the integers in the (N - ddof)
        # normalisation can be accurately represented with single-precision
        # before computing the dot product.
        if x.shape[0] > 2**24 or x.shape[1] > 2**24:
            xnm_dtype = np.float64
        else:
            xnm_dtype = np.float32
        xnotmask = np.logical_not(np.concatenate((xmask, ymask), axis)).astype(
            xnm_dtype
        )
    x -= x.mean(axis=rowvar)[tup]
    return (x, xnotmask, rowvar)


def cov(x, y=None, rowvar=True, bias=False, allow_masked=True, ddof=None):
    return _pair_stats(
        x,
        y,
        rowvar,
        allow_masked,
        ddof if ddof is not None else 0 if bias else 1,
        False,
    )


def corrcoef(x, y=None, rowvar=True, allow_masked=True):
    return _pair_stats(x, y, rowvar, allow_masked, 1, True)


def unique(
    ar, return_index=False, return_inverse=False, return_counts=False, axis=None
):
    x = asarray(ar)
    raw = np.unique(
        x.filled(ma.minimum_fill_value(x)),
        return_index=True,
        return_inverse=return_inverse,
        return_counts=return_counts,
        axis=axis,
    )
    first = x.ravel()[raw[1]] if axis is None else ma.take(x, raw[1], axis=axis)
    results = (first,) + raw[1 if return_index else 2 :]
    return results[0] if len(results) == 1 else results


def isin(element, test_elements, assume_unique=False, invert=False, *, kind=None):
    a = asarray(element)
    return MaskedArray(
        np.isin(
            a.data,
            ma.compressed(test_elements),
            assume_unique=assume_unique,
            invert=invert,
            kind=kind,
        ),
        mask=a._mask,
    )


def in1d(ar1, ar2, assume_unique=False, invert=False):
    return isin(asarray(ar1).ravel(), ar2, assume_unique, invert)


def _set_op(name):
    def op(a, b, *args, **kw):
        vals = getattr(np, name)(ma.compressed(a), ma.compressed(b), *args, **kw)
        ma1, ma2 = ma.is_masked(a), ma.is_masked(b)
        append = {
            "union1d": ma1 or ma2,
            "intersect1d": ma1 and ma2,
            "setdiff1d": ma1 and not ma2,
            "setxor1d": ma1 != ma2,
        }[name]
        if isinstance(vals, tuple):
            return (asarray(vals[0]), *vals[1:])
        return ma.append(vals, masked) if append else asarray(vals)

    return op


union1d = _set_op("union1d")
intersect1d = _set_op("intersect1d")
setxor1d = _set_op("setxor1d")
setdiff1d = _set_op("setdiff1d")


def ediff1d(arr, to_end=None, to_begin=None):
    a = asarray(arr).ravel()
    parts = [a[1:] - a[:-1]]
    if to_begin is not None:
        parts.insert(0, to_begin)
    if to_end is not None:
        parts.append(to_end)
    return ma.concatenate(parts, axis=None)


def vander(x, n=None):
    y = np.vander(ma.filled(x, 0), n)
    y[getmaskarray(x)] = 0
    return y


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    invalid = getmaskarray(x) | getmaskarray(y).reshape(len(y), -1).any(axis=1)
    if w is not None:
        invalid |= getmaskarray(w)
        w = ma.getdata(w)[~invalid]
    return np.polyfit(
        ma.getdata(x)[~invalid], ma.getdata(y)[~invalid], deg, rcond, full, w, cov
    )


class _MaskedConcatenator:
    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        if isinstance(keys[0], str):
            if len(keys) == 1:
                raise ma.MAError("matrix construction from a string is unavailable")
            raw = [ma.getdata(x) for x in keys[1:]]
            masks = [ma.getmaskarray(x) for x in keys[1:]]
            return ma.array(np.r_[(keys[0], *raw)], mask=np.r_[(keys[0], *masks)])
        return ma.concatenate(
            [np.r_[v] if isinstance(v, slice) else atleast_1d(v) for v in keys]
        )


mr_ = _MaskedConcatenator()


# numpy/ma/extras.py
def _ezclump(mask):
    """Finds the clumps (groups of data with the same values) for a 1D bool array."""
    if mask.ndim > 1:
        mask = mask.ravel()
    idx = (mask[1:] ^ mask[:-1]).nonzero()
    idx = idx[0] + 1
    if mask[0]:
        if len(idx) == 0:
            return [slice(0, mask.size)]
        r = [slice(0, idx[0])]
        r.extend((slice(left, right) for left, right in zip(idx[1:-1:2], idx[2::2])))
    else:
        if len(idx) == 0:
            return []
        r = [slice(left, right) for left, right in zip(idx[:-1:2], idx[1::2])]
    if mask[-1]:
        r.append(slice(idx[-1], mask.size))
    return r


def clump_masked(a):
    """Returns a list of slices corresponding to the masked clumps of a 1-D array."""
    mask = ma.getmask(a)
    if mask is nomask:
        return []
    return _ezclump(mask)


def clump_unmasked(a):
    """Return list of slices corresponding to the unmasked clumps of a 1-D array."""
    mask = getattr(a, "_mask", nomask)
    if mask is nomask:
        return [slice(0, a.size)]
    return _ezclump(~mask)


def flatnotmasked_edges(a):
    """Find the indices of the first and last unmasked values."""
    m = getmask(a)
    if m is nomask or not np.any(m):
        return np.array([0, a.size - 1])
    unmasked = np.flatnonzero(~m)
    if len(unmasked) > 0:
        return unmasked[[0, -1]]
    else:
        return None


__all__ = [
    "apply_along_axis",
    "apply_over_axes",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "average",
    "clump_masked",
    "clump_unmasked",
    "column_stack",
    "compress_cols",
    "compress_nd",
    "compress_rowcols",
    "compress_rows",
    "corrcoef",
    "count_masked",
    "cov",
    "diagflat",
    "dot",
    "dstack",
    "ediff1d",
    "flatnotmasked_contiguous",
    "flatnotmasked_edges",
    "hsplit",
    "hstack",
    "in1d",
    "intersect1d",
    "isin",
    "mask_cols",
    "mask_rowcols",
    "mask_rows",
    "masked_all",
    "masked_all_like",
    "median",
    "mr_",
    "ndenumerate",
    "notmasked_contiguous",
    "notmasked_edges",
    "polyfit",
    "row_stack",
    "setdiff1d",
    "setxor1d",
    "stack",
    "union1d",
    "unique",
    "vander",
    "vstack",
]
