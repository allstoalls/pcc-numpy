# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import operator
import sys
import warnings
from ._array import array, asarray, ndarray
from ._layout import c_strides
from ._ops import sqrt, add, floor, minimum
from ._join import concatenate
from ._selection import take
from ._axes import normalize_axis_tuple
from ._functions import _lerp
from ._products import dot
from ._triangular import diag
from ._reductions import average

np = sys.modules[__package__]
_range = range


# numpy/lib/_nanfunctions_impl.py
def _remove_nan_1d(arr1d, second_arr1d=None, overwrite_input=False):

    if arr1d.dtype == object:
        # object arrays do not support `isnan` (gh-9009), so make a guess
        c = np.not_equal(arr1d, arr1d, dtype=bool)
    else:
        c = np.isnan(arr1d)

    s = np.nonzero(c)[0]
    if s.size == arr1d.size:
        warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=6)
        if second_arr1d is None:
            return arr1d[:0], None, True
        else:
            return arr1d[:0], second_arr1d[:0], True
    elif s.size == 0:
        return arr1d, second_arr1d, overwrite_input
    else:
        if not overwrite_input:
            arr1d = arr1d.copy()
        # select non-nans at end of array
        enonan = arr1d[-s.size :][~c[-s.size :]]
        # fill nans in beginning of array with non-nans of end
        arr1d[s[: enonan.size]] = enonan

        if second_arr1d is None:
            return arr1d[: -s.size], None, True
        else:
            if not overwrite_input:
                second_arr1d = second_arr1d.copy()
            enonan = second_arr1d[-s.size :][~c[-s.size :]]
            second_arr1d[s[: enonan.size]] = enonan

            return arr1d[: -s.size], second_arr1d[: -s.size], True


def nanpercentile(
    a,
    q,
    axis=None,
    out=None,
    overwrite_input=False,
    method="linear",
    keepdims=np._NoValue,
    *,
    weights=None,
):

    a = np.asanyarray(a)
    if a.dtype.kind == "c":
        raise TypeError("a must be an array of real numbers")

    weak_q = type(q) in (int, float)  # use weak promotion for final result type
    q = np.true_divide(q, 100, out=...)
    if not _quantile_is_valid(q):
        raise ValueError("Percentiles must be in the range [0, 100]")

    if weights is not None:
        if method != "inverted_cdf":
            msg = f"Only method 'inverted_cdf' supports weights. Got: {method}."
            raise ValueError(msg)
        if axis is not None:
            axis = normalize_axis_tuple(axis, a.ndim, argname="axis")
        weights = _weights_are_valid(weights=weights, a=a, axis=axis)
        if np.any(weights < 0):
            raise ValueError("Weights must be non-negative.")

    return _nanquantile_unchecked(
        a, q, axis, out, overwrite_input, method, keepdims, weights, weak_q
    )


def nanquantile(
    a,
    q,
    axis=None,
    out=None,
    overwrite_input=False,
    method="linear",
    keepdims=np._NoValue,
    *,
    weights=None,
):

    a = np.asanyarray(a)
    if a.dtype.kind == "c":
        raise TypeError("a must be an array of real numbers")

    weak_q = type(q) in (int, float)  # use weak promotion for final result type
    q = np.asanyarray(q)

    if not _quantile_is_valid(q):
        raise ValueError("Quantiles must be in the range [0, 1]")

    if weights is not None:
        if method != "inverted_cdf":
            msg = f"Only method 'inverted_cdf' supports weights. Got: {method}."
            raise ValueError(msg)
        if axis is not None:
            axis = normalize_axis_tuple(axis, a.ndim, argname="axis")
        weights = _weights_are_valid(weights=weights, a=a, axis=axis)
        if np.any(weights < 0):
            raise ValueError("Weights must be non-negative.")

    return _nanquantile_unchecked(
        a, q, axis, out, overwrite_input, method, keepdims, weights, weak_q
    )


def _nanquantile_unchecked(
    a,
    q,
    axis=None,
    out=None,
    overwrite_input=False,
    method="linear",
    keepdims=np._NoValue,
    weights=None,
    weak_q=False,
):

    # apply_along_axis in _nanpercentile doesn't handle empty arrays well,
    # so deal them upfront
    if a.size == 0:
        return np.nanmean(
            a, axis, out=out, keepdims=False if keepdims is np._NoValue else keepdims
        )
    return _ureduce(
        a,
        func=_nanquantile_ureduce_func,
        q=q,
        weights=weights,
        keepdims=keepdims,
        axis=axis,
        out=out,
        overwrite_input=overwrite_input,
        method=method,
        weak_q=weak_q,
    )


def _nanquantile_ureduce_func(
    a: np.ndarray,
    q: np.ndarray,
    weights: np.ndarray,
    axis: int | None = None,
    out=None,
    overwrite_input: bool = False,
    method="linear",
    weak_q=False,
):

    if axis is None or a.ndim == 1:
        part = a.ravel()
        wgt = None if weights is None else weights.ravel()
        result = _nanquantile_1d(
            part, q, overwrite_input, method, weights=wgt, weak_q=weak_q
        )
    # Note that this code could try to fill in `out` right away
    elif weights is None:
        result = np.apply_along_axis(
            _nanquantile_1d, axis, a, q, overwrite_input, method, weights, weak_q
        )
        # apply_along_axis fills in collapsed axis with results.
        # Move those axes to the beginning to match percentile's
        # convention.
        if q.ndim != 0:
            from_ax = [axis + i for i in range(q.ndim)]
            result = np.moveaxis(result, from_ax, list(range(q.ndim)))
    else:
        # We need to apply along axis over 2 arrays, a and weights.
        # move operation axes to end for simplicity:
        a = np.moveaxis(a, axis, -1)
        if weights is not None:
            weights = np.moveaxis(weights, axis, -1)
        if out is not None:
            result = out
        else:
            # weights are limited to `inverted_cdf` so the result dtype
            # is known to be identical to that of `a` here:
            result = np.empty_like(a, shape=q.shape + a.shape[:-1])

        for ii in np.ndindex(a.shape[:-1]):
            result[(...,) + ii] = _nanquantile_1d(
                a[ii],
                q,
                weights=weights[ii],
                overwrite_input=overwrite_input,
                method=method,
                weak_q=weak_q,
            )
        # This path dealt with `out` already...
        return result

    if out is not None:
        out[...] = result
    return result


def _nanquantile_1d(
    arr1d,
    q,
    overwrite_input=False,
    method="linear",
    weights=None,
    weak_q=False,
):

    # TODO: What to do when arr1d = [1, np.nan] and weights = [0, 1]?
    arr1d, weights, overwrite_input = _remove_nan_1d(
        arr1d, second_arr1d=weights, overwrite_input=overwrite_input
    )
    if arr1d.size == 0:
        # convert to scalar
        return np.full(q.shape, np.nan, dtype=arr1d.dtype)[()]

    return _quantile_unchecked(
        arr1d,
        q,
        overwrite_input=overwrite_input,
        method=method,
        weights=weights,
        weak_q=weak_q,
    )


# Quantile method definitions and selection from numpy/lib/_function_base_impl.py.
_QuantileMethods = {
    # --- HYNDMAN and FAN METHODS
    # Discrete methods
    "inverted_cdf": {
        "get_virtual_index": lambda n, quantiles: _inverted_cdf(n, quantiles),  # noqa: PLW0108
        "fix_gamma": None,  # should never be called
    },
    "averaged_inverted_cdf": {
        "get_virtual_index": lambda n, quantiles: (n * quantiles) - 1,
        "fix_gamma": lambda gamma, _: _get_gamma_mask(
            shape=gamma.shape,
            default_value=1.0,
            conditioned_value=0.5,
            where=gamma == 0,
        ),
    },
    "closest_observation": {
        "get_virtual_index": lambda n, quantiles: _closest_observation(n, quantiles),  # noqa: PLW0108
        "fix_gamma": None,  # should never be called
    },
    # Continuous methods
    "interpolated_inverted_cdf": {
        "get_virtual_index": lambda n, quantiles: _compute_virtual_index(
            n, quantiles, 0, 1
        ),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "hazen": {
        "get_virtual_index": lambda n, quantiles: _compute_virtual_index(
            n, quantiles, 0.5, 0.5
        ),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "weibull": {
        "get_virtual_index": lambda n, quantiles: _compute_virtual_index(
            n, quantiles, 0, 0
        ),
        "fix_gamma": lambda gamma, _: gamma,
    },
    # Default method.
    # To avoid some rounding issues, `(n-1) * quantiles` is preferred to
    # `_compute_virtual_index(n, quantiles, 1, 1)`.
    # They are mathematically equivalent.
    "linear": {
        "get_virtual_index": lambda n, quantiles: (n - 1) * quantiles,
        "fix_gamma": lambda gamma, _: gamma,
    },
    "median_unbiased": {
        "get_virtual_index": lambda n, quantiles: _compute_virtual_index(
            n, quantiles, 1 / 3.0, 1 / 3.0
        ),
        "fix_gamma": lambda gamma, _: gamma,
    },
    "normal_unbiased": {
        "get_virtual_index": lambda n, quantiles: _compute_virtual_index(
            n, quantiles, 3 / 8.0, 3 / 8.0
        ),
        "fix_gamma": lambda gamma, _: gamma,
    },
    # --- OTHER METHODS
    "lower": {
        "get_virtual_index": lambda n, quantiles: np.floor((n - 1) * quantiles).astype(
            np.intp
        ),
        "fix_gamma": None,  # should never be called, index dtype is int
    },
    "higher": {
        "get_virtual_index": lambda n, quantiles: np.ceil((n - 1) * quantiles).astype(
            np.intp
        ),
        "fix_gamma": None,  # should never be called, index dtype is int
    },
    "midpoint": {
        "get_virtual_index": lambda n, quantiles: (
            0.5 * (np.floor((n - 1) * quantiles) + np.ceil((n - 1) * quantiles))
        ),
        "fix_gamma": lambda gamma, index: _get_gamma_mask(
            shape=gamma.shape,
            default_value=0.5,
            conditioned_value=0.0,
            where=index % 1 == 0,
        ),
    },
    "nearest": {
        "get_virtual_index": lambda n, quantiles: np.around((n - 1) * quantiles).astype(
            np.intp
        ),
        "fix_gamma": None,
        # should never be called, index dtype is int
    },
}


def _median_nancheck(data, result, axis):

    if data.size == 0:
        return result
    potential_nans = data.take(-1, axis=axis)
    n = np.isnan(potential_nans)
    # masked NaN values are ok, although for masked the copyto may fail for
    # unmasked ones (this was always broken) when the result is a scalar.
    if np.ma.isMaskedArray(n):
        n = n.filled(False)

    if not n.any():
        return result

    # Without given output, it is possible that the current result is a
    # numpy scalar, which is not writeable.  If so, just return nan.
    if isinstance(result, np.generic):
        return potential_nans

    # Otherwise copy NaNs (if there are any)
    np.copyto(result, potential_nans, where=n)
    return result


def _median(a, axis=None, out=None, overwrite_input=False):
    # can't be reasonably be implemented in terms of percentile as we have to
    # call mean to not break astropy
    a = np.asanyarray(a)

    # Set the partition indexes
    if axis is None:
        sz = a.size
    else:
        sz = a.shape[axis]
    if sz % 2 == 0:
        szh = sz // 2
        kth = [szh - 1, szh]
    else:
        kth = [(sz - 1) // 2]

    # We have to check for NaNs (as of writing 'M' doesn't actually work).
    supports_nans = np.issubdtype(a.dtype, np.inexact) or a.dtype.kind in "Mm"
    if supports_nans:
        kth.append(-1)

    if overwrite_input:
        if axis is None:
            part = a.ravel()
            part.partition(kth)
        else:
            a.partition(kth, axis=axis)
            part = a
    else:
        part = np.partition(a, kth, axis=axis)

    if part.shape == ():
        # make 0-D arrays work
        return part.item()
    if axis is None:
        axis = 0

    indexer = [slice(None)] * part.ndim
    index = part.shape[axis] // 2
    if part.shape[axis] % 2 == 1:
        # index with slice to allow mean (below) to work
        indexer[axis] = slice(index, index + 1)
    else:
        indexer[axis] = slice(index - 1, index + 1)
    indexer = tuple(indexer)

    # Use mean in both odd and even case to coerce data type,
    # using out array if needed.
    rout = part[indexer].mean(axis=axis, out=out)
    if supports_nans and sz > 0:
        # If nans are possible, warn and replace by nans like mean would.
        rout = _median_nancheck(part, rout, axis)

    return rout


def _weights_are_valid(weights, a, axis):

    wgt = np.asanyarray(weights)

    # Sanity checks
    if a.shape != wgt.shape:
        if axis is None:
            raise TypeError(
                "Axis must be specified when shapes of a and weights differ."
            )
        if wgt.shape != tuple(a.shape[ax] for ax in axis):
            raise ValueError(
                "Shape of weights must be consistent with "
                "shape of a along specified axis."
            )

        # setup wgt to broadcast along axis
        wgt = wgt.transpose(np.argsort(axis))
        wgt = wgt.reshape(
            tuple((s if ax in axis else 1) for ax, s in enumerate(a.shape))
        )
    return wgt


def _ureduce(a, func, keepdims=False, **kwargs):

    a = np.asanyarray(a)
    axis = kwargs.get("axis")
    out = kwargs.get("out")

    if keepdims is np._NoValue:
        keepdims = False

    nd = a.ndim
    if axis is not None:
        axis = normalize_axis_tuple(axis, nd)

        if keepdims and out is not None:
            index_out = tuple(0 if i in axis else slice(None) for i in range(nd))
            kwargs["out"] = out[(Ellipsis,) + index_out]

        if len(axis) == 1:
            kwargs["axis"] = axis[0]
        else:
            keep = sorted(set(range(nd)) - set(axis))
            nkeep = len(keep)

            def reshape_arr(a):
                # move axis that should not be reduced to front
                a = np.moveaxis(a, keep, range(nkeep))
                # merge reduced axis
                return a.reshape(a.shape[:nkeep] + (-1,))

            a = reshape_arr(a)

            weights = kwargs.get("weights")
            if weights is not None:
                kwargs["weights"] = reshape_arr(weights)

            kwargs["axis"] = -1
    elif keepdims and out is not None:
        index_out = (0,) * nd
        kwargs["out"] = out[(Ellipsis,) + index_out]

    r = func(a, **kwargs)

    if out is not None:
        return out

    if keepdims:
        if axis is None:
            index_r = (np.newaxis,) * nd
        else:
            index_r = tuple(np.newaxis if i in axis else slice(None) for i in range(nd))
        r = r[(Ellipsis,) + index_r]

    return r


def percentile(
    a,
    q,
    axis=None,
    out=None,
    overwrite_input=False,
    method="linear",
    keepdims=False,
    *,
    weights=None,
):

    a = np.asanyarray(a)
    if a.dtype.kind == "c":
        raise TypeError("a must be an array of real numbers")

    weak_q = type(q) in (int, float)  # use weak promotion for final result type
    q = np.true_divide(q, 100, out=...)
    if not _quantile_is_valid(q):
        raise ValueError("Percentiles must be in the range [0, 100]")

    if weights is not None:
        if method != "inverted_cdf":
            msg = f"Only method 'inverted_cdf' supports weights. Got: {method}."
            raise ValueError(msg)
        if axis is not None:
            axis = normalize_axis_tuple(axis, a.ndim, argname="axis")
        weights = _weights_are_valid(weights=weights, a=a, axis=axis)
        if np.any(weights < 0):
            raise ValueError("Weights must be non-negative.")

    return _quantile_unchecked(
        a, q, axis, out, overwrite_input, method, keepdims, weights, weak_q
    )


def quantile(
    a,
    q,
    axis=None,
    out=None,
    overwrite_input=False,
    method="linear",
    keepdims=False,
    *,
    weights=None,
):

    a = np.asanyarray(a)
    if a.dtype.kind == "c":
        raise TypeError("a must be an array of real numbers")

    weak_q = type(q) in (int, float)  # use weak promotion for final result type
    q = np.asanyarray(q)

    if not _quantile_is_valid(q):
        raise ValueError("Quantiles must be in the range [0, 1]")

    if weights is not None:
        if method != "inverted_cdf":
            msg = f"Only method 'inverted_cdf' supports weights. Got: {method}."
            raise ValueError(msg)
        if axis is not None:
            axis = normalize_axis_tuple(axis, a.ndim, argname="axis")
        weights = _weights_are_valid(weights=weights, a=a, axis=axis)
        if np.any(weights < 0):
            raise ValueError("Weights must be non-negative.")

    return _quantile_unchecked(
        a, q, axis, out, overwrite_input, method, keepdims, weights, weak_q
    )


def _quantile_unchecked(
    a,
    q,
    axis=None,
    out=None,
    overwrite_input=False,
    method="linear",
    keepdims=False,
    weights=None,
    weak_q=False,
):

    return _ureduce(
        a,
        func=_quantile_ureduce_func,
        q=q,
        weights=weights,
        keepdims=keepdims,
        axis=axis,
        out=out,
        overwrite_input=overwrite_input,
        method=method,
        weak_q=weak_q,
    )


def _quantile_is_valid(q):
    # avoid expensive reductions, relevant for arrays with < O(1000) elements
    if q.ndim == 1 and q.size < 10:
        for i in range(q.size):
            if not (0.0 <= q[i] <= 1.0):
                return False
    elif not (q.min() >= 0 and q.max() <= 1):
        return False
    return True


def _compute_virtual_index(n, quantiles, alpha: float, beta: float):

    return n * quantiles + (alpha + quantiles * (1 - alpha - beta)) - 1


def _get_gamma(virtual_indexes, previous_indexes, method):

    gamma = np.asanyarray(virtual_indexes - previous_indexes)
    gamma = method["fix_gamma"](gamma, virtual_indexes)
    # Ensure both that we have an array, and that we keep the dtype
    # (which may have been matched to the input array).
    return np.asanyarray(gamma, dtype=virtual_indexes.dtype)


def _get_gamma_mask(shape, default_value, conditioned_value, where):
    out = np.full(shape, default_value)
    np.copyto(out, conditioned_value, where=where, casting="unsafe")
    return out


def _discrete_interpolation_to_boundaries(index, gamma_condition_fun):
    previous = np.floor(index)
    next = previous + 1
    gamma = index - previous
    res = _get_gamma_mask(
        shape=index.shape,
        default_value=next,
        conditioned_value=previous,
        where=gamma_condition_fun(gamma, index),
    ).astype(np.intp)
    # Some methods can lead to out-of-bound integers, clip them:
    res[res < 0] = 0
    return res


def _closest_observation(n, quantiles):
    # "choose the nearest even order statistic at g=0" (H&F (1996) pp. 362).
    # Order is 1-based so for zero-based indexing round to nearest odd index.
    gamma_fun = lambda gamma, index: (gamma == 0) & (np.floor(index) % 2 == 1)
    return _discrete_interpolation_to_boundaries((n * quantiles) - 1 - 0.5, gamma_fun)


def _inverted_cdf(n, quantiles):
    gamma_fun = lambda gamma, _: gamma == 0
    return _discrete_interpolation_to_boundaries((n * quantiles) - 1, gamma_fun)


def _quantile_ureduce_func(
    a: np.ndarray,
    q: np.ndarray,
    weights: np.ndarray | None,
    axis: int | None = None,
    out: np.ndarray | None = None,
    overwrite_input: bool = False,
    method: str = "linear",
    weak_q: bool = False,
) -> np.ndarray:
    if q.ndim > 2:
        # The code below works fine for nd, but it might not have useful
        # semantics. For now, keep the supported dimensions the same as it was
        # before.
        raise ValueError("q must be a scalar or 1d")
    if overwrite_input:
        if axis is None:
            axis = 0
            arr = a.ravel()
            wgt = None if weights is None else weights.ravel()
        else:
            arr = a
            wgt = weights
    elif axis is None:
        axis = 0
        arr = a.flatten()
        wgt = None if weights is None else weights.flatten()
    else:
        arr = a.copy()
        wgt = weights
    result = _quantile(
        arr, quantiles=q, axis=axis, method=method, out=out, weights=wgt, weak_q=weak_q
    )
    return result


def _get_indexes(arr, virtual_indexes, valid_values_count):

    previous_indexes = floor(virtual_indexes, out=...)
    next_indexes = add(previous_indexes, 1, out=...)
    indexes_above_bounds = virtual_indexes >= valid_values_count - 1
    # When indexes is above max index, take the max value of the array
    if indexes_above_bounds.any():
        previous_indexes[indexes_above_bounds] = -1
        next_indexes[indexes_above_bounds] = -1
    # When indexes is below min index, take the min value of the array
    indexes_below_bounds = virtual_indexes < 0
    if indexes_below_bounds.any():
        previous_indexes[indexes_below_bounds] = 0
        next_indexes[indexes_below_bounds] = 0
    if np.issubdtype(arr.dtype, np.inexact):
        # After the sort, slices having NaNs will have for last element a NaN
        virtual_indexes_nans = np.isnan(virtual_indexes)
        if virtual_indexes_nans.any():
            previous_indexes[virtual_indexes_nans] = -1
            next_indexes[virtual_indexes_nans] = -1
    previous_indexes = previous_indexes.astype(np.intp)
    next_indexes = next_indexes.astype(np.intp)
    return previous_indexes, next_indexes


def _quantile(
    arr: "np.typing.ArrayLike",
    quantiles: np.ndarray,
    axis: int = -1,
    method: str = "linear",
    out: np.ndarray | None = None,
    weights: "np.typing.ArrayLike | None" = None,
    weak_q: bool = False,
) -> np.ndarray:

    # --- Setup
    arr = np.asanyarray(arr)
    values_count = arr.shape[axis]
    # The dimensions of `q` are prepended to the output shape, so we need the
    # axis being sampled from `arr` to be last.
    if axis != 0:  # But moveaxis is slow, so only call it if necessary.
        arr = np.moveaxis(arr, axis, destination=0)
    supports_nans = np.issubdtype(arr.dtype, np.inexact) or arr.dtype.kind in "Mm"

    if weights is None:
        # --- Computation of indexes
        # Index where to find the value in the sorted array.
        # Virtual because it is a floating point value, not a valid index.
        # The nearest neighbours are used for interpolation
        try:
            method_props = _QuantileMethods[method]
        except KeyError:
            raise ValueError(
                f"{method!r} is not a valid method. Use one of: "
                f"{_QuantileMethods.keys()}"
            ) from None
        virtual_indexes = method_props["get_virtual_index"](values_count, quantiles)
        virtual_indexes = np.asanyarray(virtual_indexes)

        if method_props["fix_gamma"] is None:
            supports_integers = True
        else:
            int_virtual_indices = np.issubdtype(virtual_indexes.dtype, np.integer)
            supports_integers = method == "linear" and int_virtual_indices

        if supports_integers:
            # No interpolation needed, take the points along axis
            if supports_nans:
                # may contain nan, which would sort to the end
                arr.partition(
                    concatenate((virtual_indexes.ravel(), [-1])),
                    axis=0,
                )
                slices_having_nans = np.isnan(arr[-1, ...])
            else:
                # cannot contain nan
                arr.partition(virtual_indexes.ravel(), axis=0)
                slices_having_nans = np.array(False, dtype=bool)
            result = take(arr, virtual_indexes, axis=0, out=out)
        else:
            previous_indexes, next_indexes = _get_indexes(
                arr, virtual_indexes, values_count
            )
            # --- Sorting
            arr.partition(
                np.unique(
                    np.concatenate(
                        (
                            [0, -1],
                            previous_indexes.ravel(),
                            next_indexes.ravel(),
                        )
                    )
                ),
                axis=0,
            )
            if supports_nans:
                slices_having_nans = np.isnan(arr[-1, ...])
            else:
                slices_having_nans = None
            # --- Get values from indexes
            previous = arr[previous_indexes]
            next = arr[next_indexes]
            # --- Linear interpolation
            gamma = _get_gamma(virtual_indexes, previous_indexes, method_props)
            if weak_q:
                gamma = float(gamma)
            else:
                result_shape = virtual_indexes.shape + (1,) * (arr.ndim - 1)
                gamma = gamma.reshape(result_shape)
            result = _lerp(previous, next, gamma, out=out)
    else:
        # Weighted case
        # This implements method="inverted_cdf", the only supported weighted
        # method, which needs to sort anyway.
        weights = np.asanyarray(weights)
        if axis != 0:
            weights = np.moveaxis(weights, axis, destination=0)
        index_array = np.argsort(arr, axis=0)

        # arr = arr[index_array, ...]  # but this adds trailing dimensions of
        # 1.
        arr = np.take_along_axis(arr, index_array, axis=0)
        if weights.shape == arr.shape:
            weights = np.take_along_axis(weights, index_array, axis=0)
        else:
            # weights is 1d
            weights = weights.reshape(-1)[index_array, ...]

        if supports_nans:
            # may contain nan, which would sort to the end
            slices_having_nans = np.isnan(arr[-1, ...])
        else:
            # cannot contain nan
            slices_having_nans = np.array(False, dtype=bool)

        # We use the weights to calculate the empirical cumulative
        # distribution function cdf
        cdf = weights.cumsum(axis=0, dtype=np.float64)
        cdf /= cdf[-1, ...]  # normalization to 1
        if np.isnan(cdf[-1]).any():
            # Above calculations should normally warn for the zero/inf case.
            raise ValueError("Weights included NaN, inf or were all zero.")
        # Search index i such that
        #   sum(weights[j], j=0..i-1) < quantile <= sum(weights[j], j=0..i)
        # is then equivalent to
        #   cdf[i-1] < quantile <= cdf[i]
        # Unfortunately, searchsorted only accepts 1-d arrays as first
        # argument, so we will need to iterate over dimensions.

        # Without the following cast, searchsorted can return surprising
        # results, e.g.
        #   np.searchsorted(np.array([0.2, 0.4, 0.6, 0.8, 1.]),
        #                   np.array(0.4, dtype=np.float32), side="left")
        # returns 2 instead of 1 because 0.4 is not binary representable.
        if quantiles.dtype.kind == "f":
            cdf = cdf.astype(quantiles.dtype)
        # Weights must be non-negative, so we might have zero weights at the
        # beginning leading to some leading zeros in cdf. The call to
        # np.searchsorted for quantiles=0 will then pick the first element,
        # but should pick the first one larger than zero. We
        # therefore simply set 0 values in cdf to -1.
        if np.any(cdf[0, ...] == 0):
            cdf[cdf == 0] = -1

        def find_cdf_1d(arr, cdf):
            indices = np.searchsorted(cdf, quantiles, side="left")
            # We might have reached the maximum with i = len(arr), e.g. for
            # quantiles = 1, and need to cut it to len(arr) - 1.
            indices = minimum(indices, values_count - 1)
            result = take(arr, indices, axis=0)
            return result

        r_shape = arr.shape[1:]
        if quantiles.ndim > 0:
            r_shape = quantiles.shape + r_shape
        if out is None:
            result = np.empty_like(arr, shape=r_shape)
        else:
            if out.shape != r_shape:
                msg = (
                    f"Wrong shape of argument 'out', shape={r_shape} is "
                    f"required; got shape={out.shape}."
                )
                raise ValueError(msg)
            result = out

        # See apply_along_axis, which we do for axis=0. Note that Ni = (,)
        # always, so we remove it here.
        Nk = arr.shape[1:]
        for kk in np.ndindex(Nk):
            result[(...,) + kk] = find_cdf_1d(arr[np.s_[:,] + kk], cdf[np.s_[:,] + kk])

        # Make result the same as in unweighted inverted_cdf.
        if result.shape == () and result.dtype == np.dtype("O"):
            result = result.item()

    if np.any(slices_having_nans):
        if result.ndim == 0 and out is None:
            # can't write to a scalar, but indexing will be correct
            result = arr[-1]
        else:
            np.copyto(result, arr[-1, ...], where=slices_having_nans)
    return result


def bincount(x, /, weights=None, minlength=0):
    a = asarray(x)
    minlength = operator.index(minlength)
    if minlength < 0:
        raise ValueError("minlength must not be negative")
    if a.ndim != 1:
        raise ValueError("expected a one-dimensional array")
    if a.dtype.kind not in "biu" and a.size:
        if isinstance(x, ndarray):
            raise TypeError("indices must be integers")
        warnings.warn(
            "Non-integer inputs to bincount are deprecated",
            DeprecationWarning,
            stacklevel=2,
        )
        a = a.astype(int)
    if a.size and a.min() < 0:
        raise ValueError("negative bin index")
    n = max(minlength, int(a.max()) + 1 if a.size else 0)
    if weights is not None:
        weights = asarray(weights, float)
        if weights.shape != a.shape:
            raise ValueError("weights must match the data")
    result = ndarray(n, float if weights is not None and a.size else int)
    for i, x in enumerate(a.tolist()):
        result._storage[x] += 1 if weights is None else weights.item(i)
    return result


def _ptp(x):
    return x.max().item() - x.min().item()


def histogram_bin_edges(a, bins=10, range=None, weights=None):
    a = asarray(a)
    if weights is not None and asarray(weights).shape != a.shape:
        raise ValueError("weights should have the same shape as a")
    a = a.ravel()
    if not isinstance(bins, str) and np.ndim(bins):
        edges = asarray(bins)
        if edges.ndim != 1:
            raise ValueError("`bins` must be 1d, when an array")
        if np.any(edges[1:] < edges[:-1]):
            raise ValueError("bin edges must increase monotonically")
        return edges
    low, high = _get_outer_edges(a, range)
    if isinstance(bins, str):
        if weights is not None:
            raise TypeError("automatic bins do not accept weights")
        if bins not in _estimators:
            raise ValueError("unknown histogram estimator")
        x = a[(a >= low) & (a <= high)] if range is not None else a
        width = float(_estimators[bins](x, (low, high))) if x.size else 0
        if width and a.dtype.kind in "iu":
            width = max(width, 1)
        n = max(1, int(np.ceil((float(high) - float(low)) / width))) if width else 1
    else:
        n = operator.index(bins)
        if n <= 0:
            raise ValueError("bins must be positive")
    edge_type = np.result_type(low, high, a)
    if edge_type.kind in "biu":
        edge_type = float
    edges = np.linspace(low, high, n + 1, dtype=edge_type)
    if np.any(edges[1:] <= edges[:-1]):
        raise ValueError("Too many bins for data range")
    return edges


def _bin(edges, x):
    if len(edges) < 2 or not edges[0] <= x <= edges[-1]:
        return -1
    if x == edges[-1]:
        return len(edges) - 2
    lo, hi = 0, len(edges) - 1
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if edges[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


def histogram(a, bins=10, range=None, density=None, weights=None):
    a = asarray(a)
    if a.dtype.kind == "b":
        import warnings

        warnings.warn(
            "Converting input from bool to uint8 for compatibility.",
            RuntimeWarning,
            stacklevel=2,
        )
        a = a.astype("u1")
    edges = histogram_bin_edges(a, bins, range, weights)
    values = edges.tolist()
    w = asarray(weights).ravel() if weights is not None else None
    counts = np.zeros(max(0, edges.size - 1), w.dtype if w is not None else int)
    for i, x in enumerate(a.ravel().tolist()):
        k = _bin(values, x)
        if k >= 0:
            counts._storage[k] = counts.dtype.convert(
                counts._storage[k] + (1 if w is None else w.item(i)), casting=True
            )
    if density:
        counts = counts / np.diff(edges).astype(float) / counts.sum()
    return counts, edges


def histogramdd(sample, bins=10, range=None, density=None, weights=None):
    a = sample if isinstance(sample, ndarray) else asarray(sample).T
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError("expected a matrix of samples")
    n, d = a.shape
    if np.isscalar(bins):
        bins = [bins] * d
    if range is None:
        range = [None] * d
    if len(bins) != d or len(range) != d:
        raise ValueError("expected one bin definition per dimension")
    if any(isinstance(b, float) and b < 1 for b in bins):
        raise ValueError("bins must be positive integers")
    edges = [histogram_bin_edges(a[:, i], bins[i], range[i]) for i in _range(d)]
    edges_list = [x.tolist() for x in edges]
    shape = tuple(x.size - 1 for x in edges)
    result = ndarray(shape, float)
    steps = c_strides(shape)
    if weights is not None:
        weights = asarray(weights, float)
        if weights.shape != (n,):
            raise ValueError("weights must match number of samples")
    for i, row in enumerate(a.tolist()):
        k = 0
        for x, edge, step in zip(row, edges_list, steps, strict=True):
            pos = _bin(edge, x)
            if pos < 0:
                break
            k += step * pos
        else:
            result._storage[k] += 1 if weights is None else weights.item(i)
    if density:
        total = result.sum()
        for i, e in enumerate(edges):
            result = result / np.diff(e).reshape((1,) * i + (-1,) + (1,) * (d - i - 1))
        result = result / total
    return result, edges


def _histogram2d_dispatcher(x, y, bins=None, range=None, density=None, weights=None):
    yield x
    yield y

    # This terrible logic is adapted from the checks in histogram2d
    try:
        N = len(bins)
    except TypeError:
        N = 1
    if N == 2:
        yield from bins  # bins=[x, y]
    else:
        yield bins

    yield weights


def histogram2d(x, y, bins=10, range=None, density=None, weights=None):
    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    if not np.isscalar(bins) and len(bins) != 2:
        if len(bins) == 1:
            raise ValueError(
                "The dimension of bins must be equal to the dimension of the sample x."
            )
        bins = [bins, bins]
    counts, edges = histogramdd([x, y], bins, range, density, weights)
    return counts, *edges


# numpy/lib/_function_base_impl.py
def cov(
    m,
    y=None,
    rowvar=True,
    bias=False,
    ddof=None,
    fweights=None,
    aweights=None,
    *,
    dtype=None,
):
    """Estimate a covariance matrix, given data and weights."""
    if ddof is not None and ddof != int(ddof):
        raise ValueError("ddof must be integer")
    m = np.asarray(m)
    if m.ndim > 2:
        raise ValueError("m has more than 2 dimensions")
    if y is not None:
        y = np.asarray(y)
        if y.ndim > 2:
            raise ValueError("y has more than 2 dimensions")
    if dtype is None:
        if y is None:
            dtype = np.result_type(m, np.float64)
        else:
            dtype = np.result_type(m, y, np.float64)
    X = array(m, ndmin=2, dtype=dtype)
    if not rowvar and m.ndim != 1:
        X = X.T
    if X.shape[0] == 0:
        return np.array([]).reshape(0, 0)
    if y is not None:
        y = array(y, copy=None, ndmin=2, dtype=dtype)
        if not rowvar and y.shape[0] != 1:
            y = y.T
        X = np.concatenate((X, y), axis=0)
    if ddof is None:
        if bias == 0:
            ddof = 1
        else:
            ddof = 0
    w = None
    if fweights is not None:
        fweights = np.asarray(fweights, dtype=float)
        if not np.all(fweights == np.around(fweights)):
            raise TypeError("fweights must be integer")
        if fweights.ndim > 1:
            raise RuntimeError("cannot handle multidimensional fweights")
        if fweights.shape[0] != X.shape[1]:
            raise RuntimeError("incompatible numbers of samples and fweights")
        if any(fweights < 0):
            raise ValueError("fweights cannot be negative")
        w = fweights
    if aweights is not None:
        aweights = np.asarray(aweights, dtype=float)
        if aweights.ndim > 1:
            raise RuntimeError("cannot handle multidimensional aweights")
        if aweights.shape[0] != X.shape[1]:
            raise RuntimeError("incompatible numbers of samples and aweights")
        if any(aweights < 0):
            raise ValueError("aweights cannot be negative")
        if w is None:
            w = aweights
        else:
            w *= aweights
    avg, w_sum = average(X, axis=1, weights=w, returned=True)
    w_sum = w_sum[0]
    if w is None:
        fact = X.shape[1] - ddof
    elif ddof == 0:
        fact = w_sum
    elif aweights is None:
        fact = w_sum - ddof
    else:
        fact = w_sum - ddof * sum(w * aweights) / w_sum
    if fact <= 0:
        warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=2)
        fact = 0.0
    X -= avg[:, None]
    if w is None:
        X_T = X.T
    else:
        X_T = (X * w).T
    c = dot(X, X_T.conj())
    c *= np.true_divide(1, fact)
    return c.squeeze()


def corrcoef(x, y=None, rowvar=True, *, dtype=None):
    """Return Pearson product-moment correlation coefficients."""
    c = cov(x, y, rowvar, dtype=dtype)
    try:
        d = diag(c)
    except ValueError:
        return c / c
    stddev = sqrt(d.real)
    c /= stddev[:, None]
    c /= stddev[None, :]
    np.clip(c.real, -1, 1, out=c.real)
    if np.iscomplexobj(c):
        np.clip(c.imag, -1, 1, out=c.imag)
    return c


# numpy/lib/_histograms_impl.py
def _hist_bin_auto(x, range):
    """Choose the smaller width from relaxed Freedman-Diaconis and Sturges."""
    fd_bw = _hist_bin_fd(x, range)
    sturges_bw = _hist_bin_sturges(x, range)
    sqrt_bw = _hist_bin_sqrt(x, range)
    fd_bw_corrected = max(fd_bw, sqrt_bw / 2)
    return min(fd_bw_corrected, sturges_bw)


def _hist_bin_sqrt(x, range):
    """Square root histogram bin estimator."""
    del range
    return _ptp(x) / np.sqrt(x.size)


def _hist_bin_sturges(x, range):
    """Sturges histogram bin estimator."""
    del range
    return _ptp(x) / (np.log2(x.size) + 1.0)


def _hist_bin_rice(x, range):
    """Rice histogram bin estimator."""
    del range
    return _ptp(x) / (2.0 * x.size ** (1.0 / 3))


def _hist_bin_scott(x, range):
    """Scott histogram bin estimator."""
    del range
    return (24.0 * np.pi**0.5 / x.size) ** (1.0 / 3.0) * np.std(x)


def _hist_bin_fd(x, range):
    """The Freedman-Diaconis histogram bin estimator."""
    del range
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    return 2.0 * iqr * x.size ** (-1.0 / 3.0)


def _hist_bin_doane(x, range):
    """Doane's histogram bin estimator."""
    del range
    if x.size > 2:
        sg1 = np.sqrt(6.0 * (x.size - 2) / ((x.size + 1.0) * (x.size + 3)))
        sigma = np.std(x)
        if sigma > 0.0:
            temp = x - np.mean(x)
            np.true_divide(temp, sigma, temp)
            np.power(temp, 3, temp)
            g1 = np.mean(temp)
            return _ptp(x) / (
                1.0 + np.log2(x.size) + np.log2(1.0 + np.absolute(g1) / sg1)
            )
    return 0.0


def _hist_bin_stone(x, range):
    """Histogram bin estimator based on minimizing the estimated integrated squared error (ISE)."""
    n = x.size
    ptp_x = _ptp(x)
    if n <= 1 or ptp_x == 0:
        return 0

    def jhat(nbins):
        hh = ptp_x / nbins
        p_k = np.histogram(x, bins=nbins, range=range)[0] / n
        return (2 - (n + 1) * p_k.dot(p_k)) / hh

    nbins_upper_bound = max(100, int(np.sqrt(n)))
    nbins = min(_range(1, nbins_upper_bound + 1), key=jhat)
    if nbins == nbins_upper_bound:
        warnings.warn(
            "The number of bins estimated may be suboptimal.",
            RuntimeWarning,
            stacklevel=3,
        )
    return ptp_x / nbins


def _get_outer_edges(a, range):
    """Determine the outer bin edges to use, from either the data or the range"""
    if range is not None:
        first_edge, last_edge = range
        if first_edge > last_edge:
            raise ValueError("max must be larger than min in range parameter.")
        if not (np.isfinite(first_edge) and np.isfinite(last_edge)):
            raise ValueError(
                f"supplied range of [{first_edge}, {last_edge}] is not finite"
            )
    elif a.size == 0:
        first_edge, last_edge = (0, 1)
    else:
        first_edge, last_edge = (a.min(), a.max())
        if not (np.isfinite(first_edge) and np.isfinite(last_edge)):
            raise ValueError(
                f"autodetected range of [{first_edge}, {last_edge}] is not finite"
            )
    if first_edge == last_edge:
        first_edge = first_edge - 0.5
        last_edge = last_edge + 0.5
    return (first_edge, last_edge)


_estimators = {
    "auto": _hist_bin_auto,
    "sqrt": _hist_bin_sqrt,
    "sturges": _hist_bin_sturges,
    "rice": _hist_bin_rice,
    "scott": _hist_bin_scott,
    "fd": _hist_bin_fd,
    "doane": _hist_bin_doane,
    "stone": _hist_bin_stone,
}
