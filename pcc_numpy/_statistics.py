# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import operator
import sys
import warnings
from ._array import array, asarray, ndarray
from ._layout import c_strides
from ._ops import sqrt
from ._products import dot
from ._triangular import diag
from ._reductions import _axes, _groups, _shape, average
from ._sorting import _merge
from ._ufunc import finish

np = sys.modules[__package__]
_range = range
_METHODS = {
    "interpolated_inverted_cdf": (0, 1),
    "hazen": (0.5, 0.5),
    "weibull": (0, 0),
    "linear": (1, 1),
    "median_unbiased": (1 / 3, 1 / 3),
    "normal_unbiased": (3 / 8, 3 / 8),
}
_DISCRETE = ("lower", "higher", "nearest", "inverted_cdf", "closest_observation")


def _at_quantile(x, q, method, weights):
    n = len(x)
    if weights is not None:
        target = q * sum(weights)
        acc = 0
        for v, w in zip(x, weights, strict=True):
            acc += w
            if acc >= target and w:
                return v
        return x[-1]
    if method == "inverted_cdf":
        return x[max(0, -int(-(q * n) // 1) - 1)]
    if method == "closest_observation":
        return x[max(0, round(n * q) - 1)]
    if method == "averaged_inverted_cdf":
        p = q * n
        k = int(p)
        if k != p or not k or k == n:
            return x[min(k, n - 1)]
        return (x[k - 1] + x[k]) / 2
    if method in _METHODS:
        a, b = _METHODS[method]
        p = q * (n + 1 - a - b) + a - 1
    else:
        p = q * (n - 1)
    p = max(0, min(n - 1, p))
    lo = int(p)
    hi = min(n - 1, lo + 1) if p != lo else lo
    if method == "lower":
        return x[lo]
    if method == "higher":
        return x[hi]
    if method == "nearest":
        return x[round(p)]
    t = 0.5 if method == "midpoint" else p - lo
    if hi == lo:
        return x[lo]
    return x[lo] + (x[hi] - x[lo]) * t if t < 0.5 else x[hi] - (x[hi] - x[lo]) * (1 - t)


def _quantile(a, q, axis, out, method, keepdims, weights, scale, ignore):
    a = asarray(a)
    if a.dtype.kind == "c":
        raise TypeError("input must be real")
    if (
        method not in _METHODS
        and method not in _DISCRETE
        and method not in ("midpoint", "averaged_inverted_cdf")
    ):
        raise ValueError("unknown quantile method")
    qs = asarray(q)
    levels = [float(x) / scale for x in qs.flat]
    if any(not 0 <= p <= 1 for p in levels):
        raise ValueError("quantile outside permitted range")
    axes = _axes(a, axis)
    shape = _shape(a, axes, keepdims)
    dt = a.dtype
    if method not in _DISCRETE and dt.kind not in "mM":
        if type(q) in (int, float):
            dt = np.result_type(a, 1.0)
        elif scale == 100 and qs.dtype.kind in "biu":
            dt = np.result_type(a, np.float64)
        elif qs.dtype.kind == "f":
            dt = np.result_type(a, qs)
        else:
            dt = np.result_type(a, 1.0)
    result = ndarray(qs.shape + shape, dt)
    if weights is not None:
        if method != "inverted_cdf":
            raise ValueError("weights require inverted_cdf")
        w = asarray(weights)
        if w.shape != a.shape:
            if axis is None:
                raise TypeError("axis required for different weight shape")
            if w.shape != tuple(a.shape[k] for k in axes):
                raise ValueError("weight shape does not match")
            w = np.broadcast_to(
                w.reshape(tuple(n if i in axes else 1 for i, n in enumerate(a.shape))),
                a.shape,
            )
        if np.any(w < 0):
            raise ValueError("weights must be nonnegative")
        weight_groups = _groups(w, axes, True)
    stride = np._layout.size_of(shape)
    if ignore and not a.size and stride:
        warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=3)
    for i, group in enumerate(_groups(a, axes, True)):
        values = list(group)
        ws = list(next(weight_groups)) if weights is not None else None
        valid = [
            j
            for j, x in enumerate(values)
            if x == x and not (dt.kind in "mM" and x == np._time.NAT)
        ]
        if not values and not ignore:
            raise IndexError("cannot select from an empty axis")
        if ignore and values and not valid:
            warnings.warn("All-NaN slice encountered", RuntimeWarning, stacklevel=3)
        indices = [valid[j] for j in _merge([values[j] for j in valid])]
        row = [values[j] for j in indices]
        row_weights = [ws[j] for j in indices] if ws is not None else None
        for j, level in enumerate(levels):
            if not row or (len(valid) < len(values) and not ignore):
                value = np._time.NAT if dt.kind in "mM" else np.nan
            else:
                value = _at_quantile(row, level, method, row_weights)
            result._storage[i + j * stride] = dt.convert(value, casting=True)
    return finish(result, out)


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
    return _quantile(a, q, axis, out, method, keepdims, weights, 1, False)


def nanquantile(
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
    return _quantile(a, q, axis, out, method, keepdims, weights, 1, True)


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
    return _quantile(a, q, axis, out, method, keepdims, weights, 100, False)


def nanpercentile(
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
    return _quantile(a, q, axis, out, method, keepdims, weights, 100, True)


def bincount(x, /, weights=None, minlength=0):
    a = asarray(x)
    minlength = operator.index(minlength)
    if minlength < 0:
        raise ValueError("minlength must be nonnegative")
    if a.ndim != 1:
        raise ValueError("expected a one-dimensional array")
    if a.dtype.kind not in "biu" and a.size:
        if isinstance(x, ndarray):
            raise TypeError("indices must be integers")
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
    counts = ndarray(max(0, edges.size - 1), w.dtype if w is not None else int)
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
