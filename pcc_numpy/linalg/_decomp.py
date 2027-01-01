# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# SPDX-License-Identifier: BSD-3-Clause

"""Dense factorizations on Python rows, with array broadcasting at the boundary."""

from collections import namedtuple
import sys

from . import LinAlgError
from .._elementary import sqrt, log, _complex_sqrt
from .._polynomials import _orthogonalize
from .._sorting import _merge
from .._globals import _NoValue

np = sys.modules[__package__.rpartition(".")[0]]
EigResult = namedtuple("EigResult", "eigenvalues eigenvectors")
EighResult = namedtuple("EighResult", "eigenvalues eigenvectors")
QRResult = namedtuple("QRResult", "Q R")
SVDResult = namedtuple("SVDResult", "U S Vh")
SlogdetResult = namedtuple("SlogdetResult", "sign logabsdet")


def _input(a, square=False):
    a = np.asarray(a)
    if a.ndim < 2:
        raise LinAlgError("expected at least two dimensions")
    if square and a.shape[-1] != a.shape[-2]:
        raise LinAlgError("expected square matrices")
    if a.dtype.char in "egG" or a.dtype.kind not in "biufc":
        raise TypeError(f"unsupported dtype {a.dtype}")
    return a


def _dtype(*args):
    return np.result_type(*(a if a.dtype.kind in "fc" else np.float64 for a in args))


def _batched(a, fn, *specs):
    batch = a.shape[:-2]
    outs = [np.empty(batch + shape, dtype=dt) for shape, dt in specs]
    for idx in np.ndindex(batch):
        results = fn(a[idx].tolist())
        for out, v in zip(outs, results, strict=True):
            if out.size:
                out[idx] = v
    return tuple(x[()] for x in outs)


def _id(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]


def _adj(a):
    return [[x.conjugate() for x in v] for v in zip(*a)]


def _mm(a, b):
    cols = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in cols] for row in a]


def _eliminate(a, b=None):
    """Partial pivoting with simultaneous elimination on each right hand side."""
    n = len(a)
    sign, logdet, det = 1.0, 0.0, 1.0
    for k in range(n):
        i = max(range(k, n), key=lambda j: abs(a[j][k]))
        pivot = a[i][k]
        if not pivot:
            if b is not None:
                raise LinAlgError("Singular matrix")
            return 0.0, -np.inf, 0.0
        if i != k:
            a[i], a[k] = a[k], a[i]
            if b is not None:
                b[i], b[k] = b[k], b[i]
            sign = -sign
            det = -det
        det *= pivot
        sign *= pivot / abs(pivot)
        logdet += log(abs(pivot))
        for i in range(k + 1, n):
            factor = a[i][k] / pivot
            for j in range(k + 1, n):
                a[i][j] -= factor * a[k][j]
            if b is not None:
                for j in range(len(b[i])):
                    b[i][j] -= factor * b[k][j]
    if b is None:
        return sign, logdet, det
    for i in range(n - 1, -1, -1):
        for j, y in enumerate(b[i]):
            b[i][j] = (y - sum(a[i][k] * b[k][j] for k in range(i + 1, n))) / a[i][i]
    return b


def det(a):
    a = _input(a, True)
    return _batched(a, lambda x: (_eliminate(x)[2],), ((), _dtype(a)))[0]


def slogdet(a):
    a = _input(a, True)
    dt = _dtype(a)
    return SlogdetResult(
        *_batched(a, lambda x: _eliminate(x)[:2], ((), dt), ((), dt.component))
    )


def solve(a, b):
    a, b = _input(a, True), np.asarray(b)
    n = a.shape[-1]
    vector = b.ndim == 1
    if vector:
        b = b[:, None]
    if b.ndim < 2 or b.shape[-2] != n:
        raise ValueError("right hand side has incompatible dimensions")
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = np.broadcast_to(a, batch + a.shape[-2:])
    b = np.broadcast_to(b, batch + b.shape[-2:])
    out = np.empty(b.shape, dtype=_dtype(a, b))
    for idx in np.ndindex(batch):
        if n:
            out[idx] = _eliminate(a[idx].tolist(), b[idx].tolist())
    return out[..., 0] if vector else out


def inv(a):
    a = _input(a, True)
    return solve(a, np.eye(a.shape[-1], dtype=_dtype(a)))


def cholesky(a, *, upper=False):
    a = _input(a, True)
    n = a.shape[-1]

    def factor(rows):
        if upper:
            rows = _adj(rows)
        result = _id(n)
        for i in range(n):
            for j in range(i + 1):
                rest = rows[i][j] - sum(
                    result[i][k] * result[j][k].conjugate() for k in range(j)
                )
                if i == j:
                    if rest.real <= 0:
                        raise LinAlgError("Matrix is not positive definite")
                    result[i][j] = sqrt(rest.real)
                else:
                    result[i][j] = rest / result[j][j]
        return (_adj(result) if upper else result,)

    return _batched(a, factor, ((n, n), _dtype(a)))[0]


def _qr(a):
    """Householder QR. Store reflector tails below R for raw mode."""
    m = len(a)
    n = len(a[0]) if m else 0
    q = _id(m)
    raw = [row[:] for row in a]
    taus = []
    for k in range(min(m, n)):
        v = [row[k] for row in a[k:]]
        alpha = v[0]
        tail = sum(abs(x) ** 2 for x in v[1:])
        tau = 0.0
        if tail or alpha.imag:
            beta = (-1 if alpha.real >= 0 else 1) * sqrt(abs(alpha) ** 2 + tail)
            tau = (beta - alpha) / beta
            v = [1.0] + [x / (alpha - beta) for x in v[1:]]
            for j in range(k, n):
                dot = tau.conjugate() * sum(
                    x.conjugate() * a[k + i][j] for i, x in enumerate(v)
                )
                for i, x in enumerate(v):
                    a[k + i][j] -= x * dot
            for row in q:
                dot = tau * sum(x * row[k + i] for i, x in enumerate(v))
                for i, x in enumerate(v):
                    row[k + i] -= x.conjugate() * dot
            for i, x in enumerate(v[1:], k + 1):
                a[i][k] = 0
                raw[i][k] = x
        raw[k][k:] = a[k][k:]
        taus.append(tau)
    return q, a, list(zip(*raw)), taus


def qr(a, mode="reduced"):
    a = _input(a)
    m, n = a.shape[-2:]
    dt = _dtype(a)
    r = min(m, n)
    if mode in ("full", "f", "economic", "e"):
        import warnings

        warnings.warn(
            f"QR mode {mode!r} is deprecated", DeprecationWarning, stacklevel=2
        )
        if mode.startswith("e"):
            return _batched(a, lambda rows: (_qr(rows)[2],), ((n, m), dt))[0].swapaxes(
                -1, -2
            )
        mode = "reduced"
    if mode not in ("reduced", "complete", "r", "raw"):
        raise ValueError("invalid QR mode")
    if mode == "raw":
        dt = complex if dt.kind == "c" else float
        return QRResult(
            *_batched(a, lambda rows: _qr(rows)[2:], ((n, m), dt), ((r,), dt))
        )
    k = m if mode == "complete" else r

    def factor(rows):
        q, upper, _, _ = _qr(rows)
        return [row[:k] for row in q], upper[:k]

    q, upper = _batched(a, factor, ((m, k), dt), ((k, n), dt))
    return upper if mode == "r" else QRResult(q, upper)


def _complete(cols, m):
    for j in range(m):
        if len(cols) == m:
            break
        col = [float(i == j) for i in range(m)]
        for _ in range(2):
            for u in cols:
                dot = sum(x.conjugate() * y for x, y in zip(u, col))
                col = [y - x * dot for x, y in zip(u, col)]
        length = sqrt(sum(abs(x) ** 2 for x in col))
        if length > 1.0e-12:
            cols.append([x / length for x in col])
    return cols


def _svd(rows, m, n, full):
    if not m or not n:
        return _id(m) if full else [], [], _id(n) if full else []
    if m < n:
        u, s, vh = _svd(_adj(rows), n, m, full)
        return _adj(vh), s, _adj(u)
    columns = [list(col) for col in zip(*rows)]
    basis, values = _orthogonalize(columns)
    order = _merge([-v for v in values])
    u = [[x / values[k] for x in columns[k]] for k in order if values[k] > 0]
    if len(u) < n or full:
        _complete(u, m)
    return (
        list(zip(*u[: m if full else n])),
        [values[k] for k in order],
        [[x.conjugate() for x in basis[k]] for k in order],
    )


def svd(a, full_matrices=True, compute_uv=True, hermitian=False):
    a = _input(a, hermitian)
    m, n = a.shape[-2:]
    k = min(m, n)
    dt = _dtype(a)
    if not np.all(np.isfinite(a)):
        raise LinAlgError("SVD did not converge")

    def factor(rows):
        if hermitian:
            for i in range(m):
                for j in range(i):
                    rows[j][i] = rows[i][j].conjugate()
        return _svd(rows, m, n, full_matrices)

    u, s, vh = _batched(
        a,
        factor,
        ((m, m if full_matrices else k), dt),
        ((k,), dt.component),
        ((n if full_matrices else k, n), dt),
    )
    return SVDResult(u, s, vh) if compute_uv else s


def svdvals(x, /):
    return svd(x, full_matrices=False, compute_uv=False)


def _pseudo(a, cutoff, hermitian=False):
    u, s, vh = svd(a, False, True, hermitian)
    limit = np.asarray(cutoff)[..., None] * s.max(axis=-1, keepdims=True, initial=0)
    keep = s > limit
    invs = np.divide(1, s, where=keep, out=np.zeros_like(s))
    return (
        (vh.conj().swapaxes(-2, -1) * invs[..., None, :]) @ u.conj().swapaxes(-2, -1),
        s,
        keep,
    )


def pinv(a, rcond=None, hermitian=False, *, rtol=_NoValue):
    a = _input(a)
    if rtol is not _NoValue:
        if rcond is not None:
            raise ValueError("choose one of rcond and rtol")
        rcond = (
            rtol if rtol is not None else max(a.shape[-2:]) * np.finfo(_dtype(a)).eps
        )
    return _pseudo(a, 1e-15 if rcond is None else rcond, hermitian)[0]


def lstsq(a, b, rcond=None):
    a, b = _input(a), np.asarray(b)
    if a.ndim != 2 or b.ndim not in (1, 2):
        raise LinAlgError("expected two dimensional data")
    if a.shape[0] != b.shape[0]:
        raise LinAlgError("Incompatible dimensions")
    if rcond is None:
        rcond = np.finfo(_dtype(a, b)).eps * max(a.shape)
    if rcond < 0:
        rcond = np.finfo(_dtype(a, b)).eps
    inverse, s, keep = _pseudo(a, rcond)
    x = inverse @ b
    rank = int(keep.sum())
    m, n = a.shape
    if rank == n and m > n:
        residuals = np.atleast_1d((abs(b - a @ x) ** 2).sum(axis=0))
    else:
        residuals = np.empty(0, dtype=_dtype(a, b).component)
    return x, residuals, np.int32(rank), s


def matrix_rank(A, tol=None, hermitian=False, *, rtol=None):
    a = np.asarray(A)
    if tol is not None and rtol is not None:
        raise ValueError("choose tol or rtol")
    if a.ndim < 2:
        return int(np.any(a != 0))
    s = svd(a, False, False, hermitian)
    if tol is None:
        if rtol is None:
            rtol = max(a.shape[-2:]) * np.finfo(s.dtype).eps
        tol = np.asarray(rtol) * s.max(axis=-1, initial=0)
    return (s > np.asarray(tol)[..., None]).sum(axis=-1)


def _hermitian(a, upper):
    """Cyclic Jacobi rotations of a Hermitian matrix and its eigenbasis."""
    n = len(a)
    vectors = _id(n)
    for i in range(n):
        a[i][i] = a[i][i].real
        for j in range(i):
            if upper:
                a[i][j] = a[j][i].conjugate()
            else:
                a[j][i] = a[i][j].conjugate()
    for _ in range(max(16, 6 * n)):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                z = a[i][j]
                if abs(z) <= 1e-16 * (abs(a[i][i]) + abs(a[j][j])):
                    continue
                phase = z.conjugate() / abs(z)
                tau = (a[j][j] - a[i][i]).real / (2 * abs(z))
                t = (1 if tau >= 0 else -1) / (abs(tau) + sqrt(1 + tau * tau))
                c = 1 / sqrt(1 + t * t)
                s = t * c
                for mat in (vectors, a):
                    for row in mat:
                        x, y = row[i], row[j] * phase
                        row[i], row[j] = c * x - s * y, s * x + c * y
                for k in range(n):
                    x, y = a[i][k], a[j][k] * phase.conjugate()
                    a[i][k], a[j][k] = c * x - s * y, s * x + c * y
                a[i][j] = a[j][i] = 0
                changed = True
        if not changed:
            break
    values = [a[i][i].real for i in range(n)]
    order = _merge(values)
    return [values[k] for k in order], [[row[k] for k in order] for row in vectors]


def eigh(a, UPLO="L"):
    a = _input(a, True)
    if UPLO.upper() not in ("L", "U"):
        raise ValueError("UPLO must be L or U")
    n = a.shape[-1]
    dt = _dtype(a)
    return EighResult(
        *_batched(
            a,
            lambda rows: _hermitian(rows, UPLO.upper() == "U"),
            ((n,), dt.component),
            ((n, n), dt),
        )
    )


def eigvalsh(a, UPLO="L"):
    return eigh(a, UPLO)[0]


def _deflate_dominant(h):
    """Separate a distant eigenvalue using a left invariant subspace.

    Ordinary QR can lose the small roots of a badly scaled companion
    matrix. Solve [1,z] H = lambda [1,z] by iteration when one diagonal
    entry dominates, then form the smaller block D - column*z.
    """
    m = len(h)
    i = max(range(m), key=lambda i: abs(h[i][i]))
    order = [i] + [j for j in range(m) if j != i]
    alpha = h[i][i]
    if not alpha or any(abs(h[j][j]) * 1024 >= abs(alpha) for j in order[1:]):
        return None
    rows = [[h[j][k] for k in order] for j in order]
    if sum(abs(x[0]) for x in rows[1:]) > sum(abs(x) for x in rows[0][1:]):
        rows = list(zip(*rows))
    if max(sum(abs(x) for x in r) for r in rows[1:]) * 64 >= abs(alpha):
        return None
    row = rows[0][1:]
    col = [r[0] for r in rows[1:]]
    block = [r[1:] for r in rows[1:]]
    z = [x / alpha for x in row]
    for _ in range(18):
        root = alpha + sum(x * y for x, y in zip(z, col))
        if abs(root) < abs(alpha) / 2:
            return None
        updated = [
            (v + sum(x * y for x, y in zip(z, values))) / root
            for v, values in zip(row, zip(*block))
        ]
        if all(abs(a - b) <= 1e-16 * max(1, abs(a)) for a, b in zip(z, updated)):
            return root, [
                [d - c * w for d, w in zip(r, updated)] for r, c in zip(block, col)
            ]
        z = updated
    return None


def _eigen(a):
    """Shifted complex QR with deflation followed by right null-space solves."""
    n = len(a)
    if all(a[i][j] == a[j][i].conjugate() for i in range(n) for j in range(i + 1)):
        return _hermitian(a, False)
    h = [row[:] for row in a]
    values = []
    while len(h) > 1:
        m = len(h)
        separated = _deflate_dominant(h)
        if separated is not None:
            root, h = separated
            values.append(root)
            continue
        for _ in range(120 * m):
            if sum(abs(x) for x in h[-1][:-1]) <= 1e-14 * max(1.0, abs(h[-1][-1])):
                break
            b, c = h[-2][-1], h[-1][-2]
            u, v = h[-2][-2], h[-1][-1]
            d = _complex_sqrt((u - v) ** 2 + 4 * b * c)
            mu = (u + v + (d if abs(u - v + d) < abs(u - v - d) else -d)) / 2
            for j in range(m):
                h[j][j] -= mu
            q, r, _, _ = _qr(h)
            h = _mm(r, q)
            for j in range(m):
                h[j][j] += mu
        else:
            raise LinAlgError("Eigenvalues did not converge")
        values.append(h[-1][-1])
        h = [row[:-1] for row in h[:-1]]
    values = (values + [h[0][0]])[::-1]
    # A real matrix has exact conjugate pairs. Deflation can perturb their
    # real parts differently, which can also invert a sorted pair of roots.
    if all(x.imag == 0 for row in a for x in row):
        for j, z in enumerate(values):
            if z.imag <= 0:
                continue
            for k, w in enumerate(values):
                if w.imag < 0 and abs(z - w.conjugate()) < 1.0e-12 * (1 + abs(z)):
                    mid = (z + w.conjugate()) / 2
                    values[j], values[k] = mid, mid.conjugate()
                    break
    vectors = []
    for val in values:
        b = [row[:] for row in a]
        for i in range(n):
            b[i][i] -= val
        _, _, vh = _svd(b, n, n, False)
        vectors.append([x.conjugate() for x in vh[-1]])
    return values, list(zip(*vectors))


def eig(a):
    a = _input(a, True)
    if not np.all(np.isfinite(a)):
        raise LinAlgError("Array must not contain infs or NaNs")
    n = a.shape[-1]
    dt = np.dtype("c8" if _dtype(a).component.itemsize == 4 else "c16")
    w, v = _batched(a, _eigen, ((n,), dt), ((n, n), dt))
    if a.dtype.kind != "c" and np.all(abs(w.imag) <= 1.0e-13 * (1 + abs(w.real))):
        w = w.real.copy()
        for idx in np.ndindex(a.shape[:-2]):
            for j in range(n):
                col = v[idx + (slice(None), j)]
                z = col[abs(col).argmax()]
                if z:
                    col[...] = col * (z.conjugate() / abs(z))
        v = v.real.copy()
    return EigResult(w, v)


def eigvals(a):
    return eig(a)[0]


def norm(x, ord=None, axis=None, keepdims=False):
    x = np.asarray(x)
    if x.dtype.kind in "iub":
        x = x.astype(float)
    if axis is None:
        if ord is None:
            return np.sqrt((abs(x) ** 2).sum(keepdims=keepdims))
        axis = tuple(range(x.ndim))
    from .._axes import normalize_axis_tuple

    axes = normalize_axis_tuple(axis, x.ndim)
    if len(axes) == 1:
        y = abs(x)
        kw = dict(axis=axes[0], keepdims=keepdims)
        if ord == np.inf:
            return y.max(**kw)
        if ord == -np.inf:
            return y.min(**kw)
        if ord == 0:
            return (x != 0).astype(x.dtype.component).sum(**kw)
        if ord == 1:
            return y.sum(**kw)
        if ord in (2, None):
            return np.sqrt((y**2).sum(**kw))
        if isinstance(ord, str):
            raise ValueError("invalid order for vectors")
        return (y**ord).sum(**kw) ** (1.0 / ord)
    if len(axes) != 2:
        raise ValueError("improper number of dimensions to norm")
    a = np._manipulation.moveaxis(x, axes, (-2, -1))
    if ord in (None, "fro", "f"):
        v = np.sqrt((abs(a) ** 2).sum(axis=(-2, -1)))
    elif ord in (1, -1, np.inf, -np.inf):
        sums = abs(a).sum(axis=-2 if abs(ord) == 1 else -1)
        v = sums.max(axis=-1) if ord > 0 else sums.min(axis=-1)
    elif ord in (2, -2, "nuc"):
        s = svdvals(a)
        v = s.sum(axis=-1) if ord == "nuc" else s[..., 0 if ord == 2 else -1]
    else:
        raise ValueError("invalid matrix norm")
    if keepdims:
        return np.asarray(v).reshape(
            tuple(1 if k in axes else d for k, d in enumerate(x.shape))
        )
    return v


def cond(x, p=None):
    x = _input(x)
    if not x.size:
        raise LinAlgError("condition number is undefined for empty arrays")
    if p in (None, 2, -2):
        s = svdvals(x)
        with np.errstate(all="ignore"):
            ratio = s[..., -1] / s[..., 0] if p == -2 else s[..., 0] / s[..., -1]
        return np.asarray(np.where(np.isnan(ratio), np.inf, ratio))[()]
    try:
        return norm(x, p, axis=(-2, -1)) * norm(inv(x), p, axis=(-2, -1))
    except LinAlgError:
        return np.float64(np.inf)
