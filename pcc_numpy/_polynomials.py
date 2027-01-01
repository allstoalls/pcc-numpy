# Adapted from NumPy 2.4.4, numpy/lib/_polynomial_impl.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import operator
import sys
import warnings
from ._array import array, asarray
from ._shape import atleast_1d
from ._elementary import sqrt, sincos, pi, _complex_sqrt
from ._sorting import _merge
from .exceptions import RankWarning

NX = sys.modules[__package__]


def poly(seq_of_zeros):
    x = asarray(seq_of_zeros)
    if x.ndim == 2 and x.shape[0] == x.shape[1] and x.shape[0]:
        # Faddeev-LeVerrier recurrence for the characteristic polynomial.
        n = x.shape[0]
        dt = complex if x.dtype.kind == "c" else float
        x = x.astype(dt)
        identity = NX.eye(n, dtype=dt)
        b = identity
        coeffs = [dt(1)]
        for k in range(1, n + 1):
            c = x @ b
            v = -c.trace().item() / k
            coeffs.append(v)
            b = c + identity * v
        return array(coeffs)
    if x.ndim != 1:
        raise ValueError("expected a vector or square matrix")
    if not x.size:
        return 1.0
    coeff = [1.0]
    for root in x.tolist():
        coeff = (
            [coeff[0]]
            + [coeff[k] - root * coeff[k - 1] for k in range(1, len(coeff))]
            + [-root * coeff[-1]]
        )
    if x.dtype.kind == "c" and all(v.imag == 0 for v in coeff):
        coeff = [v.real for v in coeff]
    return array(coeff)


def roots(p):
    x = atleast_1d(p)
    if x.ndim != 1:
        raise ValueError("coefficients must be one-dimensional")
    a = x.tolist()
    while a and not a[0]:
        a.pop(0)
    if len(a) < 2:
        return array([])
    trailing = 0
    while len(a) > 1 and not a[-1]:
        a.pop()
        trailing += 1
    a = [v / a[0] for v in a]
    n = len(a) - 1
    if n == 0:
        zs = []
    elif n == 1:
        zs = [-a[1]]
    elif n == 2:
        disc = _complex_sqrt(complex(a[1] * a[1] - 4 * a[2]))
        first, second = (-a[1] - disc) / 2, (-a[1] + disc) / 2
        if abs(second) > abs(first):
            first, second = second, first
        zs = [first, a[2] / first]
    else:
        # Simultaneous Aberth corrections repel nearby estimates. Always use
        # the previous complete row of estimates for each update.
        radius = 2 * max(abs(v) ** (1 / i) for i, v in enumerate(a[1:], 1))
        zs = []
        for i in range(n):
            s, c = sincos(2 * pi * (i + 0.25) / n)
            zs.append(radius * complex(c, s))
        for _ in range(256):
            new = []
            done = True
            for i, z in enumerate(zs):
                y, dy = 1, 0
                for coef in a[1:]:
                    dy, y = dy * z + y, y * z + coef
                divisor = dy - y * sum(
                    1 / (z - w) for j, w in enumerate(zs) if j != i and z != w
                )
                step = y / divisor if divisor else 0
                new.append(z - step)
                if abs(step) > 2e-15 * (1 + abs(z)):
                    done = False
            zs = new
            if done:
                break
        zs = [zs[i] for i in _merge([(-abs(z), -z.imag) for z in zs])]
    zs.extend([0.0] * trailing)
    if x.dtype.kind != "c" and all(abs(z.imag) < 1e-12 * (1 + abs(z)) for z in zs):
        zs = [z.real for z in zs]
    return array(zs)


class poly1d:
    def __init__(self, c_or_r, r=False, variable=None):
        if isinstance(c_or_r, poly1d):
            variable = variable or c_or_r.variable
            c_or_r = c_or_r.coeffs
        c = atleast_1d(poly(c_or_r) if r else c_or_r)
        if c.ndim != 1:
            raise ValueError("polynomial coefficients must form a vector")
        c = NX.trim_zeros(c, "f")
        self.coeffs = c if c.size else array([0])
        self.variable = variable or "x"

    @property
    def order(self):
        return self.coeffs.size - 1

    @property
    def roots(self):
        return roots(self.coeffs)

    @property
    def coefficients(self):
        return self.coeffs

    coef = c = coefficients
    r = roots
    o = order

    def __len__(self):
        return self.order

    def __array__(self, dtype=None, copy=None):
        return array(self.coeffs, dtype, copy=copy)

    def __iter__(self):
        return iter(self.coeffs)

    def __call__(self, x):
        return polyval(self.coeffs, x)

    def __repr__(self):
        return f"poly1d({self.coeffs.tolist()!r})"

    def __str__(self):
        terms = []
        for i, c in enumerate(self.coeffs.tolist()):
            if c:
                power = self.order - i
                terms.append(
                    str(c)
                    + (f" {self.variable}" if power else "")
                    + (f"^{power}" if power > 1 else "")
                )
        return " + ".join(terms).replace("+ -", "- ") or "0"

    def __getitem__(self, k):
        return self.coeffs[self.order - k] if 0 <= k <= self.order else 0

    def __setitem__(self, k, v):
        if k < 0:
            raise ValueError("negative polynomial power")
        if k > self.order:
            self.coeffs = NX.concatenate(
                (NX.zeros(k - self.order, self.coeffs.dtype), self.coeffs)
            )
        self.coeffs[self.order - k] = v

    def __neg__(self):
        return poly1d(-self.coeffs)

    def __pos__(self):
        return self

    def __add__(self, b):
        return polyadd(self, b)

    __radd__ = __add__

    def __sub__(self, b):
        return polysub(self, b)

    def __rsub__(self, b):
        return polysub(b, self)

    def __mul__(self, b):
        return polymul(self, b)

    __rmul__ = __mul__

    def __truediv__(self, b):
        return poly1d(self.coeffs / b) if NX.isscalar(b) else polydiv(self, b)

    def __pow__(self, n):
        n = operator.index(n)
        if n < 0:
            raise ValueError("negative polynomial power")
        p = poly1d([1])
        base = self
        while n:
            if n % 2:
                p = p * base
            n //= 2
            if n:
                base = base * base
        return p

    def __eq__(self, other):
        return isinstance(other, poly1d) and NX.array_equal(self.coeffs, other.coeffs)

    def deriv(self, m=1):
        return polyder(self, m)

    def integ(self, m=1, k=None):
        return polyint(self, m, k)


def _orthogonalize(columns):
    """One-sided Jacobi SVD of a column-scaled design matrix."""
    n = len(columns)
    right = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(max(12, n * 6)):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                a, b = columns[i], columns[j]
                u = sum(abs(x) ** 2 for x in a)
                v = sum(abs(x) ** 2 for x in b)
                cross = sum(x.conjugate() * y for x, y in zip(a, b))
                if abs(cross) <= 1e-15 * sqrt(u * v):
                    continue
                phase = cross.conjugate() / abs(cross)
                tau = (v - u) / (2 * abs(cross))
                t = (1 if tau >= 0 else -1) / (abs(tau) + sqrt(1 + tau * tau))
                c = 1 / sqrt(1 + t * t)
                s = t * c
                for mat in (columns, right):
                    col1, col2 = mat[i], mat[j]
                    mat[i] = [c * x - s * y * phase for x, y in zip(col1, col2)]
                    mat[j] = [s * x + c * y * phase for x, y in zip(col1, col2)]
                changed = True
        if not changed:
            break
    return right, [sqrt(sum(abs(x) ** 2 for x in a)) for a in columns]


def polyfit(x, y, deg, rcond=None, full=False, w=None, cov=False):
    x, y = asarray(x), asarray(y)
    deg = operator.index(deg)
    if deg < 0:
        raise ValueError("degree must be non-negative")
    if x.ndim != 1 or not x.size or y.ndim not in (1, 2) or len(y) != x.size:
        raise TypeError("expected a nonempty vector and matching observations")
    n = deg + 1
    rcond = (
        x.size * NX.finfo(x.dtype if x.dtype.kind in "fc" else float).eps
        if rcond is None
        else rcond
    )
    weights = [1.0] * x.size if w is None else asarray(w, float).tolist()
    if len(weights) != x.size:
        raise TypeError("weights must match x")
    design = [
        [weight * t**p for weight, t in zip(weights, x.tolist())]
        for p in range(deg, -1, -1)
    ]
    scales = [sqrt(sum(abs(t) ** 2 for t in col)) or 1.0 for col in design]
    columns = [[v / s for v in col] for col, s in zip(design, scales)]
    basis, singular = _orthogonalize(columns)
    keep = [i for i, s in enumerate(singular) if s > rcond * max(singular)]
    rank = len(keep)
    if rank != n and not full:
        warnings.warn("Polyfit may be poorly conditioned", RankWarning, stacklevel=2)
    results, residuals = [], []
    for response in [y.tolist()] if y.ndim == 1 else y.T.tolist():
        obs = [weight * t for weight, t in zip(weights, response)]
        projection = [
            sum(t.conjugate() * v for t, v in zip(columns[i], obs)) / singular[i] ** 2
            for i in keep
        ]
        coef = [
            sum(basis[i][j] * z for i, z in zip(keep, projection)) / scales[j]
            for j in range(n)
        ]
        results.append(coef)
        if x.size > n and rank == n:
            residuals.append(
                sum(
                    abs(v - sum(t * col[k] for t, col in zip(coef, design))) ** 2
                    for k, v in enumerate(obs)
                )
            )
    answer = array(results[0]) if y.ndim == 1 else array(results).T
    if full:
        sv = [singular[i] for i in _merge([-s for s in singular])[: min(x.size, n)]]
        return answer, array(residuals), rank, array(sv), rcond
    if not cov:
        return answer
    if rank != n:
        raise NX.linalg.LinAlgError("singular design")
    if cov != "unscaled" and x.size <= n:
        raise ValueError("too few observations to scale covariance")
    matrix = array(
        [
            [
                sum(
                    basis[k][i] * basis[k][j].conjugate() / singular[k] ** 2
                    for k in keep
                )
                / (scales[i] * scales[j])
                for j in range(n)
            ]
            for i in range(n)
        ]
    )
    scale = 1 if cov == "unscaled" else array(residuals) / (x.size - n)
    return answer, (matrix * scale if y.ndim == 1 else matrix[..., None] * scale)


# numpy/lib/_polynomial_impl.py
def polyder(p, m=1):
    """Return the derivative of the specified order of a polynomial."""
    m = int(m)
    if m < 0:
        raise ValueError("Order of derivative must be positive (see polyint)")
    truepoly = isinstance(p, poly1d)
    p = NX.asarray(p)
    n = len(p) - 1
    y = p[:-1] * NX.arange(n, 0, -1)
    if m == 0:
        val = p
    else:
        val = polyder(y, m - 1)
    if truepoly:
        val = poly1d(val)
    return val


def polyint(p, m=1, k=None):
    """Return an antiderivative (indefinite integral) of a polynomial."""
    m = int(m)
    if m < 0:
        raise ValueError("Order of integral must be positive (see polyder)")
    if k is None:
        k = NX.zeros(m, float)
    k = atleast_1d(k)
    if len(k) == 1 and m > 1:
        k = k[0] * NX.ones(m, float)
    if len(k) < m:
        raise ValueError("k must be a scalar or a rank-1 array of length 1 or >m.")
    truepoly = isinstance(p, poly1d)
    p = NX.asarray(p)
    if m == 0:
        if truepoly:
            return poly1d(p)
        return p
    else:
        y = NX.concatenate((p.__truediv__(NX.arange(len(p), 0, -1)), [k[0]]))
        val = polyint(y, m - 1, k=k[1:])
        if truepoly:
            return poly1d(val)
        return val


def polyadd(a1, a2):
    """Find the sum of two polynomials."""
    truepoly = isinstance(a1, poly1d) or isinstance(a2, poly1d)
    a1 = atleast_1d(a1)
    a2 = atleast_1d(a2)
    diff = len(a2) - len(a1)
    if diff == 0:
        val = a1 + a2
    elif diff > 0:
        zr = NX.zeros(diff, a1.dtype)
        val = NX.concatenate((zr, a1)) + a2
    else:
        zr = NX.zeros(abs(diff), a2.dtype)
        val = a1 + NX.concatenate((zr, a2))
    if truepoly:
        val = poly1d(val)
    return val


def polysub(a1, a2):
    """Difference (subtraction) of two polynomials."""
    truepoly = isinstance(a1, poly1d) or isinstance(a2, poly1d)
    a1 = atleast_1d(a1)
    a2 = atleast_1d(a2)
    diff = len(a2) - len(a1)
    if diff == 0:
        val = a1 - a2
    elif diff > 0:
        zr = NX.zeros(diff, a1.dtype)
        val = NX.concatenate((zr, a1)) - a2
    else:
        zr = NX.zeros(abs(diff), a2.dtype)
        val = a1 - NX.concatenate((zr, a2))
    if truepoly:
        val = poly1d(val)
    return val


def polymul(a1, a2):
    """Find the product of two polynomials."""
    truepoly = isinstance(a1, poly1d) or isinstance(a2, poly1d)
    a1, a2 = (poly1d(a1), poly1d(a2))
    val = NX.convolve(a1, a2)
    if truepoly:
        val = poly1d(val)
    return val


def polyval(p, x):
    """Evaluate a polynomial at specific values."""
    p = NX.asarray(p)
    if isinstance(x, poly1d):
        y = 0
    else:
        x = NX.asanyarray(x)
        y = NX.zeros_like(x)
    for pv in p:
        y = y * x + pv
    return y


def polydiv(u, v):
    """Returns the quotient and remainder of polynomial division."""
    truepoly = isinstance(u, poly1d) or isinstance(v, poly1d)
    u = atleast_1d(u) + 0.0
    v = atleast_1d(v) + 0.0
    w = NX.asarray(u[0] + v[0])
    m = len(u) - 1
    n = len(v) - 1
    scale = 1.0 / v[0]
    q = NX.zeros((max(m - n + 1, 1),), w.dtype)
    r = u.astype(w.dtype)
    for k in range(m - n + 1):
        d = scale * r[k]
        q[k] = d
        r[k : k + n + 1] -= d * v
    while NX.allclose(r[0], 0, rtol=1e-14) and r.shape[-1] > 1:
        r = r[1:]
    if truepoly:
        return (poly1d(q), poly1d(r))
    return (q, r)
