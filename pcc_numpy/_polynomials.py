# Adapted from NumPy 2.4.4, numpy/lib/_polynomial_impl.py. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import re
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
        if all(not x.item(i, j) for i in range(n) for j in range(n) if i != j):
            return poly(x.diagonal())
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
    coeff = [1 if x.dtype.kind == "O" else 1.0]
    for root in x.tolist():
        coeff = (
            [coeff[0]]
            + [coeff[k] - root * coeff[k - 1] for k in range(1, len(coeff))]
            + [-root * coeff[-1]]
        )
    if x.dtype.kind == "c":
        from collections import Counter

        roots = x.tolist()
        if Counter(roots) == Counter(z.conjugate() for z in roots):
            coeff = [v.real for v in coeff]
    return array(coeff, dtype=object if x.dtype.kind == "O" else None)


def roots(p):
    x = atleast_1d(p)
    if x.ndim != 1:
        raise ValueError("coefficients must be one-dimensional")
    a = x.tolist()
    if not all(abs(z) < float("inf") for z in a):
        raise NX.linalg.LinAlgError("Array must not contain infs or NaNs")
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


_poly_mat = re.compile(r"\*\*([0-9]*)")


def _raise_power(astr, wrap=70):
    n = 0
    line1 = ""
    line2 = ""
    output = " "
    while True:
        mat = _poly_mat.search(astr, n)
        if mat is None:
            break
        span = mat.span()
        power = mat.groups()[0]
        partstr = astr[n : span[0]]
        n = span[1]
        toadd2 = partstr + " " * (len(power) - 1)
        toadd1 = " " * (len(partstr) - 1) + power
        if (len(line2) + len(toadd2) > wrap) or (len(line1) + len(toadd1) > wrap):
            output += line1 + "\n" + line2 + "\n "
            line1 = toadd1
            line2 = toadd2
        else:
            line2 += partstr + " " * (len(power) - 1)
            line1 += " " * (len(partstr) - 1) + power
    output += line1 + "\n" + line2
    return output + astr[n:]


class poly1d:
    """
    A one-dimensional polynomial class.

    .. note::
       This forms part of the old polynomial API. Since version 1.4, the
       new polynomial API defined in `numpy.polynomial` is preferred.
       A summary of the differences can be found in the
       :doc:`transition guide </reference/routines.polynomials>`.

    A convenience class, used to encapsulate "natural" operations on
    polynomials so that said operations may take on their customary
    form in code (see Examples).

    Parameters
    ----------
    c_or_r : array_like
        The polynomial's coefficients, in decreasing powers, or if
        the value of the second parameter is True, the polynomial's
        roots (values where the polynomial evaluates to 0).  For example,
        ``poly1d([1, 2, 3])`` returns an object that represents
        :math:`x^2 + 2x + 3`, whereas ``poly1d([1, 2, 3], True)`` returns
        one that represents :math:`(x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x -6`.
    r : bool, optional
        If True, `c_or_r` specifies the polynomial's roots; the default
        is False.
    variable : str, optional
        Changes the variable used when printing `p` from `x` to `variable`
        (see Examples).

    Examples
    --------
    >>> import numpy as np

    Construct the polynomial :math:`x^2 + 2x + 3`:

    >>> import numpy as np

    >>> p = np.poly1d([1, 2, 3])
    >>> print(np.poly1d(p))
       2
    1 x + 2 x + 3

    Evaluate the polynomial at :math:`x = 0.5`:

    >>> p(0.5)
    4.25

    Find the roots:

    >>> p.r
    array([-1.+1.41421356j, -1.-1.41421356j])
    >>> p(p.r)
    array([ -4.44089210e-16+0.j,  -4.44089210e-16+0.j]) # may vary

    These numbers in the previous line represent (0, 0) to machine precision

    Show the coefficients:

    >>> p.c
    array([1, 2, 3])

    Display the order (the leading zero-coefficients are removed):

    >>> p.order
    2

    Show the coefficient of the k-th power in the polynomial
    (which is equivalent to ``p.c[-(i+1)]``):

    >>> p[1]
    2

    Polynomials can be added, subtracted, multiplied, and divided
    (returns quotient and remainder):

    >>> p * p
    poly1d([ 1,  4, 10, 12,  9])

    >>> (p**3 + 4) / p
    (poly1d([ 1.,  4., 10., 12.,  9.]), poly1d([4.]))

    ``asarray(p)`` gives the coefficient array, so polynomials can be
    used in all functions that accept arrays:

    >>> p**2 # square of polynomial
    poly1d([ 1,  4, 10, 12,  9])

    >>> np.square(p) # square of individual coefficients
    array([1, 4, 9])

    The variable used in the string representation of `p` can be modified,
    using the `variable` parameter:

    >>> p = np.poly1d([1,2,3], variable='z')
    >>> print(p)
       2
    1 z + 2 z + 3

    Construct a polynomial from its roots:

    >>> np.poly1d([1, 2], True)
    poly1d([ 1., -3.,  2.])

    This is the same polynomial as obtained by:

    >>> np.poly1d([1, -1]) * np.poly1d([1, -2])
    poly1d([ 1, -3,  2])

    """

    __hash__ = None

    @property
    def coeffs(self):
        """The polynomial coefficients"""
        return self._coeffs

    @coeffs.setter
    def coeffs(self, value):
        # allowing this makes p.coeffs *= 2 legal
        if value is not self._coeffs:
            raise AttributeError("Cannot set attribute")

    @property
    def variable(self):
        """The name of the polynomial variable"""
        return self._variable

    # calculated attributes
    @property
    def order(self):
        """The order or degree of the polynomial"""
        return len(self._coeffs) - 1

    @property
    def roots(self):
        """The roots of the polynomial, where self(x) == 0"""
        return roots(self._coeffs)

    # our internal _coeffs property need to be backed by __dict__['coeffs'] for
    # scipy to work correctly.
    @property
    def _coeffs(self):
        return self.__dict__["coeffs"]

    @_coeffs.setter
    def _coeffs(self, coeffs):
        self.__dict__["coeffs"] = coeffs

    # alias attributes
    r = roots
    c = coef = coefficients = coeffs
    o = order

    def __init__(self, c_or_r, r=False, variable=None):
        if isinstance(c_or_r, poly1d):
            self._variable = c_or_r._variable
            self._coeffs = c_or_r._coeffs

            if set(c_or_r.__dict__) - set(self.__dict__):
                msg = (
                    "In the future extra properties will not be copied "
                    "across when constructing one poly1d from another"
                )
                warnings.warn(msg, FutureWarning, stacklevel=2)
                self.__dict__.update(c_or_r.__dict__)

            if variable is not None:
                self._variable = variable
            return
        if r:
            c_or_r = poly(c_or_r)
        c_or_r = atleast_1d(c_or_r)
        if c_or_r.ndim > 1:
            raise ValueError("Polynomial must be 1d only.")
        c_or_r = NX.trim_zeros(c_or_r, trim="f")
        if len(c_or_r) == 0:
            c_or_r = NX.array([0], dtype=c_or_r.dtype)
        self._coeffs = c_or_r
        if variable is None:
            variable = "x"
        self._variable = variable

    def __array__(self, t=None, copy=None):
        if t:
            return NX.asarray(self.coeffs, t, copy=copy)
        else:
            return NX.asarray(self.coeffs, copy=copy)

    def __repr__(self):
        vals = repr(self.coeffs)
        vals = vals[6:-1]
        return f"poly1d({vals})"

    def __len__(self):
        return self.order

    def __str__(self):
        thestr = "0"
        var = self.variable

        # Remove leading zeros
        coeffs = self.coeffs[NX.logical_or.accumulate(self.coeffs != 0)]
        N = len(coeffs) - 1

        def fmt_float(q):
            s = f"{q:.4g}"
            s = s.removesuffix(".0000")
            return s

        for k, coeff in enumerate(coeffs):
            if not NX.iscomplex(coeff):
                coefstr = fmt_float(NX.real(coeff))
            elif NX.real(coeff) == 0:
                coefstr = f"{fmt_float(NX.imag(coeff))}j"
            else:
                coefstr = (
                    f"({fmt_float(NX.real(coeff))} + {fmt_float(NX.imag(coeff))}j)"
                )

            power = N - k
            if power == 0:
                if coefstr != "0":
                    newstr = f"{coefstr}"
                elif k == 0:
                    newstr = "0"
                else:
                    newstr = ""
            elif power == 1:
                if coefstr == "0":
                    newstr = ""
                elif coefstr == "b":
                    newstr = var
                else:
                    newstr = f"{coefstr} {var}"
            elif coefstr == "0":
                newstr = ""
            elif coefstr == "b":
                newstr = "%s**%d" % (
                    var,
                    power,
                )
            else:
                newstr = "%s %s**%d" % (coefstr, var, power)

            if k > 0:
                if newstr != "":
                    if newstr.startswith("-"):
                        thestr = f"{thestr} - {newstr[1:]}"
                    else:
                        thestr = f"{thestr} + {newstr}"
            else:
                thestr = newstr
        return _raise_power(thestr)

    def __call__(self, val):
        return polyval(self.coeffs, val)

    def __neg__(self):
        return poly1d(-self.coeffs)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if NX.isscalar(other):
            return poly1d(self.coeffs * other)
        else:
            other = poly1d(other)
            return poly1d(polymul(self.coeffs, other.coeffs))

    def __rmul__(self, other):
        if NX.isscalar(other):
            return poly1d(other * self.coeffs)
        else:
            other = poly1d(other)
            return poly1d(polymul(self.coeffs, other.coeffs))

    def __add__(self, other):
        other = poly1d(other)
        return poly1d(polyadd(self.coeffs, other.coeffs))

    def __radd__(self, other):
        other = poly1d(other)
        return poly1d(polyadd(self.coeffs, other.coeffs))

    def __pow__(self, val):
        if not NX.isscalar(val) or int(val) != val or val < 0:
            raise ValueError("Power to non-negative integers only.")
        res = [1]
        for _ in range(val):
            res = polymul(self.coeffs, res)
        return poly1d(res)

    def __sub__(self, other):
        other = poly1d(other)
        return poly1d(polysub(self.coeffs, other.coeffs))

    def __rsub__(self, other):
        other = poly1d(other)
        return poly1d(polysub(other.coeffs, self.coeffs))

    def __truediv__(self, other):
        if NX.isscalar(other):
            return poly1d(self.coeffs / other)
        else:
            other = poly1d(other)
            return polydiv(self, other)

    def __rtruediv__(self, other):
        if NX.isscalar(other):
            return poly1d(other / self.coeffs)
        else:
            other = poly1d(other)
            return polydiv(other, self)

    def __eq__(self, other):
        if not isinstance(other, poly1d):
            return NotImplemented
        if self.coeffs.shape != other.coeffs.shape:
            return False
        return (self.coeffs == other.coeffs).all()

    def __ne__(self, other):
        if not isinstance(other, poly1d):
            return NotImplemented
        return not self.__eq__(other)

    def __getitem__(self, val):
        ind = self.order - val
        if val > self.order:
            return self.coeffs.dtype.type(0)
        if val < 0:
            return self.coeffs.dtype.type(0)
        return self.coeffs[ind]

    def __setitem__(self, key, val):
        ind = self.order - key
        if key < 0:
            raise ValueError("Does not support negative powers.")
        if key > self.order:
            zr = NX.zeros(key - self.order, self.coeffs.dtype)
            self._coeffs = NX.concatenate((zr, self.coeffs))
            ind = 0
        self._coeffs[ind] = val

    def __iter__(self):
        return iter(self.coeffs)

    def integ(self, m=1, k=0):
        """
        Return an antiderivative (indefinite integral) of this polynomial.

        Refer to `polyint` for full documentation.

        See Also
        --------
        polyint : equivalent function

        """
        return poly1d(polyint(self.coeffs, m=m, k=k))

    def deriv(self, m=1):
        """
        Return a derivative of this polynomial.

        Refer to `polyder` for full documentation.

        See Also
        --------
        polyder : equivalent function

        """
        return poly1d(polyder(self.coeffs, m=m))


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
