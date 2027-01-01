"""Sampling algorithms shared by modern and legacy Python streams.

The distribution algorithms follow NumPy 2.4.4 random/src/distributions
and random/src/legacy. See licenses/NUMPY-RANDOM.txt and licenses/NUMPY.txt.
"""

import operator
import sys
from ._elementary import signbit, exp, expm1, log, log1p, sqrt, pi, sincos
from ._layout import normalize_shape

np = sys.modules[__package__]


def _sample(fn, size, dt, *params):
    if size is None and all(type(x) in (int, float, bool) for x in params):
        return fn(*params)
    if all(np.ndim(x) == 0 for x in params):
        scalars = tuple(x.item() if hasattr(x, "item") else x for x in params)
        if size is None:
            return fn(*scalars)
        out = np.empty(size, dt)
        for i in range(out.size):
            out._storage[i] = out.dtype.convert(fn(*scalars))
        return out
    args = [np.asarray(p) for p in params]
    shape = (
        np.broadcast_shapes(*(a.shape for a in args))
        if size is None
        else normalize_shape(size)
    )
    views = [np.broadcast_to(a, shape) for a in args]
    out = np.empty(shape, dt)
    for k in np.ndindex(shape):
        out[k] = fn(*(v.item(*k) if k else v.item() for v in views))
    return out


def _check_out(dtype, out, size):
    dt = np.dtype(dtype)
    if dt.char not in "fd":
        raise TypeError("expected float32 or float64")
    if out is None:
        return size
    if not isinstance(out, np.ndarray) or dt != out.dtype:
        raise TypeError("out dtype mismatch")
    if not (
        (out.flags.c_contiguous or out.flags.f_contiguous)
        and out.flags.aligned
        and out.flags.writeable
    ):
        raise ValueError("output must be contiguous, writable and aligned")
    if size is not None and normalize_shape(size) != out.shape:
        raise ValueError("size must match out.shape")
    return out.shape


class Distributions:
    _poisson_lam_max = float(2**63 - 1) - 10 * sqrt(2**63 - 1)
    _legacy_stream = False

    def bytes(self, length):
        n = operator.index(length)
        if n < 0:
            raise ValueError("negative byte count")
        return b"".join(
            self.bit_generator._u32().to_bytes(4, "little") for _ in range((n + 3) // 4)
        )[:n]

    def _gamma(self, shape):
        if signbit(shape):
            raise ValueError("negative shape")
        if not shape:
            return 0.0
        if shape == 1:
            return self._ziggurat(False)
        if shape < 1:
            while True:
                u, v = self._unit(), self._ziggurat(False)
                if u <= 1 - shape:
                    x = u ** (1 / shape)
                    if x <= v:
                        return x
                else:
                    y = -log((1 - u) / shape)
                    x = (1 - shape + shape * y) ** (1 / shape)
                    if x <= v + y:
                        return x
        d = shape - 1 / 3
        c = 1 / sqrt(9 * d)
        while True:
            x = self.normal()
            v = 1 + c * x
            if v <= 0:
                continue
            v = v * v * v
            u = self._unit()
            if u < 1 - 0.0331 * x**4 or log(u) < 0.5 * x * x + d * (1 - v + log(v)):
                return d * v

    def standard_gamma(self, shape, size=None, dtype=float, out=None):
        size = _check_out(dtype, out, size)
        result = _sample(
            self._gamma,
            size,
            dtype,
            shape,
        )
        if out is None:
            return result
        out[...] = result
        return out

    def gamma(self, shape, scale=1.0, size=None):
        def draw(a, b):
            b = _scale(b)
            return self._gamma(a) * b

        return _sample(draw, size, float, shape, scale)

    def beta(self, a, b, size=None):
        def draw(a, b):
            if a <= 0 or b <= 0:
                raise ValueError("shape must be positive")
            if max(a, b) <= 1:
                if max(a, b) < 3e-103 and not self._legacy_stream:
                    return float(self._unit() * (a + b) < a)
                # Johnk's algorithm. If either power underflows, normalize
                # their logarithms by the larger one before taking the ratio.
                while True:
                    u, v = self._unit(), self._unit()
                    x, y = u ** (1 / a), v ** (1 / b)
                    if x + y > 1 or not u and not v:
                        continue
                    if x and y or self._legacy_stream and x + y:
                        return x / (x + y)
                    delta = log(u) / a - log(v) / b
                    if delta > 0:
                        return exp(-log1p(exp(-delta)))
                    return exp(delta - log1p(exp(delta)))
            x, y = self._gamma(a), self._gamma(b)
            return x / (x + y)

        return _sample(draw, size, float, a, b)

    def chisquare(self, df, size=None):
        return _sample(lambda d: 2 * self._gamma(_positive(d) * 0.5), size, float, df)

    def standard_t(self, df, size=None):
        return _sample(
            lambda d: self.normal() * sqrt(d / self.chisquare(d)), size, float, df
        )

    def f(self, dfnum, dfden, size=None):
        return _sample(
            lambda a, b: self.chisquare(a) * b / (self.chisquare(b) * a),
            size,
            float,
            dfnum,
            dfden,
        )

    def noncentral_chisquare(self, df, nonc, size=None):
        def draw(d, z):
            d = _positive(d)
            if z < 0:
                raise ValueError("negative noncentrality")
            if not z:
                return self.chisquare(d)
            if d > 1:
                chi = self.chisquare(d - 1)
                x = self.normal() + sqrt(z)
                return chi + x * x
            if z != z:
                self.chisquare(d)
                return z
            return self.chisquare(d + 2 * self.poisson(z * 0.5))

        return _sample(draw, size, float, df, nonc)

    def noncentral_f(self, dfnum, dfden, nonc, size=None):
        return _sample(
            lambda a, b, z: (
                self.noncentral_chisquare(a, z) * b / (self.chisquare(b) * a)
            ),
            size,
            float,
            dfnum,
            dfden,
            nonc,
        )

    def geometric(self, p, size=None):
        def draw(p):
            if not 0 < p <= 1:
                raise ValueError("invalid probability")
            if p >= 1 / 3:
                u = self._unit()
                prob = threshold = p
                k = 1
                while u > threshold and prob:
                    prob *= 1 - p
                    threshold += prob
                    k += 1
                return k
            return min(2**63 - 1, 1 + int(-self._ziggurat(False) / log1p(-p)))

        return _sample(draw, size, int, p)

    def binomial(self, n, p, size=None):
        def draw(trials, prob):
            if trials < 0 or not 0 <= prob <= 1:
                raise ValueError("invalid binomial parameters")
            trials = int(trials)
            if not self._legacy_stream and (not trials or not prob):
                return 0
            r = min(prob, 1 - prob)
            q = 1 - r
            mean = trials * r
            if mean <= 30:
                # Invert the CDF using the ratio of neighboring probabilities.
                # RandomState consumes a uniform even for zero-trial draws.
                start = exp(trials * log(q))
                upper = min(trials, int(mean + 10 * sqrt(1 + mean * q)))
                while True:
                    u = self._unit()
                    mass = start
                    for k in range(upper + 1):
                        if u <= mass:
                            return trials - k if prob > 0.5 else k
                        u -= mass
                        mass *= ((trials - k) * r) / ((k + 1) * q)
            k = self._binomial_btpe(trials, r)
            return trials - k if prob > 0.5 else k

        return _sample(draw, size, int, n, p)

    def _binomial_btpe(self, n, p):
        """Binomial triangle, parallelogram and exponential tail proposals."""
        q = 1 - p
        center = (n + 1) * p
        m = int(center)
        half = int(2.195 * sqrt(n * p * q) - 4.6 * q) + 0.5
        mid = m + 0.5
        left, right = mid - half, mid + half
        height = 0.134 + 20.5 / (15.3 + m)
        a = (center - left) / (center - left * p)
        b = (right - center) / (right * q)
        lrate = a * (1 + a / 2)
        rrate = b * (1 + b / 2)
        shoulder = half * (1 + 2 * height)
        tail = shoulder + height / lrate
        area = tail + height / rrate
        while True:
            u, v = area * self._unit(), self._unit()
            if u <= half:
                return int(mid + u - half * v)
            if u <= shoulder:
                x = left + (u - half) / height
                v = v * height + 1 - abs(mid - x) / half
                if v > 1:
                    continue
                k = int(x)
            elif not v:
                continue
            elif u <= tail:
                x = left + log(v) / lrate
                if x < 0:
                    continue
                k = int(x)
                v *= lrate * (u - shoulder)
            else:
                k = int(right - log(v) / rrate)
                if k > n:
                    continue
                v *= rrate * (u - tail)
            if abs(k - m) <= 20:
                ratio = 1.0
                for j in range(min(k, m) + 1, max(k, m) + 1):
                    ratio *= (n - j + 1) * p / (j * q)
                if v <= (ratio if k >= m else 1 / ratio):
                    return k
            else:
                log_ratio = (
                    _log_factorial(m)
                    - _log_factorial(k)
                    + _log_factorial(n - m)
                    - _log_factorial(n - k)
                    + (k - m) * log(p / q)
                )
                if v == 0 or log(v) <= log_ratio:
                    return k

    def negative_binomial(self, n, p, size=None):
        return _sample(
            lambda n, p: self.poisson(self.gamma(_positive(n), (1 - p) / _positive(p))),
            size,
            int,
            n,
            p,
        )

    def poisson(self, lam=1.0, size=None):
        def draw(lam):
            if lam < 0 or not lam <= self._poisson_lam_max:
                raise ValueError("invalid rate")
            if lam == 0:
                return 0
            if lam < 10:
                threshold = exp(-lam)
                n = 0
                t = self._unit()
                while t > threshold:
                    n += 1
                    t *= self._unit()
                return n
            # Hoermann transformed rejection.
            b = 0.931 + 2.53 * sqrt(lam)
            a = -0.059 + 0.02483 * b
            while True:
                u, v = self._unit() - 0.5, self._unit()
                us = 0.5 - abs(u)
                if us == 0:
                    continue
                k = int(((2 * a / us + b) * u + lam + 0.43) // 1)
                if us >= 0.07 and v <= 0.9277 - 3.6224 / (b - 2):
                    return k
                if k < 0 or (us < 0.013 and v > us):
                    continue
                if log(
                    v * (1.1239 + 1.1328 / (b - 3.4)) / (a / (us * us) + b)
                ) <= -lam + k * log(lam) - _log_factorial(k):
                    return k

        return _sample(draw, size, int, lam)

    def hypergeometric(self, ngood, nbad, nsample, size=None):
        def scalar(value):
            return (
                int(value)
                if isinstance(value, np.ndarray) and not value.ndim
                else value
            )

        ngood, nbad, nsample = map(scalar, (ngood, nbad, nsample))

        def draw(g, b, n):
            g, b, n = int(g), int(b), int(n)
            if min(g, b, n) < 0 or n > g + b or self._legacy_stream and not n:
                raise ValueError("invalid population or draw count")
            if not self._legacy_stream and max(g, b) >= 10**9:
                raise ValueError("ngood and nbad must be less than 1000000000")
            if not n or not g:
                return 0
            total = g + b
            take = min(n, total - n)
            if self._legacy_stream and n <= 10:
                minority = min(g, b)
                picked = 0
                for i in range(n):
                    if picked == minority:
                        break
                    picked += int(self._unit() + (minority - picked) / (total - i))
                return n - picked if g > b else picked
            if not self._legacy_stream and take < 10:
                remain = g
                for j in range(take):
                    count = total - j
                    if not remain:
                        break
                    if remain == count:
                        remain -= take - j
                        break
                    mask = (1 << (count - 1).bit_length()) - 1
                    while True:
                        word = self.bit_generator._u32() & mask
                        if word < count:
                            break
                    remain -= word < remain
                return remain if n > take else g - remain
            if not take or not b:
                return min(n, g)
            # Stadlober ratio-of-uniforms sampler. Reduce both symmetries,
            # then express acceptance relative to the mode in log space.
            small, large = sorted((g, b))
            p = small / total
            mu = take * p + 0.5
            variance = (
                (total - take)
                * (n if self._legacy_stream else take)
                * p
                * (1 - p)
                / (total - 1)
            )
            scale = sqrt(variance + 0.5)
            width = 1.7155277699214135 * scale + 0.8989161620588988
            bound = min(take + 1, small + 1, int(mu + 16 * scale))

            def denominator(k):
                return (
                    _log_factorial(k)
                    + _log_factorial(small - k)
                    + _log_factorial(take - k)
                    + _log_factorial(large - take + k)
                )

            peak = denominator((take + 1) * (small + 1) // (total + 2))
            while True:
                u, v = self._unit(), self._unit()
                if not u:
                    continue
                x = mu + width * (v - 0.5) / u
                if 0 <= x < bound:
                    k = int(x)
                    if 2 * log(u) <= peak - denominator(k):
                        break
            if g > b:
                k = take - k
            return g - k if take != n else k

        return _sample(draw, size, int, ngood, nbad, nsample)

    def zipf(self, a, size=None):
        def draw(a):
            if not a > 1:
                raise ValueError("exponent must exceed one")
            if a >= 1025:
                return 1
            exponent = a - 1
            b = 2.0**exponent
            # The inverse transform outside this interval cannot fit int64.
            low = (2**63 - 1) ** (-exponent)
            while True:
                u, v = self._unit(), self._unit()
                # Avoid double rounding the reduced interval near 1 on
                # platforms which fuse this multiply-add in the reference.
                t = (
                    1 - u * (1 - low)
                    if sys.platform == "darwin" and low >= 0.5
                    else u * low + (1 - u)
                )
                x = int(t ** (-1 / exponent))
                if not 1 <= x < 2**63:
                    continue
                t = (1 + 1 / x) ** exponent
                if v * x * (t - 1) / (b - 1) <= t / b:
                    return x

        return _sample(draw, size, int, a)

    def logseries(self, p, size=None):
        def draw(p):
            if not 0 <= p < 1:
                raise ValueError("invalid probability")
            v = self._unit()
            if v >= p:
                return 1
            q = 1 - exp(log1p(-p) * self._unit())
            if 0 < v <= q * q:
                return 1 + int(log(v) / log(q))
            return 1 if v > q else 2

        return _sample(draw, size, int, p)

    def standard_exponential(self, size=None, dtype=float, method="zig", out=None):
        if method not in ("zig", "inv"):
            raise ValueError("invalid method")
        dt = np.dtype(dtype)
        size = _check_out(dt, out, size)
        result = _sample(
            lambda: (
                -log1p(-self._unit())
                if method == "inv"
                else self._ziggurat(False, dt.char == "f")
            ),
            size,
            dtype,
        )
        if out is None:
            return result
        out[...] = result
        return out

    def standard_cauchy(self, size=None):
        return _sample(lambda: self.normal() / self.normal(), size, float)

    def gumbel(self, loc=0.0, scale=1.0, size=None):
        return _sample(
            lambda l, s: l - _scale(s) * log(-log1p(-self._unit())),
            size,
            float,
            loc,
            scale,
        )

    def laplace(self, loc=0.0, scale=1.0, size=None):
        def draw(l, s):
            v = self._unit() - 0.5
            return l + _scale(s) * (-1 if v > 0 else 1) * log1p(-2 * abs(v))

        return _sample(draw, size, float, loc, scale)

    def logistic(self, loc=0.0, scale=1.0, size=None):
        def draw(l, s):
            u = self._unit()
            return l + _scale(s) * (log(u) - log1p(-u))

        return _sample(draw, size, float, loc, scale)

    def lognormal(self, mean=0.0, sigma=1.0, size=None):
        return _sample(lambda a, b: exp(self.normal(a, b)), size, float, mean, sigma)

    def pareto(self, a, size=None):
        return _sample(
            lambda a: expm1(self.exponential() / _positive(a)), size, float, a
        )

    def power(self, a, size=None):
        return _sample(
            lambda a: (-expm1(-self.exponential())) ** (1 / _positive(a)),
            size,
            float,
            a,
        )

    def rayleigh(self, scale=1.0, size=None):
        return _sample(
            lambda s: _scale(s) * sqrt(2 * self.exponential()), size, float, scale
        )

    def triangular(self, left, mode, right, size=None):
        def draw(a, b, c):
            if not a <= b <= c or a == c:
                raise ValueError("invalid triangle")
            u = self._unit()
            if u < (b - a) / (c - a):
                return a + sqrt(u * (b - a) * (c - a))
            return c - sqrt((1 - u) * (c - b) * (c - a))

        return _sample(draw, size, float, left, mode, right)

    def vonmises(self, mu, kappa, size=None):
        def draw(mu, k):
            if k < 0:
                raise ValueError("negative concentration")
            if k != k:
                return k
            if k < 1.0e-8:
                return (2 * self._unit() - 1) * pi
            if k > (1.0e12 if self._legacy_stream else 1.0e6):
                return (self.normal(mu, 1 / sqrt(k)) + pi) % (2 * pi) - pi
            if k < 1.0e-5:
                r = 1 / k + k
            else:
                a = 1 + sqrt(1 + 4 * k * k)
                b = (a - sqrt(2 * a)) / (2 * k)
                r = (1 + b * b) / (2 * b)
            while True:
                z = sincos(pi * self._unit())[1]
                f = (1 + r * z) / (r + z)
                c = k * (r - f)
                u = self._unit()
                if u <= c * (2 - c) or u and c > 0 and log(c / u) + 1 >= c:
                    break
            from ._wide_math import inverse_sine

            theta = inverse_sine(f, True)
            result = mu + (theta if self._unit() >= 0.5 else -theta)
            reduced = (abs(result) + pi) % (2 * pi) - pi
            return -reduced if result < 0 else reduced

        return _sample(draw, size, float, mu, kappa)

    def wald(self, mean, scale, size=None):
        def draw(m, s):
            t = _positive(m) * self.normal() ** 2 / (2 * _positive(s))
            x = m / (1 + t + sqrt(t * (2 + t)))
            return x if self._unit() <= m / (m + x) else m * m / x

        return _sample(draw, size, float, mean, scale)

    def weibull(self, a, size=None):
        return _sample(
            lambda a: self.exponential() ** (1 / _positive(a)) if _scale(a) else 0.0,
            size,
            float,
            a,
        )

    def dirichlet(self, alpha, size=None):
        alpha = np.asarray(alpha, float)
        if alpha.ndim != 1 or np.any(alpha < 0) or not np.any(alpha > 0):
            raise ValueError("invalid concentrations")
        shape = () if size is None else normalize_shape(size)
        a = self.standard_gamma(alpha, size=shape + alpha.shape)
        return a / a.sum(axis=-1, keepdims=True)

    def multinomial(self, n, pvals, size=None):
        p = np.asarray(pvals, float)
        n = np.asarray(n)
        if not p.ndim:
            raise TypeError("pvals must be a 1-d sequence")
        if self._legacy_stream and p.ndim != 1:
            raise ValueError("pvals must be a 1-d sequence")
        if (
            np.any(p < 0)
            or np.any(p > 1)
            or np.any(p[..., :-1].sum(axis=-1) > 1.0 + 1.0e-12)
        ):
            raise ValueError(
                "invalid probabilities after the pvals array is cast to 64-bit floating point"
            )
        if np.any(n < 0):
            raise ValueError("negative sample count")
        shape = (
            np.broadcast_shapes(p.shape[:-1], n.shape)
            if size is None
            else normalize_shape(size)
        )
        p = np.broadcast_to(p, shape + (p.shape[-1],))
        n = np.broadcast_to(n, shape)
        result = np.empty(p.shape, int)
        if not p.shape[-1]:
            return result
        if not any(p._strides[:-1]) and not any(n._strides) and result.size:
            # Reuse a single probability vector over the sample batch.
            # Write rows in draw order without creating per-row array views.
            idx = (0,) * len(shape)
            trials = int(n[idx])
            weights = p[idx].tolist()
            width = len(weights)
            remaining, ratios = 1.0, []
            for prob in weights[:-1]:
                ratios.append(min(prob / remaining, 1.0) if remaining > 0 else 0.0)
                remaining -= prob
            data = result._storage
            for start in range(0, result.size, width):
                total = trials
                for j, ratio in enumerate(ratios):
                    if not total:
                        break
                    draw = self.binomial(total, ratio)
                    data[start + j] = draw
                    total -= draw
                data[start + width - 1] = total
            return result
        for idx in np.ndindex(shape):
            total = int(n[idx])
            remaining = 1.0
            for i, prob in enumerate(p[idx].tolist()[:-1]):
                count = (
                    self.binomial(total, min(prob / remaining, 1))
                    if remaining > 0 and total
                    else 0
                )
                result[idx + (i,)] = count
                total -= count
                remaining -= prob
            result[idx + (-1,)] = total
        return result

    def multivariate_hypergeometric(
        self, colors, nsample, size=None, method="marginals"
    ):
        colors = np.asarray(colors)
        total = int(colors.sum())
        if (
            method not in ("marginals", "count")
            or colors.ndim != 1
            or np.any(colors < 0)
            or not 0 <= nsample <= total
        ):
            raise ValueError("invalid sample parameters")
        shape = () if size is None else normalize_shape(size)
        out = np.empty(shape + colors.shape, int)
        for idx in np.ndindex(shape):
            n, m = nsample, total
            for j, color in enumerate(colors.tolist()):
                v = self.hypergeometric(color, m - color, n)
                m -= color
                n -= v
                out[idx + (j,)] = v
        return out

    def multivariate_normal(
        self, mean, cov, size=None, check_valid="warn", tol=1e-8, *, method="svd"
    ):
        import warnings

        mean, cov = np.asarray(mean, float), np.asarray(cov, float)
        if mean.ndim != 1 or cov.shape != (mean.size, mean.size):
            raise ValueError("incompatible mean and covariance")
        if check_valid not in ("warn", "raise", "ignore"):
            raise ValueError("invalid check_valid")
        if method == "cholesky":
            factor = np.linalg.cholesky(cov)
        elif method in ("eigh", "svd"):
            if method == "eigh":
                s, u = np.linalg.eigh(cov)
            else:
                u, s, _ = np.linalg.svd(cov)
            factor = u * np.sqrt(abs(s))
            if check_valid != "ignore" and not np.allclose(
                factor @ factor.T, cov, rtol=tol, atol=tol
            ):
                if check_valid == "raise":
                    raise ValueError("covariance is not positive semidefinite")
                warnings.warn(
                    "covariance is not positive semidefinite",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            raise ValueError("unsupported decomposition")
        shape = () if size is None else normalize_shape(size)
        return self.normal(size=shape + mean.shape) @ factor.T + mean

    def permuted(self, x, axis=None, out=None):
        a = np.asarray(x)
        if out is None:
            out = a.copy()
        else:
            out[...] = a
        if axis is None:
            vals = out.flatten()
            self.shuffle(vals)
            out[...] = vals.reshape(a.shape)
        else:
            v = np.moveaxis(out, axis, -1)
            for idx in np.ndindex(v.shape[:-1]):
                self.shuffle(v[idx])
        return out


def _positive(v):
    if not v > 0:
        raise ValueError("parameter must be positive")
    return v


def _scale(v):
    if signbit(v):
        raise ValueError("negative scale")
    return v


def _log_factorial(n):
    if n < 12:
        return sum(log(x) for x in range(2, n + 1))
    t = 1.0 / n
    return (
        (n + 0.5) * log(n)
        - n
        + 0.9189385332046727
        + t * (1 / 12 - t * t * (1 / 360 - t * t / 1260))
    )
