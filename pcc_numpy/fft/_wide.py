"""Mixed radix Fourier transform with integer guard bits for long double.

Use a shared binary exponent for a row. All arithmetic up to division by
the normalization factor is integer arithmetic, including the phase table.
"""

from .._extended import MANTISSA, WideComplex, _pack, decode
from .._wide_math import _BITS, _ONE, _root, phase


def _transform(x, sign, cache):
    n = len(x)
    if n <= 1:
        return x
    p = 2
    while p * p <= n and n % p:
        p += 1
    if n % p:
        p = n
    m = n // p
    if (n, sign) not in cache:
        cache[n, sign] = [phase(sign * k, n) for k in range(n)]
    table = cache[n, sign]
    parts = [_transform(x[j::p], sign, cache) for j in range(p)]
    result = []
    for k in range(n):
        real = imag = 0
        for j, part in enumerate(parts):
            a, b = part[k % m]
            c, s = table[(j * k) % n]
            real += a * c - b * s
            imag += a * s + b * c
        result.append((real >> _BITS, imag >> _BITS))
    return result


def transform(data, forward, norm, cache, precision=MANTISSA):
    """Keep input bits for both x87 and binary128. Round once per component."""
    n = len(data)
    try:
        ratios = [(v.real.as_integer_ratio(), v.imag.as_integer_ratio()) for v in data]
    except (ValueError, OverflowError):
        # Nonfinite operands require IEEE propagation.
        return None
    scale = max(d for pair in ratios for _, d in pair) * _ONE
    pairs = [(a * (scale // b), c * (scale // d)) for (a, b), (c, d) in ratios]
    spectrum = _transform(pairs, -1 if forward else 1, cache)
    if norm == "ortho":
        scale = scale * _root(n * _ONE * _ONE) >> _BITS
    elif (norm == "forward") == forward:
        scale *= n

    def component(v):
        return decode(_pack(v, scale, precision), precision)

    return [WideComplex(component(a), component(b)) for a, b in spectrum]
