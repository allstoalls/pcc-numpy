"""Exact Python fractions for custom scalar and view protocol tests."""

from fractions import Fraction

from .._scalars import generic


class rational(Fraction, generic):
    """A rational scalar with Python object storage."""

    _object_scalar = True
    _safe_from = "?bhil"
    _safe_to = "d"

    def item(self):
        return Fraction(self.numerator, self.denominator)


def test_add(a, b, out=None):
    from .. import asarray, add

    value = asarray(add(asarray(a), asarray(b)), dtype=rational)
    if out is None:
        return value[()] if not value.ndim else value
    out[...] = value
    return out


def test_add_rationals(a, b, out=None):
    from .. import asarray

    return test_add(asarray(a, dtype=rational), asarray(b, dtype=rational), out)
