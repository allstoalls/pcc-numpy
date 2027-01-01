"""Exact Python fractions for custom scalar and view protocol tests."""

from fractions import Fraction

from .._scalars import generic


class rational(Fraction, generic):
    """A rational scalar with Python object storage."""

    _object_scalar = True

    def item(self):
        return Fraction(self.numerator, self.denominator)
