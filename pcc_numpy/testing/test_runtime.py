"""Smoke tests shipped with the pure Python wheel."""

import unittest
from .. import arange, array, einsum, where
from . import assert_array_equal


class InstalledTests(unittest.TestCase):
    def test_storage_and_contraction(self):
        x = arange(6).reshape(2, 3)
        y = x[:, ::-1]
        y[0, 0] = 8
        assert_array_equal(x, [[0, 1, 8], [3, 4, 5]])
        assert_array_equal(einsum("ik,jk->ij", x, x), [[65, 44], [44, 50]])

    def test_broadcast(self):
        assert_array_equal(where([True, False], array([3, 4]), -1), [3, -1])
