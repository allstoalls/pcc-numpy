"""Check value order, stable positions and selection invariants with NumPy 2.4.4."""

import unittest
from itertools import product

import numpy as ref

import pcc_numpy as np


class OrderingComparison(unittest.TestCase):
    def check(self, actual, expected):
        if isinstance(expected, tuple):
            for a, b in zip(actual, expected, strict=True):
                self.check(a, b)
            return
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype.str, expected.dtype.str)
        self.assertEqual(
            isinstance(actual, np.ndarray), isinstance(expected, ref.ndarray)
        )
        if isinstance(expected, ref.ndarray):
            self.assertEqual(actual.strides, expected.strides)
        if expected.dtype.kind in "fc":
            ref.testing.assert_equal(actual.tolist(), expected.tolist())
        elif expected.dtype.kind in "mM":
            self.assertEqual(actual.tobytes(), expected.tobytes())
        else:
            self.assertEqual(actual.tolist(), expected.tolist())

    def test_sort_axes_and_dtypes(self):
        data = [[(i * 19 + j * 3) % 11 for i in range(23)] for j in range(4)]
        for code in "?bBhHiIlLefdFD":
            a, b = np.array(data, code), ref.array(data, code)
            for axis, kind in product(
                (None, -1, 0), ("quick", "heap", "stable", "mergesort")
            ):
                with self.subTest(dtype=code, kind=kind, axis=axis):
                    x, y = a[:, ::-1].T, b[:, ::-1].T
                    self.check(np.sort(x, axis, kind), ref.sort(y, axis, kind))
                    perm = x.argsort(axis, kind)
                    ordered = np.take_along_axis(x, perm, axis)
                    expected = ref.sort(y, axis, kind)
                    self.assertEqual(ordered.tolist(), expected.tolist())
                    if kind in ("stable", "mergesort"):
                        self.check(perm, y.argsort(axis, kind))

    def test_nan_complex_datetime_and_records(self):
        nan = float("nan")
        cases = [
            ([0.0, -0.0, nan, 1.0, nan, -ref.inf, ref.inf], "f8", None),
            (
                [
                    complex(nan, 2),
                    1 + 3j,
                    complex(2, nan),
                    1 - 4j,
                    complex(nan, nan),
                    complex(nan, 1),
                    complex(0, nan),
                ],
                "c16",
                None,
            ),
            (["2020-01-01", "NaT", "2017-02-03", "2010-12-01", "NaT"], "M8[D]", None),
            (["b", "a", "z", "b"], "U2", None),
            ([(2, 9), (3, 4), (0, 9), (3, 0)], [("x", "i4"), ("y", "i2")], "y"),
        ]
        for items, dt, order in cases:
            with self.subTest(dt=dt):
                a, b = np.array(items, dt), ref.array(items, dt)
                self.check(
                    np.sort(a, order=order, stable=True),
                    ref.sort(b, order=order, stable=True),
                )
                self.check(
                    a.argsort(stable=True, order=order),
                    b.argsort(stable=True, order=order),
                )
                if order is None:
                    for side in ("left", "right"):
                        self.check(
                            a.searchsorted(a, side, sorter=a.argsort()),
                            b.searchsorted(b, side, sorter=b.argsort()),
                        )

    def test_rank_selection(self):
        # Interior order within a partition is unspecified. Require the right
        # rank values and full permutation, then enforce both inequalities.
        for n in (1, 2, 7, 17, 47, 97):
            for items in (
                list(range(n)),
                list(range(n - 1, -1, -1)),
                [(i * 13) % 5 for i in range(n)],
            ):
                a = np.array([items, items[::-1]]).T
                b = ref.array([items, items[::-1]]).T
                ranks = [-1, 0, n // 2]
                actual = np.partition(a, ranks, axis=0)
                expected = ref.partition(b, ranks, axis=0)
                positions = np.argpartition(a, ranks, axis=0)
                gathered = np.take_along_axis(a, positions, axis=0)
                self.assertEqual(gathered.tolist(), actual.tolist())
                self.assertEqual(
                    np.sort(positions, axis=0).tolist(), [[i, i] for i in range(n)]
                )
                for k in ranks:
                    k %= n
                    self.assertEqual(actual[k].tolist(), expected[k].tolist())
                    self.assertTrue((actual[:k] <= actual[k]).all())
                    self.assertTrue((actual[k + 1 :] >= actual[k]).all())

    def test_keys_search_and_bins(self):
        def results(xp):
            primary = xp.array([[0, 1, 1, 0], [3, 2, 2, 2]])
            secondary = xp.array([[3, 2, 2, 1], [3, 1, 3, 0]])
            yield xp.lexsort((secondary, primary))
            yield xp.lexsort((secondary, primary), axis=0)
            for a in ([-2, 0, 3, 3, 8], [], [2, 1, 1, 0, -3]):
                for right in (False, True):
                    yield xp.digitize(primary, a, right=right)
            for side in ("left", "right"):
                yield xp.searchsorted([-1, 0, 2, 2, 3], secondary, side=side)
                yield xp.searchsorted([0, 2, 2, 3], 1.5, side=side)
            for code in ("i2", "i4", "f4", "c8"):
                yield xp.sort_complex(primary.astype(code))

        for i, (a, b) in enumerate(zip(results(np), results(ref), strict=True)):
            with self.subTest(i=i):
                self.check(a, b)

    def test_set_functions(self):
        def results(xp):
            a = xp.array([[3, 1, 1], [2, 1, 2], [3, 1, 1]])
            b = xp.array([1, 5, 1, 2])
            for axis in (None, 0, 1):
                yield xp.unique(a, True, True, True, axis=axis)
            yield xp.unique_all(a)
            yield xp.unique_counts(a)
            yield xp.unique_inverse(a)
            yield xp.unique(xp.array([1.0, xp.nan, 1.0, xp.nan]), True, True, True)
            yield xp.unique(xp.zeros((3, 0)), True, True, True, axis=0)
            yield xp.unique(xp.zeros((0, 3)), True, True, True, axis=0)
            yield xp.unique(xp.array(4), True, True, True)
            for kind in (None, "table", "sort"):
                yield xp.isin(a, b, invert=True, kind=kind)
            yield xp.isin([1.0, 2.0, xp.nan], [2.0, xp.nan])
            yield xp.intersect1d(a, b, return_indices=True)
            yield xp.union1d(a, b)
            yield xp.setdiff1d(a, b)
            yield xp.setxor1d(a, b)

        for i, (a, b) in enumerate(zip(results(np), results(ref), strict=True)):
            with self.subTest(i=i):
                self.check(a, b)

    def test_exceptions(self):
        for operation in [
            lambda xp: xp.sort(xp.array(3)),
            lambda xp: xp.sort([1], kind="bad"),
            lambda xp: xp.sort([1], kind="quick", stable=True),
            lambda xp: xp.sort([1], order="x"),
            lambda xp: xp.partition([1], kth=2),
            lambda xp: xp.partition([1], kth=True),
            lambda xp: xp.partition([1], kth=1.5),
            lambda xp: xp.partition([1], kth=0, kind="invalid"),
            lambda xp: xp.lexsort([]),
            lambda xp: xp.lexsort(([1, 2], [1])),
            lambda xp: xp.searchsorted([1], 1, side="up"),
            lambda xp: xp.searchsorted([1, 2], 1, sorter=[1.0, 2.0]),
            lambda xp: xp.digitize([1, 2], [1, 2, 1]),
        ]:
            with self.subTest(line=operation.__code__.co_firstlineno):
                with self.assertRaises((ValueError, TypeError, IndexError)) as err:
                    operation(ref)
                with self.assertRaises((ValueError, TypeError, IndexError)) as actual:
                    operation(np)
                self.assertEqual(
                    type(err.exception).__name__, type(actual.exception).__name__
                )
