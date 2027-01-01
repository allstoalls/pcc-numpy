"""Compare indexing order, memory layout and writes against NumPy 2.4.4."""

import unittest
from itertools import product

import numpy as ref

import pcc_numpy as np


class IndexComparison(unittest.TestCase):
    def check(self, x, y, strides=True):
        if isinstance(y, tuple):
            for left, right in zip(x, y, strict=True):
                self.check(left, right, strides)
            return
        self.assertEqual(isinstance(x, np.ndarray), isinstance(y, ref.ndarray))
        if not hasattr(y, "dtype"):
            self.assertEqual(x, y)
            return
        self.assertEqual(
            (x.shape, x.dtype.str, x.tolist()), (y.shape, y.dtype.str, y.tolist())
        )
        if strides and isinstance(y, ref.ndarray):
            self.assertEqual(x.strides, y.strides)

    def test_flat_views_and_broadcast_strides(self):
        def observe(lib):
            a = lib.arange(12).reshape(3, 4)
            indices = lib.arange(12).reshape(4, 3).T
            layout = a.ravel()[indices].strides
            view = a[::-1].T
            view.flat[[0, 2, 7, -1]] = [8, 32]
            mask = lib.arange(12) % 2 == 0
            return (
                layout,
                view.flat[mask].tolist(),
                a.tolist(),
                lib.broadcast_to(a, (4, 3, 4)).strides,
            )

        self.assertEqual(observe(np), observe(ref))

    def test_mixed_axes(self):
        # Scalar positions can change where the index block appears, even
        # when they do not contribute dimensions to the result.
        options = (
            0,
            slice(None),
            slice(None, None, -1),
            None,
            Ellipsis,
            [1, 0],
            [[0], [1]],
            True,
            False,
        )
        for key in product(options, repeat=3):
            if not any(isinstance(k, (list, bool)) for k in key):
                continue
            with self.subTest(key=key):
                x = np.arange(24).reshape(2, 3, 4)
                y = ref.arange(24).reshape(2, 3, 4)
                try:
                    expected = y[key]
                except (ValueError, IndexError) as error:
                    with self.assertRaises(type(error)):
                        x[key]
                    continue
                result = x[key]
                self.check(result, expected)
                if result.size:
                    result[...] = -1
                    self.assertEqual(x.tolist(), y.tolist())
                values = ref.arange(expected.size).reshape(expected.shape)
                y[key] = values
                x[key] = np.arange(expected.size).reshape(expected.shape)
                self.check(x, y)

    def test_noncontiguous_mask_and_integer_arrays(self):
        def cases(xp):
            a = xp.arange(24, dtype="i4").reshape(4, 3, 2).T
            i = xp.array([[1], [0]])
            j = xp.array([0, 2])
            return [
                a[i, j, :],
                a[i, :, j],
                a[:, :, j],
                a[:, i, j],
                a[True],
                a[xp.array(1)],
                a[xp.array(1), 2, 3],
                a[xp.array([True, False])],
                a[:, [True, False, True]],
                a[[[True, False, True], [False, False, False]]],
                a[:, ::-1, :][a[:, ::-1, :] > 5],
                a[xp.array(False)],
                a[xp.ix_([1, 0], [2, 1], [1, 3])],
                a[..., [-1, 2]],
                xp.where(a > 8, 0, a),
                xp.nonzero(a),
                xp.argwhere(a > 8),
            ]

        for i, (x, y) in enumerate(zip(cases(np), cases(ref), strict=True)):
            with self.subTest(case=i):
                self.check(x, y)

    def test_masked_updates(self):
        def updates(xp):
            a = xp.arange(24).reshape(2, 3, 4)[:, ::-1, :]
            a[:, [0, 2], ::2] = a[:, [2, 0], 1::2]
            a[:, [0, 0, 1], 1] = [[8, 7, 6], [2, 3, 4]]
            a[a % 3 == 0] = -1
            xp.add.at(a, (slice(None), [2, 2, 1], [1, 1, 3]), [[1, 3, 4], [1, 5, 8]])
            xp.subtract.at(a, a < 0, 2)
            xp.multiply.at(a, ([True, False], slice(None), 1), 2)
            xp.copyto(a, a[..., ::-1], where=a % 2 == 0)
            yield a.copy()
            for op in ("place", "putmask"):
                getattr(xp, op)(a, a > 5, [1, 8, 2, 4])
                yield a.copy()
            xp.put_along_axis(a, xp.array([[[-1], [2], [0]]]), -2, axis=-1)
            yield a.copy()
            v = xp.arange(9)
            v[[2, 2, 1, 0]] += [10, 20, 30, 40]
            xp.add.at(v, [1, 1, 1], v[:3])
            yield v

        for i, (x, y) in enumerate(zip(updates(np), updates(ref), strict=True)):
            with self.subTest(case=i):
                self.check(x, y)

    def test_selection_functions(self):
        def cases(xp):
            a = xp.arange(12, dtype="i2").reshape(3, 4)
            b = a[::-1, ::-1]
            indices = xp.array([[0], [2]])
            for mode in ("wrap", "clip"):
                yield xp.take(b, [-12, 9, 0], axis=1, mode=mode)
                yield xp.choose([-1, 4, 1, 0], [a, b], mode=mode)
            yield xp.take_along_axis(a, indices, axis=0)
            yield xp.take_along_axis(b, xp.array([1, 3]), axis=None)
            yield xp.where(b > 8, b, 0)
            yield xp.where([True, False], xp.array([1, 2], "i1"), 500)
            yield xp.choose([0, 1], [xp.ones(2, "i1"), 2])
            yield b[xp.array(0) : xp.array(2)]
            yield xp.where(b > 9)
            yield xp.argwhere(a > 40)
            yield xp.argwhere(xp.array(1))
            yield xp.flatnonzero(b % 2)
            yield xp.extract(b > 5, a)
            yield xp.compress([False, True], a, axis=0)
            yield xp.select([a < 4, a % 2 == 0], [a, b], -1)
            yield xp.ix_([True, False, True], range(3))
            for order in ("C", "F"):
                yield xp.unravel_index(
                    xp.array([[1, 8], [5, 6]]).T, (3, 4), order=order
                )
                yield xp.ravel_multi_index(
                    ([[1], [-1]], [2, 0, 5]), (3, 4), mode=("wrap", "clip"), order=order
                )
            yield xp.broadcast_to([1, 2], (3, 2))
            yield xp.broadcast_arrays(xp.arange(3)[:, None], xp.arange(2)[None, :])

        for i, (x, y) in enumerate(zip(cases(np), cases(ref), strict=True)):
            with self.subTest(case=i):
                self.check(x, y)

    def test_triangle_and_packbits(self):
        def cases(xp):
            x = xp.arange(45).reshape(5, 9)[:, ::-1]
            for k in (-3, 0, 2):
                yield xp.tril(x, k)
                yield xp.triu_indices_from(x, k)
                yield xp.mask_indices(5, xp.tril, k)
                yield xp.diagflat(x[0], k)
            for order in ("little", "big"):
                for axis in (0, 1, None):
                    p = xp.packbits(x % 3 == 0, axis=axis, bitorder=order)
                    yield p
                    yield xp.unpackbits(p, axis=axis, bitorder=order, count=-2)
                    yield xp.unpackbits(p, axis=axis, bitorder=order, count=51)

        for i, (x, y) in enumerate(zip(cases(np), cases(ref), strict=True)):
            with self.subTest(case=i):
                self.check(x, y)

    def test_failures(self):
        cases = [
            lambda xp: xp.zeros((2, 3))[[True]],
            lambda xp: xp.zeros((2, 3))[xp.zeros((2, 2), bool)],
            lambda xp: xp.zeros((2, 3))[[0, 1], [0, 1, 2]],
            lambda xp: xp.arange(4)[xp.array([], float)],
            lambda xp: xp.arange(3)[[0, 4]],
            lambda xp: xp.arange(3)[[1.2]],
            lambda xp: xp.take(xp.arange(3), xp.array([1.5])),
            lambda xp: xp.take_along_axis(xp.arange(3), xp.array([1.5])),
            lambda xp: xp.putmask(xp.arange(3), [True], 1),
            lambda xp: xp.place(xp.arange(3), [1, 0, 0], []),
            lambda xp: xp.where([True], 1),
            lambda xp: xp.nonzero(xp.array(True)),
            lambda xp: xp.select([[1, 2]], [[1, 2]]),
            lambda xp: xp.choose([2], [1, 2]),
            lambda xp: xp.unravel_index(-1, (2, 3)),
            lambda xp: xp.ravel_multi_index(([2], [1]), (2, 3)),
            lambda xp: xp.copyto(xp.zeros(3, int), [1.0, 2.0, 3.0]),
        ]
        for case in cases:
            with self.subTest(line=case.__code__.co_firstlineno):
                with self.assertRaises((TypeError, ValueError, IndexError)) as exc:
                    case(ref)
                with self.assertRaises(type(exc.exception)):
                    case(np)

    def test_grids_apply_and_views(self):
        def cases(xp):
            a = xp.arange(12).reshape(3, 4)
            yield xp.r_[1:4, [6, 8], 5:9:3j]
            yield xp.c_[0:3, 3:6]
            yield xp.r_["0,2,0", [0, 1], [4, 5]]
            yield xp.ogrid[-1:1:5j, 2:5]
            yield xp.mgrid[-1:1:5j, 2:5]
            yield xp.apply_along_axis(lambda x: x[:2], 0, a)
            yield xp.apply_over_axes(xp.sum, a, [0, 1])
            yield xp.shares_memory(a, a[:, 0])
            yield xp.shares_memory(a, a[:, [0]])
            yield xp.shares_memory(a[::2, :], a[1::2, :])
            yield xp.may_share_memory(a[:, 1::2], a[:, ::2])

        for i, (x, y) in enumerate(zip(cases(np), cases(ref), strict=True)):
            with self.subTest(case=i):
                self.check(x, y)
