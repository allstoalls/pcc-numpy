"""Run this module explicitly in an environment with the reference NumPy."""

import unittest

import numpy as ref

import pcc_numpy as np


class NumPyComparison(unittest.TestCase):
    def check_array(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype.name, expected.dtype.name)
        self.assertEqual(actual.strides, expected.strides)
        self.assertEqual(actual.tolist(), expected.tolist())

    def test_sequence_casting(self):
        def observe(m):
            a = m.array([1, 2])
            b = m.array([[(1,), (2,)], a], dtype="2i")
            c = m.array([m.array([b"abc", b""])], dtype="S")
            return b.tolist(), b.shape, c.tolist(), c.dtype.str

        self.assertEqual(observe(np), observe(ref))

    def test_shape_functions(self):
        for name in ("atleast_1d", "atleast_2d", "atleast_3d"):
            args = (1, [], [1, 2], [[1.5], [2]], [[[1]]])
            for a, b in zip(
                getattr(np, name)(*args), getattr(ref, name)(*args), strict=True
            ):
                with self.subTest(name=name, shape=b.shape):
                    self.check_array(a, b)
        for name in ("fliplr", "flipud"):
            a = np.arange(12).reshape(3, 4)
            b = ref.arange(12).reshape(3, 4)
            x, y = getattr(np, name)(a), getattr(ref, name)(b)
            self.check_array(x, y)
            x[0, 0] = y[0, 0] = -1
            self.check_array(a, b)

    def test_reshape_and_aliasing(self):
        for key in (slice(None), slice(None, None, -1), slice(1, None, 2)):
            for transpose in (False, True):
                for shape in ((-1,), (1, -1, 2), (2, 3, -1)):
                    with self.subTest(key=key, transpose=transpose, shape=shape):
                        a = np.arange(24)[key].reshape(3, -1)
                        b = ref.arange(24)[key].reshape(3, -1)
                        x = (a.T if transpose else a).reshape(shape)
                        y = (b.T if transpose else b).reshape(shape)
                        self.check_array(x, y)
                        x[...] = y[...] = 7
                        self.check_array(a, b)

    def test_indexing_and_assignment(self):
        a = np.arange(24).reshape(2, 3, 4)
        b = ref.arange(24).reshape(2, 3, 4)
        for key in (
            (None, ..., -1),
            (1, slice(7, -6, -2)),
            (slice(0, 0),),
            (..., slice(3, 0, -1)),
            (slice(None), 1, None, -2),
        ):
            with self.subTest(key=key):
                self.check_array(a[key], b[key])
        a[..., 1:] = a[..., :-1]
        b[..., 1:] = b[..., :-1]
        a[1] = a[0, ::-1]
        b[1] = b[0, ::-1]
        self.check_array(a, b)

    def test_broadcast_and_promotion(self):
        def expression(xp):
            a = xp.arange(6).reshape(2, 1, 3)[:, :, ::-1]
            b = xp.array([[0.5], [2.0], [4.0], [-3.25]])
            return (a + b) * a

        self.check_array(expression(np), expression(ref))
        self.check_array(np.ones((0, 1)) + [1, 2], ref.ones((0, 1)) + [1, 2])
        limits = [2**63 - 1, -(2**63)]
        self.check_array(2 * np.array(limits), 2 * ref.array(limits))

    def test_matrix_products(self):
        def product(xp, rows, depth, cols):
            a = xp.arange(rows * depth).reshape(rows, depth)[:, ::-1]
            b = xp.arange(cols * depth).reshape(cols, depth).T
            return a @ b, (0.1 * a) @ (b + 0.3)

        for dims in ((0, 2, 2), (3, 0, 4), (2, 4, 3), (4, 7, 5)):
            with self.subTest(dims=dims):
                a, x = product(np, *dims)
                b, y = product(ref, *dims)
                self.check_array(a, b)
                self.assertEqual(x.shape, y.shape)
                self.assertEqual(x.dtype.name, y.dtype.name)
                ref.testing.assert_allclose(
                    x.tolist(), y.tolist(), rtol=1e-14, atol=1e-14
                )

    def test_failure_classes(self):
        cases = (
            lambda xp: xp.array([[1], [1, 2]]),
            lambda xp: xp.zeros((-1, 2)),
            lambda xp: xp.arange(6).reshape(-1, -1),
            lambda xp: xp.arange(0).reshape(0, -1),
            lambda xp: xp.arange(3)[-4],
            lambda xp: xp.arange(3)[::0],
            lambda xp: xp.arange(3)[..., ...],
            lambda xp: xp.ones((2, 3)) + xp.ones((2,)),
            lambda xp: xp.ones((2, 3)) @ xp.ones((2, 3)),
            lambda xp: xp.fliplr([1]),
        )
        for case in cases:
            with self.subTest(line=case.__code__.co_firstlineno):
                with self.assertRaises((ValueError, IndexError)) as caught:
                    case(ref)
                with self.assertRaises(type(caught.exception)):
                    case(np)
