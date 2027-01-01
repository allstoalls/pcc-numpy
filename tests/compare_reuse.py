"""Small differential cases against NumPy 2.4.4, loaded only in this test environment."""

import io
import unittest

import numpy as ref
from numpy.lib import _iotools as ref_io

import pcc_numpy as np
from pcc_numpy.lib import _iotools


class ReuseComparison(unittest.TestCase):
    def test_file_headers(self):
        for version in ("1_0", "2_0"):
            info = {"shape": (2, 9), "fortran_order": False, "descr": "<f8"}
            left, right = io.BytesIO(), io.BytesIO()
            method = "write_array_header_" + version
            getattr(np.lib.format, method)(left, info)
            getattr(ref.lib.format, method)(right, info)
            self.assertEqual(left.getvalue(), right.getvalue())
            right.seek(0)
            self.assertEqual(
                np.lib.format.read_magic(right), tuple(map(int, version.split("_")))
            )

    def test_contraction_plans(self):
        for expr, dims in (
            ("ij,jk,kl->il", [(4, 3), (3, 6), (6, 2)]),
            ("...i,ij->...j", [(2, 3, 4), (4, 5)]),
        ):
            for method in ("greedy", "optimal", False):
                with self.subTest(expr=expr, method=method):
                    operands = [np.zeros(s) for s in dims]
                    reference = [ref.zeros(s) for s in dims]
                    self.assertEqual(
                        np.einsum_path(expr, *operands, optimize=method),
                        ref.einsum_path(expr, *reference, optimize=method),
                    )

    def check(self, a, b, *, view=False):
        if isinstance(b, (list, tuple)):
            self.assertEqual(type(a), type(b))
            for left, right in zip(a, b, strict=True):
                self.check(left, right, view=view)
        elif isinstance(b, ref.ndarray):
            self.assertEqual((a.shape, a.dtype.name), (b.shape, b.dtype.name))
            if view:
                self.assertEqual(a.strides, b.strides)
            self.assertEqual(a.tolist(), b.tolist())
        else:
            self.assertEqual(a, b)

    def test_movement(self):
        operations = [
            lambda xp, a: xp.rollaxis(a, -1, 1),
            lambda xp, a: xp.moveaxis(a, (0, -1), (-1, 1)),
            lambda xp, a: xp.swapaxes(a, 0, 1),
            lambda xp, a: xp.transpose(a, (2, 0, 1)),
            lambda xp, a: xp.matrix_transpose(a),
            lambda xp, a: xp.flip(a, (0, 2)),
            lambda xp, a: xp.rot90(a, -1, axes=(-2, 0)),
            lambda xp, a: xp.expand_dims(a, (0, -1)),
            lambda xp, a: xp.squeeze(a[:1], axis=0),
            lambda xp, a: xp.array_split(a, 5, axis=1),
            lambda xp, a: xp.split(a, [1, 3], axis=-1),
            lambda xp, a: xp.unstack(a, axis=1),
        ]
        for fn in operations:
            with self.subTest(line=fn.__code__.co_firstlineno):
                a = np.arange(24).reshape(2, 3, 4)[:, ::-1]
                b = ref.arange(24).reshape(2, 3, 4)[:, ::-1]
                x, y = fn(np, a), fn(ref, b)
                self.check(x, y, view=True)
                if isinstance(y, (list, tuple)):
                    x, y = x[0], y[0]
                x[...] = y[...] = -2
                self.check(a, b)

    def test_grid_and_joins(self):
        for n, m in [(2, 4), (3, 2), (0, 4), (3, 0)]:
            for k in range(-4, 5):
                with self.subTest(shape=(n, m), k=k):
                    self.check(np.eye(n, m, k), ref.eye(n, m, k))
            self.check(np.indices((n, m)), ref.indices((n, m)))
            self.check(
                np.indices((n, m), sparse=True), ref.indices((n, m), sparse=True)
            )
        a = np.arange(12).reshape(3, 4)[:, ::-1]
        b = ref.arange(12).reshape(3, 4)[:, ::-1]
        self.check(np.identity(3), ref.identity(3))
        self.check(np.outer(a, a[0]), ref.outer(b, b[0]))
        self.check(np.column_stack((a[:, 0], a)), ref.column_stack((b[:, 0], b)))
        self.check(np.stack((a, a + 0.5), axis=-1), ref.stack((b, b + 0.5), axis=-1))
        self.check(
            np.concatenate((a, a.T), axis=None), ref.concatenate((b, b.T), axis=None)
        )
        self.check(np.diag_indices_from(a[:, :3]), ref.diag_indices_from(b[:, :3]))
        self.check(np.reshape(a, (2, -1)), ref.reshape(b, (2, -1)))
        self.check(
            np.polynomial.legendre.legweight(a), ref.polynomial.legendre.legweight(b)
        )

    def test_indices_and_frequency_bins(self):
        for shape in [(), (3,), (2, 0, 2), (2, 3, 4)]:
            self.assertEqual(list(np.ndindex(shape)), list(ref.ndindex(shape)))
        a = np.arange(12).reshape(3, 4).T
        b = ref.arange(12).reshape(3, 4).T
        self.assertEqual(list(np.ndenumerate(a)), list(ref.ndenumerate(b)))
        self.check(list(np.lib.Arrayterator(a, 4)), list(ref.lib.Arrayterator(b, 4)))
        for n in (1, 2, 5, 8, 13):
            for d in (1.0, -0.5, 2.5):
                self.check(np.fft.fftfreq(n, d), ref.fft.fftfreq(n, d))
                self.check(np.fft.rfftfreq(n, d), ref.fft.rfftfreq(n, d))
        for n in (-128, -1, 0, 1, 127):
            self.assertEqual(np.binary_repr(n, 8), ref.binary_repr(n, 8))
            self.assertEqual(np.base_repr(n, 17, 2), ref.base_repr(n, 17, 2))

    def test_array_function_wrapper(self):
        import inspect

        for func, other in [(np.ndim, ref.ndim), (np.mean, ref.mean)]:
            self.assertEqual(type(func).__name__, type(other).__name__)
            self.assertEqual(inspect.isfunction(func), inspect.isfunction(other))
            self.assertEqual(
                inspect.isfunction(func.__wrapped__),
                inspect.isfunction(other.__wrapped__),
            )

    def test_python_helpers(self):
        for delimiter in (2, [1, 3, 2], None, ","):
            text = "ab, cd # ignore"
            self.assertEqual(
                _iotools.LineSplitter(delimiter)(text),
                ref_io.LineSplitter(delimiter)(text),
            )
        names = ["x", "x", "y z", ""]
        self.assertEqual(_iotools.NameValidator()(names), ref_io.NameValidator()(names))
        for version in ("2.4.4", "1.20.0rc1", "2.5.0.dev0"):
            self.assertEqual(
                np.lib.NumpyVersion(version) < "2.4.4",
                ref.lib.NumpyVersion(version) < "2.4.4",
            )
        for value in (np, ref):
            with self.assertRaises(value.exceptions.AxisError):
                value.moveaxis(value.arange(4), 1, 0)
            with self.assertRaises(ValueError):
                value.transpose(value.ones((1, 2)), (0, 0))
            with self.assertRaises(ValueError):
                value.split(value.arange(3), 2)
