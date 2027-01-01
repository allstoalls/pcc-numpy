"""Submodule regressions that require only Python and the checkout."""

import io
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

import pcc_numpy as np
from pcc_numpy.lib import recfunctions as rf


class Modules(unittest.TestCase):
    def test_public_imports_and_legacy_containers(self):
        import contextlib
        import importlib
        from pcc_numpy.lib.user_array import container
        from pcc_numpy.f2py import symbolic
        from pcc_numpy.testing.print_coercion_tables import print_new_cast_table

        self.assertEqual(np.asarray(container([1, 2]) + 2).tolist(), [3, 4])
        self.assertEqual(str(symbolic.as_expr(2) + symbolic.as_expr(3)), "5")
        self.assertIs(importlib.import_module("pcc_numpy.matrixlib").matrix, np.matrix)
        for name in ("arrayprint", "numeric", "numerictypes", "multiarray", "lib"):
            self.assertIs(
                importlib.import_module("pcc_numpy.core." + name),
                importlib.import_module("pcc_numpy._core." + name),
            )
        for value in (
            np.ndarray,
            np.min,
            np.amax,
            np.strings.capitalize,
            np.char.split,
        ):
            module = importlib.import_module(value.__module__)
            self.assertIs(getattr(module, value.__qualname__), value)
        self.assertEqual(
            {name for name in dir(np) if not name.startswith("_")},
            {name for name in np.__all__ if not name.startswith("_")},
        )
        with contextlib.redirect_stdout(io.StringIO()) as text:
            print_new_cast_table()
        self.assertIn("Casting:", text.getvalue())

    def test_ctypes_record_layouts_and_pointer_contract(self):
        import ctypes

        pointer = np.ctypeslib.ndpointer
        x = np.zeros((2, 3), dtype="i4", order="F")
        self.assertIs(pointer(shape=2), pointer(shape=(2,)))
        self.assertIs(pointer(flags="FORTRAN"), pointer(flags=2))
        self.assertEqual(pointer(flags=x.flags).from_param(x).data, x.ctypes.data)
        self.assertRaises(TypeError, pointer(flags="C").from_param, x)

        dt = np.dtype(
            {
                "names": ["a", "b"],
                "formats": ["i2", "i4"],
                "offsets": [0, 0],
                "itemsize": 5,
            }
        )
        layout = np.ctypeslib.as_ctypes_type(dt)
        self.assertTrue(issubclass(layout, ctypes.Union))
        self.assertEqual(ctypes.sizeof(layout), 5)
        a = np.zeros((2, 3), dtype=dt)
        view = pointer(dtype=dt, shape=a.shape)(a.ctypes.data).contents
        self.assertEqual(view.shape, a.shape)
        self.assertEqual(view.dtype, a.dtype)
        view["a"][1, 2] = 91
        self.assertEqual(a["a"][1, 2], 91)

    def test_string_overflow_slot_survives_failed_conversion(self):
        value = "界" * 40
        a = np.array(["a"], dtype="T")
        readonly = a._storage.toreadonly()
        a[0] = value
        self.assertEqual(readonly[0], value)
        with self.assertRaises(UnicodeEncodeError):
            a[0] = "\udcff"
        self.assertEqual(readonly[0], value)
        a[0] = "short"
        self.assertEqual(readonly[0], "short")
        self.assertEqual(a._storage.overflow, {})

    def test_memory_overlap_and_strided_outputs(self):
        from pcc_numpy._core._multiarray_tests import (
            internal_overlap,
            solve_diophantine,
        )
        from pcc_numpy._core._umath_tests import euclidean_pdist

        self.assertIsNone(solve_diophantine((6, 10), (100, 100), 7))
        self.assertEqual(solve_diophantine((9, 11), (2, 2), 20), (1, 1))
        x = np.arange(120, dtype="i1").reshape(4, 5, 6)
        with self.assertRaises(np.exceptions.TooHardError):
            np.shares_memory(x[:, ::2, ::3], x[:, ::3, ::2], max_work=1)
        self.assertFalse(np.shares_memory(x[..., 0::2], x[..., -1::-2]))
        grid = np.lib.stride_tricks.as_strided(x, shape=(5, 4), strides=(-3, 4))
        self.assertTrue(internal_overlap(grid))
        self.assertFalse(internal_overlap(x.T))
        buf = bytearray(range(40))
        left = np.frombuffer(buf, "i4", count=2, offset=2)
        self.assertTrue(np.shares_memory(left, np.frombuffer(buf, "u1")[9:]))
        self.assertFalse(np.shares_memory(left, np.frombuffer(buf, "u1")[10:]))
        points = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])
        out = points[:, 0]
        self.assertIs(euclidean_pdist(points, out), out)
        self.assertEqual(out.tolist(), [3.0, 5.0, 4.0])
        self.assertRaises(ValueError, euclidean_pdist, points)
        self.assertEqual(
            np.add.accumulate(np.arange(4), axis=None).tolist(), [0, 1, 3, 6]
        )
        self.assertRaises(ValueError, np.add.reduceat, x, [0], axis=None)

    @unittest.skipUnless(
        hasattr(int, "__buffer__") or hasattr(bytes, "__buffer__"), "PEP 688"
    )
    def test_exported_buffer_lifetime(self):
        import gc

        a = np.arange(12, dtype="i4")
        v = memoryview(a[::-2])
        other = np.asarray(v)
        self.assertTrue(np.shares_memory(other, a))
        v[1] = -5
        self.assertEqual(other[1], -5)
        self.assertEqual(a[-3], -5)
        child = v[1::2]
        del a, v, other
        gc.collect()
        self.assertEqual(child.tolist(), [-5, 5, 1])
        view = memoryview(np.complex64(2 + 3j)).cast("B")[:]
        gc.collect()
        self.assertEqual(view.tobytes(), np.array([2, 3], "f").tobytes())
        self.assertTrue(view.readonly)

    def test_software_vectors(self):
        from pcc_numpy._core import _simd

        a, b = _simd.targets.values()
        self.assertEqual(a.loadn2_s32(range(8), -2), [6, 7, 4, 5])
        dest = [-1] * 9
        a.storen_till_s32(dest, -2, 3, a.load_s32(range(4)))
        self.assertEqual(dest, [-1, -1, -1, -1, 2, -1, 1, -1, 0])
        self.assertEqual(a.adds_s8(a.setall_s8(127), a.setall_s8(1)), [127] * 16)
        self.assertEqual(a.add_s8(a.setall_s8(127), a.setall_s8(1)), [-128] * 16)
        self.assertRaises(TypeError, b.add_s8, a.zero_s8(), a.zero_s8())
        self.assertEqual(a.reinterpret_u32_f32(a.setall_f32(-0.0)), [2**31] * 4)
        _simd.clear_floatstatus()
        negative = a.setall_f32(-1)
        a.sqrt_f32(negative)
        self.assertEqual(_simd.clear_floatstatus(), 8)
        self.assertEqual(_simd.get_floatstatus(), 0)

    def test_pickle_storage_and_out_of_band(self):
        base = np.arange(16, dtype="i4").reshape(4, 4)
        for protocol in (2, 3, 4, 5):
            for a in (base.T, base[::2], base[1], base[::-1], np.array(3.5)):
                b = pickle.loads(pickle.dumps(a, protocol))
                self.assertEqual(
                    (b.dtype, b.shape, b.tolist()), (a.dtype, a.shape, a.tolist())
                )
        buffers = []
        stream = pickle.dumps(base[1], protocol=5, buffer_callback=buffers.append)
        self.assertEqual(len(buffers), 1)
        view = pickle.loads(stream, buffers=buffers)
        view[0] = 123
        self.assertEqual(base[1, 0], 123)

    def test_array_boundary_regressions(self):
        a = np.empty(3, dtype=object)
        value = []
        a.fill(value)
        self.assertTrue(all(x is value for x in a))
        a.flat[1] = (1, 2)
        self.assertEqual(a[1], (1, 2))
        self.assertEqual(np.arange(0, 1, np.inf).tolist(), [0.0])
        self.assertEqual(np.arange(0, 1, -np.inf).tolist(), [])
        self.assertRaises(ValueError, np.gcd, np.array([np.inf], dtype=object), 1)
        self.assertRaises(ValueError, np.arange, 2**64)
        seen = []
        visit = np.frompyfunc(seen.append, 1, 0)
        self.assertEqual(visit([1, 2, 3]), ())
        self.assertEqual(seen, [1, 2, 3])

    def test_deprecated_layout_and_wrap(self):
        a = np.arange(6, dtype="i4")
        with self.assertWarns(DeprecationWarning):
            a.strides = 2
        self.assertFalse(a.flags.aligned)
        with self.assertWarns(DeprecationWarning):
            self.assertRaises(ValueError, setattr, a, "strides", (16,))
        self.assertEqual(a.strides, (2,))

        class Owner:
            def __array__(self, dtype=None, copy=None):
                return np.arange(3)

            def __array_wrap__(self, values, context=None):
                return values.tolist()

        with self.assertWarns(DeprecationWarning):
            self.assertEqual(np.negative(Owner()), [0, -1, -2])

        class Broken(Owner):
            def __array_wrap__(self, values, context, return_scalar):
                raise TypeError("implementation error")

        self.assertRaisesRegex(TypeError, "implementation error", np.negative, Broken())

    def test_python_structured_loops(self):
        from pcc_numpy._core import (
            _struct_ufunc_tests as records,
            _operand_flag_tests as operands,
        )
        from pcc_numpy.linalg import _umath_linalg

        a = np.array([(1, 2, 3)], dtype="u8,u8,u8")
        self.assertEqual(records.add_triplet(a, a).tolist(), [(2, 4, 6)])
        b = np.array(2)
        operands.inplace_add(b, [5, 6])
        self.assertEqual(b.item(), 13)
        self.assertEqual(_umath_linalg.det(np.eye(2), keepdims=True).tolist(), [[1.0]])

    def test_dispatch_metadata_and_storage_owner(self):
        from pcc_numpy._core._cpu import features
        from pcc_numpy._core import multiarray, _multiarray_tests, _internal

        self.assertTrue(features(["ASIMD"], "aarch64")["NEON"])
        self.assertFalse(features(["SSE2"], "x86_64")["X86_V2"])
        a = np.arange(4)
        self.assertEqual(multiarray.get_handler_name(a), "default_allocator")
        self.assertIsNone(multiarray.get_handler_name(a[1:]))
        self.assertEqual(multiarray.get_handler_version(a), 1)
        self.assertEqual(multiarray._get_ndarray_c_version(), 0)
        self.assertEqual(
            _multiarray_tests.run_scalar_intp_converter(np.array([1, 2])), (1, 2)
        )
        self.assertEqual(_internal._dtype_from_pep3118("T{h:x:h:y:}").names, ("x", "y"))
        self.assertEqual(np.__config__.show("dicts"), np.show_config("dicts"))
        self.assertRaises(AttributeError, np.show_config, "bad")

    def test_scalar_repr_and_array_layout(self):
        record = np.void((True, 2), dtype="?,<i8")
        self.assertEqual(
            repr(record), "np.void((True, 2), dtype=[('f0', '?'), ('f1', '<i8')])"
        )
        self.assertIsInstance(record[1], np.int64)
        self.assertEqual(repr(np.void(b"AZ")), r"np.void(b'\x41\x5A')")
        self.assertEqual(format(np.array(1.5), ".2f"), "1.50")
        self.assertEqual(repr(np.float32(0.1)), "np.float32(0.1)")
        with np.printoptions(legacy="1.25"):
            self.assertEqual(repr(record), "(True, 2)")
            self.assertEqual(repr(np.float32(0.1)), "0.1")
        with np.printoptions(floatmode="fixed", precision=2):
            self.assertEqual(str(np.array([1e123, 1.0])), "[1.00e+123 1.00e+000]")
        self.assertEqual(repr(np.float32(0.1)), "np.float32(0.1)")

    def test_calendar_ticks_and_intervals(self):
        import datetime

        dates = np.array(["1969-12-31", "NaT", "2000-02-29"], "M8[D]")
        self.assertEqual(
            dates[::-1].tolist(),
            [datetime.date(2000, 2, 29), None, datetime.date(1969, 12, 31)],
        )
        self.assertIsNone(dates.item(1))
        self.assertEqual(str(dates[0] + np.timedelta64(24, "h")), "1970-01-01T00")
        self.assertEqual(np.promote_types("m8[6h]", "m8[16m]"), np.dtype("m8[8m]"))
        q, r = divmod(np.timedelta64(-1, "h"), np.timedelta64(17, "m"))
        self.assertEqual((int(q), r.item()), (-4, datetime.timedelta(minutes=8)))
        with self.assertRaises(TypeError):
            np.timedelta64(1, "M") % np.timedelta64(2, "D")
        with self.assertRaises(AssertionError):
            np.testing.assert_equal(np.datetime64("NaT"), np.timedelta64("NaT"))

    def test_buffer_record_lifetime_and_callback_mutation(self):
        dt = np.dtype([("name", "U16"), ("grades", "f8", (2,))])
        a = np.array([("one", (1.0, 2.0)), ("two", (3.0, 4.0))], dtype=dt)
        record = a[1]
        view = record.__buffer__(0)
        self.assertTrue(view.readonly)
        self.assertEqual((view.shape, view.itemsize), ((), dt.itemsize))
        self.assertRaises(BufferError, record.__buffer__, 1)
        a["grades"][1, 0] = 5.0
        expected = a[1].tobytes()
        del record, a
        self.assertEqual(view.tobytes(), expected)

        class Growing(list):
            def __len__(self):
                rows.append([3, 4])
                return super().__len__()

        rows = [Growing([1, 2])]
        with self.assertRaisesRegex(
            RuntimeError, "Inconsistent object during array creation"
        ):
            np.array(rows)

    def test_record_storage_and_pickle(self):
        rows = np.zeros(3, dtype=[("tag", "u1"), ("xy", ">f4", 2)])
        rows[::-1]["xy"][:] = [[1, 2], [3, 4], [5, 6]]
        rows[0]["xy"][0] = 7
        rows[1]["tag"] = 9
        self.assertEqual(rows["xy"].strides, (9, 4))
        self.assertEqual(rows["xy"].tolist(), [[7, 6], [3, 4], [1, 2]])
        self.assertEqual(rows["tag"].tolist(), [0, 9, 0])
        objects = np.array(
            [("v", (3, 4))],
            dtype=[("key", object), ("value", [("x", int), ("y", int)])],
        )
        restored = pickle.loads(pickle.dumps(objects[0]))
        self.assertEqual(restored.item(), ("v", (3, 4)))
        self.assertEqual(restored.dtype, objects.dtype)

    def test_prime_and_real_transforms(self):
        x = np.arange(101, dtype=float)[::-1]
        for norm in (None, "ortho", "forward"):
            y = np.fft.rfft(x, norm=norm)
            self.assertEqual(y.shape, (51,))
            np.testing.assert_allclose(
                np.fft.irfft(y, n=101, norm=norm), x, atol=1.0e-10
            )
        out = np.empty(3, complex)
        self.assertIs(np.fft.fft([1.0, 2.0, 3.0], out=out), out)
        self.assertAlmostEqual(out[0], 6.0)
        self.assertRaises(ValueError, np.fft.fft, x, n=0)
        self.assertRaises(TypeError, np.fft.rfft, [1j])
        self.assertRaises(ValueError, np.fft.fft, x, norm="unknown")
        self.assertRaises(ValueError, np.fft.fft, x, out=out)

    def test_linear_algebra_boundaries(self):
        class Constructors:
            make = np.array

        a = Constructors().make([np.eye(2), np.zeros((2, 2))])
        self.assertEqual(np.linalg.cond(a, 1).tolist(), [1.0, np.inf])
        self.assertEqual(np.linalg.matrix_rank(a, rtol=[0.1, 2.0]).tolist(), [2, 0])
        self.assertEqual(np.linalg.matrix_norm(np.empty((0, 2)), ord=2), 0)
        self.assertEqual(np.linalg.vector_norm(np.empty(0), ord=np.inf), 0)
        coef = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        x, residuals, rank, _ = np.linalg.lstsq(coef, [1.0, 2.0, 6.0])
        np.testing.assert_allclose(x, [2.0, 3.0])
        np.testing.assert_allclose(residuals, [3.0])
        self.assertEqual(rank, 2)

    def test_matrix_subclass_outputs(self):
        a = np.matrix([[3.0, 1.0], [1.0, 2.0]])
        b = np.array([[4.0], [3.0]])
        self.assertIs(type(np.linalg.solve(a, b)), np.ndarray)
        self.assertIs(type(np.linalg.solve(a.A, np.asmatrix(b))), np.matrix)
        q, r = np.linalg.qr(a)
        self.assertIs(type(q), np.matrix)
        self.assertIs(type(r), np.matrix)
        np.testing.assert_allclose(q * r, a)
        u, s, vh = np.linalg.svd(a)
        self.assertIs(type(s), np.ndarray)
        self.assertIs(type(u), np.matrix)
        self.assertIs(type(vh), np.matrix)
        chain = [np.zeros((3, 2)), np.zeros((2, 4)), np.zeros((4, 1))]
        splits, costs = np.linalg._multi_dot_matrix_chain_order(
            chain, return_costs=True
        )
        self.assertEqual((splits[0, 2], costs[0, 2]), (0, 14))

    def test_factorization_edges(self):
        l = np.linalg
        a = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
        self.assertEqual(l.matrix_rank(a), 1)
        np.testing.assert_allclose(a @ l.pinv(a) @ a, a, atol=1.0e-10)
        p = np.array([[2.0, 1.0], [1.0, 2.0]])
        self.assertEqual(l.det(a[:, :2]), 0)
        self.assertEqual(l.slogdet([[1.0, 2.0], [2.0, 4.0]]), (0.0, -np.inf))
        np.testing.assert_allclose(l.matrix_power(p, -1) @ p, np.eye(2), atol=1.0e-12)
        self.assertRaises(l.LinAlgError, l.inv, [[1, 2], [2, 4]])
        self.assertRaises(l.LinAlgError, l.cholesky, [[1.0, 0.0], [0.0, -1.0]])
        self.assertRaises(l.LinAlgError, l.det, a)
        self.assertEqual(l.det(np.empty((0, 0))), 1.0)
        self.assertEqual(l.svd(np.empty((2, 0))).U.tolist(), [[1.0, 0.0], [0.0, 1.0]])

    def test_polynomial_classes(self):
        p = np.polynomial
        for cls in (
            p.Polynomial,
            p.Hermite,
            p.HermiteE,
            p.Laguerre,
            p.Chebyshev,
            p.Legendre,
        ):
            with self.subTest(family=cls.__name__):
                x = np.linspace(-1, 1, 7)
                q = cls.fromroots([-1.0, 0.0, 1.0])
                np.testing.assert_allclose(q.integ().deriv().coef, q.coef, atol=1e-12)
                np.testing.assert_allclose(q(x), x**3 - x, atol=1e-12)
                np.testing.assert_allclose(
                    cls.fit(x, x * x + 1.0, 2)(x), x * x + 1.0, atol=1e-10
                )
        np.testing.assert_allclose(p.legendre.leggauss(4)[1].sum(), 2.0, atol=1e-12)
        self.assertRaises(ValueError, p.set_default_printstyle, "no-such-style")

    def test_record_truth_and_memmap_copy(self):
        raw = np.array([(0, 0), (0, 1)], dtype="i,i")
        self.assertEqual([bool(x) for x in raw], [False, True])
        self.assertEqual(len(np.void(b"abc")), 0)
        self.assertTrue(np.void(b"abc"))
        self.assertFalse(np.void(b"\x00"))
        self.assertEqual(np.void([b"abc", b"XYZ"]).dtype, np.dtype("V3"))
        with TemporaryDirectory() as directory:
            a = np.memmap(
                Path(directory) / "values", dtype=float, mode="w+", shape=(2,)
            )
            a[:] = [1.0, 2.0]
            b = a.astype("f4")
            self.assertIsInstance(b, np.memmap)
            self.assertIsNone(b.filename)
            b[:] = 0.0
            b.flush()
            self.assertEqual(a.tolist(), [1.0, 2.0])
            del a, b

    def test_masked_record_and_order(self):
        a = np.ma.array(
            [(1, 3.0), (2, 5.0)],
            mask=[(0, 1), (0, 0)],
            dtype=[("value", "i2"), ("score", "f8")],
        )
        a[1]["score"] = 7.0
        self.assertEqual(a.data.tolist(), [(1, 3.0), (2, 7.0)])
        b = a.view([("renamed", "i2"), ("rate", "f8")])
        self.assertEqual(b.mask.dtype.names, ("renamed", "rate"))
        self.assertEqual(b.tolist(), [(1, None), (2, 7.0)])
        x = np.ma.array(
            [[1, 2], [3, 4]], mask=[[0, 1], [1, 0]], dtype="i2", fill_value=-7
        )
        np.add(x, 2, out=x)
        self.assertEqual(x.data.tolist(), [[3, 4], [5, 6]])
        self.assertEqual(x.tolist(), [[3, None], [None, 6]])
        y = pickle.loads(pickle.dumps(x.T.astype(float)))
        self.assertTrue(y.flags.fnc and y.mask.flags.fnc)
        self.assertEqual(y.fill_value.dtype, np.dtype(float))
        self.assertEqual(y.tolist(), x.T.tolist())
        prior = np.ma.core._restore_masked(type(x), x.data, x.mask, True, -3)
        self.assertTrue(prior.hardmask)
        self.assertEqual(prior.tolist(), x.tolist())

    def test_masked_large_unsigned_sum(self):
        # Exceed uint32 without a large fixture.
        values = np.full((257, 257), 65535, dtype="u2")
        flags = np.zeros(values.shape)
        a = np.ma.array(values, mask=flags)
        self.assertEqual(a.sum(dtype=float), 65535 * 257**2)
        self.assertEqual(a.mean(), 65535.0)
        a.mask[0, 0] = True
        self.assertEqual(a.sum(dtype=float), 65535 * (257**2 - 1))

    def test_nested_object_and_mask_writeback(self):
        x = np.ma.array([1, 2, 3, 4], mask=[1, 0, 1, 0])
        x[x >= 3] = 9
        self.assertEqual(x.tolist(), [None, 2, None, 9])
        self.assertEqual(x.data.tolist(), [1, 2, 9, 9])
        dtype = [("items", [("obj", object)], 2)]
        a = np.zeros(3, dtype=dtype)
        ref = object()
        a["items"][::-1]["obj"][0, 1] = ref
        self.assertIs(a["items"]["obj"][2, 1], ref)
        self.assertIsNot(a["items"]["obj"][2, 0], ref)
        self.assertTrue(np.ma.masked_all(3, dtype=dtype)["items"]["obj"].mask.all())

    def test_mask_writeback(self):
        m = np.ma
        x = m.array([2.0, 5.0, 3.0, 6.0], mask=[False, True, False, False])
        x[1:3][1] = m.masked
        self.assertIs(x[2], m.masked)
        self.assertEqual(x.compressed().tolist(), [2.0, 6.0])
        self.assertEqual((x * 2 + 1).tolist(), [5.0, None, None, 13.0])
        x.harden_mask()
        x[1] = 42
        self.assertIs(x[1], m.masked)
        x.soften_mask()
        x[1] = 10
        self.assertEqual(x.tolist(), [2.0, 10.0, None, 6.0])
        self.assertEqual(m.fromflex(x.toflex()).tolist(), x.tolist())
        self.assertEqual(pickle.loads(x.dumps()).tolist(), x.tolist())
        self.assertEqual(m.clump_masked(x), [slice(2, 3)])
        self.assertEqual(m.flatnotmasked_edges(x).tolist(), [0, 3])
        self.assertTrue(m.is_masked(m.masked_all((2, 3))))
        self.assertEqual(m.array([1, m.masked, 3]).filled(-1).tolist(), [1, -1, 3])
        self.assertEqual(
            m.masked_values([1.0, 1.000001, 3.0], 1.0).compressed().tolist(), [3.0]
        )
        self.assertEqual(m.masked_equal([1, 2, 3], 2).fill_value, 2)
        np.testing.assert_array_equal(m.getmaskarray(m.log([-1.0, 1.0])), [True, False])

    def test_masked_axes(self):
        m = np.ma
        a = m.array([[1, 2, 4], [2, 1, 5]], mask=[[1, 0, 1], [0, 0, 1]])
        self.assertEqual(a.sum(axis=0).tolist(), [2, 3, None])
        self.assertEqual(a.mean(axis=1).tolist(), [2.0, 1.5])
        self.assertEqual(m.compress_cols(a).tolist(), [[2], [1]])
        self.assertEqual(m.mask_rows(a).count(), 0)
        self.assertEqual(m.count_masked(a), 3)
        self.assertEqual(m.dot(a, a.T).tolist(), [[4, 2], [2, 5]])
        self.assertEqual(m.concatenate([a, a], axis=1).shape, (2, 6))
        self.assertEqual(
            m.hstack([a, a]).mask.tolist(), m.concatenate([a, a], axis=1).mask.tolist()
        )
        self.assertEqual(
            m.where(a > 1, a, -1).tolist(), [[None, 2, None], [2, -1, None]]
        )
        self.assertEqual(m.apply_along_axis(m.sum, 1, a).tolist(), [2, 3])
        self.assertEqual(m.average(a, axis=0).tolist(), [2.0, 1.5, None])

    def test_records(self):
        a = np.rec.fromrecords([(1, 2.0), (2, 4.0)], names="id,price")
        a.field("price")[0] = 7.0
        self.assertEqual(a[0].price, 7.0)
        b = np.rec.fromstring(a.tobytes(), dtype=a.dtype)
        self.assertEqual(a.tolist(), b.tolist())
        fresh = rf.append_fields(a, "cost", [5.0])
        self.assertIs(fresh["cost"][1], np.ma.masked)
        self.assertEqual(rf.rec_drop_fields(a, "price").id.tolist(), [1, 2])
        renamed = rf.rename_fields(a, {"id": "key"})
        renamed["key"][1] = 9
        self.assertEqual(a.id.tolist(), [1, 9])
        x = np.arange(6).reshape(3, 2)
        r = rf.unstructured_to_structured(x, names=("a", "b"))
        v = rf.structured_to_unstructured(r)
        v[:, 0] = -1
        self.assertEqual(x[:, 0].tolist(), [-1] * 3)
        self.assertEqual(rf.get_names_flat(r.dtype), ("a", "b"))
        m = np.ma.mrecords.fromarrays(
            [np.ma.array([1, 2], mask=[1, 0]), [3.0, 4.0]], names="n,val"
        )
        self.assertEqual(m.n.tolist(), [None, 2])
        m.val[1] = np.ma.masked
        self.assertEqual(m.tolist(), [(None, 3.0), (2, None)])

    def test_nested_npy_and_truncated_data(self):
        dt = np.dtype([("points", (">i4", (3,)), (2,)), ("label", "S2")])
        a = np.zeros(2, dtype=dt)
        a["points"][:] = np.arange(12).reshape(2, 2, 3)
        data = io.BytesIO()
        np.save(data, a)
        data.seek(0)
        restored = np.load(data)
        self.assertEqual(restored.dtype, dt)
        self.assertEqual(restored.tobytes(), a.tobytes())
        with self.assertRaisesRegex(ValueError, "could only read 1 elements"):
            np.load(io.BytesIO(data.getvalue()[:-1]))

    def test_masked_file_override(self):
        a = np.ma.array([[1, 2], [3, 4]], mask=[[False, True], [False, True]])
        with TemporaryDirectory() as tmp:
            for data in (a, a.T):
                with self.assertRaises(NotImplementedError):
                    np.save(Path(tmp) / "masked.npy", data)
                buffer = io.BytesIO()
                np.save(buffer, data)
                buffer.seek(0)
                self.assertEqual(np.load(buffer).tolist(), data.data.tolist())

    def test_npz_stream_ownership_and_object_order(self):
        buf = io.BytesIO()
        a = np.asfortranarray(np.array([[1, 2], [3, 4]], dtype=object))
        a[0, 0] = ["payload", 9]
        np.savez(buf, a=a, view=np.arange(7, dtype=">i4")[1:5])
        buf.seek(0)
        with np.load(buf) as archive:
            self.assertEqual(archive.f.view.tolist(), [1, 2, 3, 4])
            self.assertRaises(ValueError, archive.__getitem__, "a")
        self.assertFalse(buf.closed)
        buf.seek(0)
        with np.load(buf, allow_pickle=True) as archive:
            obj = archive["a.npy"]
            self.assertTrue(obj.flags.fnc)
            self.assertEqual(obj[0, 0], ["payload", 9])
            self.assertEqual(obj[1, 1], 4)
            self.assertRaises(KeyError, archive.__getitem__, (1, 2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "owned.npz"
            path.write_bytes(buf.getvalue())
            with np.load(path) as archive:
                owned = archive.fid
                self.assertFalse(owned.closed)
            self.assertTrue(owned.closed)

    def test_text_column_types_and_line_counts(self):
        with self.assertWarnsRegex(UserWarning, "Input line 3.*max_rows=2"):
            x = np.loadtxt(
                ["heading", "1 2", "", "3 4"],
                skiprows=1,
                max_rows=2,
                usecols=np.uint8(1),
            )
        self.assertEqual(x.tolist(), [2, 4])
        self.assertRaises(OverflowError, np.loadtxt, ["42"], usecols=[2**64])
        self.assertRaises(TypeError, np.loadtxt, ["42"], usecols=[0.5])
        self.assertRaises(TypeError, iter, np.int16(1))

    def test_text_rows_and_units(self):
        text = io.StringIO('1,"name, with\nnewline",3\n2,"a""b",4')
        a = np.loadtxt(
            text, delimiter=",", quotechar='"', usecols=(-1, 1), dtype="i,U24"
        )
        self.assertEqual(a.tolist(), [(3, "name, with\nnewline"), (4, 'a"b')])
        months = np.loadtxt(["2012-03", "2013-01-15"], dtype="M8", max_rows=1)
        np.testing.assert_array_equal(months, np.datetime64("2012-03-01"))
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(months, np.datetime64("2012-03-02"))
        with self.assertRaisesRegex(ValueError, "row 1, column 2"):
            np.loadtxt(["1 2", "3 4_5"])

    def test_binary_formats(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "array.npy"
            a = np.lib.format.open_memmap(
                f, mode="w+", dtype=">f8", shape=(4, 2), fortran_order=True
            )
            a[:] = np.arange(8).reshape(4, 2)
            a.flush()
            b = np.lib.format.open_memmap(f, mode="r")
            self.assertTrue(b.flags.f_contiguous)
            self.assertEqual(b.tolist(), a.tolist())
            self.assertFalse(b.flags.writeable)
            with f.open("rb") as data:
                self.assertEqual(np.lib.format.read_magic(data), (1, 0))
                shape, order, dt = np.lib.format.read_array_header_1_0(data)
                self.assertEqual((shape, order, dt), ((4, 2), True, np.dtype(">f8")))
            a.tofile(Path(tmp) / "plain.dat")
            self.assertEqual(
                np.fromfile(Path(tmp) / "plain.dat", ">f8").tolist(), list(range(8))
            )
        buf = io.BytesIO()
        np.arange(3).tofile(buf, sep=",")
        self.assertEqual(buf.getvalue(), b"0,1,2")
        x = np.arange(12).reshape(4, 3).T
        self.assertEqual(pickle.loads(x.dumps()).tolist(), x.tolist())

    def test_iterator_masked_chunks_and_early_close(self):
        a = np.arange(6, dtype="f4")
        mask = np.array([True, False, True, False, True, True])
        with np.nditer(
            [a, mask],
            ["buffered", "external_loop"],
            [["readwrite", "writemasked"], ["readonly", "arraymask"]],
            op_dtypes=["f8", None],
            casting="same_kind",
            buffersize=2,
        ) as it:
            x, _ = next(it)
            x[...] += 0.5
            self.assertEqual(a.tolist(), [0, 1, 2, 3, 4, 5])
            y, _ = next(it)
            self.assertEqual(a.tolist(), [0.5, 1, 2, 3, 4, 5])
            y[0] = 20
        self.assertEqual(a.tolist(), [0.5, 1, 20, 3, 4, 5])
        self.assertRaises(ValueError, getattr, it, "operands")
        self.assertRaises(StopIteration, next, it)

    def test_iterator_seek_keeps_pending_writes(self):
        a = np.arange(6, dtype="f4")
        with np.nditer(
            a,
            ["buffered", "multi_index"],
            ["readwrite"],
            op_dtypes="f8",
            casting="same_kind",
            buffersize=3,
        ) as it:
            it[0] = 12
            it.iterindex = 2
            self.assertEqual(it.multi_index, (0,))
            self.assertEqual(it.value.item(), 2)
            self.assertEqual(a[0], 0)
            it.iterindex = 3
            self.assertEqual(a[0], 12)

    def test_iterator_reduction_and_writeback_on_error(self):
        a = np.arange(12, dtype=">i4").reshape(3, 4)[:, ::-1]
        with np.nditer(
            [a, None],
            ["buffered", "delay_bufalloc", "multi_index", "reduce_ok"],
            [["readonly", "nbo"], ["readwrite", "allocate"]],
            op_axes=[None, [0, -1]],
            op_dtypes=[None, "i8"],
            buffersize=2,
        ) as it:
            sums = it.operands[1]
            sums[...] = 0
            it.reset()
            it.iterindex = 1
            for x, y in it:
                y[...] += x
        self.assertEqual(sums.tolist(), [3, 22, 38])
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with np.nditer(
                a,
                op_flags=["readwrite", "updateifcopy"],
                op_dtypes="f8",
                casting="unsafe",
            ) as it:
                temp = it.operands[0]
                self.assertFalse(a.flags.writeable)
                self.assertTrue(temp.flags.writebackifcopy)
                temp[0, 0] = 10
                raise RuntimeError("abort")
        self.assertTrue(a.flags.writeable)
        self.assertFalse(temp.flags.writebackifcopy)
        temp[0, 0] = 99
        self.assertEqual(a[0, 0], 10)

    def test_iterator_record_fields_and_void_storage(self):
        a = np.array([([2, 5],)], dtype=[("src", "i4", (2,))])
        dt = np.dtype([("dest", "f8", (3,))])
        with np.nditer(a, ["buffered"], op_dtypes=[dt], casting="unsafe") as it:
            self.assertEqual(next(it)["dest"].tolist(), [2, 5, 0])
        scalar = np.float32(2.25)
        dst = np.empty((), dtype="V4")
        dst[()] = scalar
        self.assertEqual(dst.tobytes(), scalar.tobytes())
        self.assertEqual(np.ones(2, dtype="M").view("i8").tolist(), [1, 1])

    def test_storage_and_iteration(self):
        a = np.arange(8, dtype="i4")
        view = np.lib.stride_tricks.sliding_window_view(a, 3)
        self.assertFalse(view.flags.writeable)
        self.assertEqual(view[1].tolist(), [1, 2, 3])
        outside = np.lib.stride_tricks.as_strided(a, shape=(9,), strides=(4,))
        self.assertEqual(outside.shape, (9,))
        with self.assertRaises(ValueError):
            outside[8]
        with self.assertRaises(ValueError):
            outside[8] = 10
        with self.assertRaises(BufferError):
            outside.ctypes
        with self.assertRaises(BufferError):
            outside.data
        lo, hi = np.lib.array_utils.byte_bounds(a[::-1])
        self.assertEqual(hi - lo, 32)
        self.assertEqual(lo, a.ctypes.data)
        self.assertEqual(a.byteswap().byteswap().tolist(), a.tolist())
        a.setfield(4, np.int32)
        self.assertEqual(a.getfield(np.int32).tolist(), [4] * 8)
        self.assertEqual(a.data.tolist(), a.tolist())
        self.assertIs(a.to_device("cpu"), a)
        self.assertRaises(ValueError, a.to_device, "cuda")
        a.setflags(write=False)
        self.assertRaises(ValueError, a.fill, 0)
        a.setflags(write=True)
        it = np.nditer(np.arange(6).reshape(2, 3), flags=["multi_index"])
        it.remove_axis(0)
        self.assertEqual([int(v) for v in it.copy()], [0, 1, 2])
        it.remove_multi_index()
        it.enable_external_loop()
        self.assertEqual([v.tolist() for v in it], [[0, 1, 2]])
        self.assertEqual(np.int16(12).tobytes(), np.array(12, dtype="i2").tobytes())
        self.assertEqual(np.complex128(2 - 3j).imag, -3.0)

    def test_distribution_boundaries(self):
        rng = np.random.default_rng(123)
        result = rng.integers([0, 100, 20], [2, 101, 90], size=(4, 3), dtype="B")
        self.assertTrue((result[:, 1] == 100).all())
        self.assertTrue((result[:, 0] < 2).all())
        self.assertRaises(ValueError, rng.integers, 0, [256, 257], dtype="B")
        self.assertRaises(ValueError, rng.standard_gamma, 2, out=np.zeros(8)[::2])
        self.assertEqual(rng.zipf(1025), 1)
        self.assertEqual(rng.multinomial(3, [], size=(7, 2)).shape, (7, 2, 0))
        legacy = np.random.RandomState(42)
        modern = np.random.default_rng(legacy)
        self.assertIs(legacy._bit_generator, modern.bit_generator)
        expected = np.random.RandomState(42)
        self.assertEqual(modern.random(), expected.random())
        self.assertEqual(legacy.random(), expected.random())

    def test_pickled_generator_continuation(self):
        for engine in (
            np.random.PCG64,
            np.random.PCG64DXSM,
            np.random.MT19937,
            np.random.Philox,
            np.random.SFC64,
        ):
            bg = engine(133)
            bg.spawn(2)
            rng = np.random.Generator(bg)
            rng.integers(0, 128, 7)
            restored = pickle.loads(pickle.dumps(bg))
            self.assertIsNot(restored.lock, bg.lock)
            self.assertEqual(restored.seed_seq.state, bg.seed_seq.state)
            self.assertEqual(
                restored.random_raw(24).tolist(), bg.random_raw(24).tolist()
            )
        import gzip

        with gzip.open(
            Path(__file__).parent / "upstream/random/data/sfc64_np126.pkl.gz"
        ) as f:
            saved = np.load(f, allow_pickle=True)
        self.assertIsInstance(saved, np.random.SFC64)
        self.assertEqual(saved.state["state"]["state"][-1], 13)

    def test_legacy_integer_buffer_and_sampling(self):
        rng = np.random.RandomState(534)
        values = rng.randint(0, 10, 8, dtype="i1")
        self.assertEqual(values.tolist(), [1, 0, 0, 8, 9, 2, 9, 3])
        self.assertEqual(rng.get_state()[2], 4)
        rng.seed(42)
        p = [0.1, 0.15, 0.25, 0.5]
        self.assertEqual(rng.choice(4, (1, 3)).tolist(), [[2, 3, 0]])
        self.assertEqual(rng.choice(4, 3, p=p).tolist(), [1, 3, 3])
        self.assertEqual(rng.choice(4, 3, replace=False).tolist(), [3, 0, 2])
        self.assertEqual(rng.choice(4, 3, replace=False, p=p).tolist(), [0, 3, 2])
        self.assertEqual(rng.get_state()[2], 20)
        self.assertTrue(np.isnan(rng.vonmises(0.0, np.nan)))
        self.assertEqual(rng.get_state()[2], 20)
        with self.assertRaises(ValueError):
            rng.normal(scale=-0.0)
        rng.normal()
        restored = pickle.loads(pickle.dumps(rng))
        self.assertEqual(
            rng.normal(0.0, 1.0, 8).tolist(), restored.normal(0.0, 1.0, 8).tolist()
        )

    def test_generator_draws_and_integer_counts(self):
        r = np.random.Generator(np.random.MT19937(1234567890))
        self.assertEqual(r.choice(4, 3, replace=False).tolist(), [2, 0, 3])
        self.assertEqual(
            r.choice(4, 4, replace=False, shuffle=False).tolist(), list(range(4))
        )
        self.assertEqual(r.choice(4, size=()).shape, ())
        self.assertIs(r.choice([None]), None)
        self.assertTrue((r.dirichlet([0, 0.001, 0], 4) == [0, 1, 0]).all())
        a = np.arange(512).astype("i1")
        labels, counts = np.unique(a, return_counts=True)
        self.assertEqual(labels.tolist(), list(range(-128, 128)))
        self.assertEqual(counts.tolist(), [2] * 256)
        self.assertEqual(
            np.arange(1000).reshape(500, 2).mean(0).tolist(), [499.0, 500.0]
        )
        self.assertEqual(np.arange(1000).mean(), 499.5)

    def test_random_state(self):
        for name in ("PCG64", "PCG64DXSM", "SFC64", "Philox", "MT19937"):
            gen = getattr(np.random, name)(123)
            rng = np.random.Generator(gen)
            rng.integers(0, 100, 3)
            state = gen.state
            expected = rng.integers(0, 100, 9)
            gen.state = state
            self.assertEqual(rng.integers(0, 100, 9).tolist(), expected.tolist())
            self.assertEqual(len(gen.spawn(2)), 2)
        old = np.random.RandomState(14)
        old.normal()
        state = old.get_state()
        expected = old.normal(size=8)
        old.set_state(state)
        self.assertEqual(old.normal(size=8).tolist(), expected.tolist())
        g = np.random.PCG64(23)
        self.assertEqual(
            g.ctypes.next_uint64(g.ctypes.state), np.random.PCG64(23).random_raw()
        )
        self.assertEqual(type(g.capsule).__name__, "PyCapsule")

    def test_random_distributions(self):
        g = np.random.default_rng(1234)
        cases = {
            "beta": (2, 3),
            "binomial": (12, 0.4),
            "chisquare": (3,),
            "exponential": (),
            "f": (4, 6),
            "gamma": (3,),
            "geometric": (0.5,),
            "gumbel": (),
            "hypergeometric": (5, 7, 4),
            "laplace": (),
            "logistic": (),
            "lognormal": (),
            "logseries": (0.3,),
            "negative_binomial": (3, 0.6),
            "noncentral_chisquare": (4, 5),
            "noncentral_f": (2, 3, 1),
            "pareto": (2.0,),
            "poisson": (20,),
            "power": (1.0,),
            "rayleigh": (),
            "standard_cauchy": (),
            "standard_exponential": (),
            "standard_gamma": (3,),
            "standard_normal": (),
            "standard_t": (3,),
            "triangular": (0, 0.5, 1),
            "vonmises": (2, 1),
            "wald": (1.0, 2.0),
            "weibull": (1.2,),
            "zipf": (2.0,),
        }
        for name, args in cases.items():
            with self.subTest(name=name):
                a = getattr(g, name)(*args, size=(3, 4))
                self.assertEqual(a.shape, (3, 4))
                self.assertTrue(np.isfinite(a).all())
        x = g.dirichlet([1, 2, 3], size=7)
        np.testing.assert_allclose(x.sum(axis=1), np.ones(7))
        self.assertEqual(
            g.multinomial(10, [0.4, 0.1, 0.5], size=5).sum(axis=1).tolist(), [10] * 5
        )
        self.assertEqual(
            g.multivariate_hypergeometric([4, 2, 5], 6, size=5).sum(axis=1).tolist(),
            [6] * 5,
        )
        self.assertEqual(g.multivariate_normal([0, 1], np.eye(2), size=3).shape, (3, 2))
        self.assertLess(abs(float(g.poisson(3.0, size=2000).mean()) - 3.0), 0.25)
        self.assertRaises(ValueError, g.chisquare, -1)
        self.assertRaises(ValueError, g.zipf, 1.0)
        self.assertRaises(ValueError, g.geometric, 0.0)

    def test_dispatch_subclass_priority(self):
        calls = []

        class Base:
            def __array_function__(self, func, types, args, kwargs):
                calls.append((type(self), types))
                return NotImplemented

        class Child(Base):
            pass

        with self.assertRaises(TypeError):
            np.concatenate([Base(), Child(), Base()])
        self.assertEqual(calls, [(Child, (Child, Base)), (Base, (Child, Base))])
        calls.clear()
        with self.assertRaises(TypeError):
            np.array(1, unknown=True, like=Child())
        self.assertEqual(calls, [])

    def test_override_protocol(self):
        class Foreign:
            def __array_function__(self, func, types, args, kw):
                return func.__name__

        x = Foreign()
        self.assertEqual(np.sum(x), "sum")
        self.assertEqual(np.asarray([1], like=x), "asarray")
        self.assertEqual(np.concatenate([x, x]), "concatenate")
        self.assertEqual(np.linalg.svd(x), "svd")
        self.assertEqual(np.fft.fft(x), "fft")
        self.assertIn(
            np.sum, np.testing.overrides.get_overridable_numpy_array_functions()
        )

    def test_bit_generator_capsule_lifetime(self):
        import weakref, gc

        gen = np.random.PCG64(0)
        ref = weakref.ref(gen)
        capsule = gen.capsule
        del gen
        gc.collect()
        self.assertIsNotNone(ref())
        del capsule
        gc.collect()
        self.assertIsNone(ref())

    def test_variable_utf8_storage(self):
        missing = float("nan")
        target = np.array(["a", "b"], np.dtypes.StringDType(na_object=missing))
        np.copyto(target, [np.nan, np.nan], where=[True, False], casting="unsafe")
        self.assertIs(target[0], missing)
        self.assertEqual(target[1], "b")
        self.assertIs(np.full_like(target, np.nan)[0], missing)
        dt = np.dtypes.StringDType(na_object=missing, coerce=False)
        a = np.array(["a", "猫" * 6, "", "x" * 300, missing], dtype=dt)
        b = a[::-1]
        b[1] = "Ω" * 180
        b[3] = "x\0y"
        self.assertEqual(a[1], "x\0y")
        self.assertIs(a[4], missing)
        self.assertEqual((a * 2)[3], "Ω" * 360)
        self.assertIs((a + "!")[4], missing)
        copy = a.copy()
        a[:] = ""
        self.assertEqual(copy[3], "Ω" * 180)
        self.assertTrue(np.isnan(copy)[4])
        self.assertRaises(TypeError, copy.astype, "T", casting="safe")
        self.assertRaises(ValueError, np.array, [1], dtype=dt)
        self.assertEqual(
            np.strings.slice(["hello", "world"], [1, 2], [4, 5]).tolist(),
            ["ell", "rld"],
        )

    def test_numerical_assertions_detect_mismatches(self):
        check = np.testing
        with self.assertRaises(AssertionError):
            check.assert_equal(0.0, -0.0)
        with self.assertRaises(AssertionError):
            check.assert_equal(complex(np.nan, 1), complex(1, np.nan))
        with self.assertRaisesRegex(AssertionError, "Mismatched elements: 1 / 2"):
            check.assert_array_almost_equal([1.49, 1.5], [0.0, 0.0], decimal=0)
        with self.assertRaises(AssertionError):
            check.assert_array_max_ulp([1.0], [1.0 + 2**-51], maxulp=1)
        with self.assertRaises(AssertionError):
            check.assert_allclose(np.array([1], "i4"), np.array([1], "i8"), strict=True)
        check.assert_array_equal(
            np.ma.array([1.0, 3.0], mask=[False, True]), [1.0, np.nan]
        )
        check.assert_equal(np.bool(np.array([0, 1])), [False, True])

    def test_support_and_strings(self):
        t = np.testing
        self.assertTrue(t.overrides.allows_array_ufunc_override(np.add))
        self.assertIn(np.multiply, t.overrides.get_overridable_numpy_ufuncs())
        t.assert_approx_equal(1.0, 1.0 + 1.0e-9)
        t.assert_array_max_ulp([1.0], [1.0 + 2.0**-52])
        self.assertRaises(AssertionError, t.assert_array_max_ulp, [1.0], [1.5])
        with t.temppath() as path:
            self.assertTrue(Path(path).is_file())
        self.assertFalse(Path(path).exists())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with t.suppress_warnings() as w:
                seen = w.record(UserWarning)
                warnings.warn("observed", UserWarning)
                self.assertEqual(len(seen), 1)
        self.assertEqual(np.version.version, np.__version__)
        from pcc_numpy.typing.mypy_plugin import _get_precision_dict

        widths = _get_precision_dict()
        bits = np.dtype(np.longdouble).itemsize * 8
        self.assertEqual(
            widths["pcc_numpy._typing._nbit._NBitLongDouble"],
            f"pcc_numpy._typing._nbit_base._{bits}Bit",
        )
        self.assertEqual(np.strings.str_len(["αΩ", "hello"]).tolist(), [2, 5])
        self.assertEqual(np.char.equal(["abc  "], ["abc"]).tolist(), [True])
        self.assertEqual(
            np.matlib.repmat([1, 2], 2, 2).tolist(), [[1, 2, 1, 2], [1, 2, 1, 2]]
        )
        self.assertTrue(np.lib.introspect.opt_func_info(func_name="^add$"))
