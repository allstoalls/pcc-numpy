"""Regression tests for top-level APIs, runnable with python -S."""

from contextlib import redirect_stderr, redirect_stdout
import ctypes
import io
from pathlib import Path
import tempfile
import unittest

import pcc_numpy as np


class TopLevel(unittest.TestCase):
    def test_long_double_formats(self):
        from pcc_numpy._extended import encode, decode

        for p, one in ((63, 0x3FFF8000000000000000), (112, 0x3FFF << 112)):
            with self.subTest(precision=p):
                self.assertEqual(encode(1, p), one)
                x = decode(one, p)
                eps = 2.0**-p
                self.assertEqual((x + eps).bits, one + 1)
                self.assertEqual(x + eps / 2, x)
                self.assertEqual(x + eps - eps, x)
                self.assertEqual((x + eps) * 2 - 2, eps * 2)
                self.assertEqual((x + eps) / 2 - 0.5, eps / 2)
                self.assertEqual(decode(1, p) * 2, decode(2, p))
                self.assertEqual(encode(decode(1, p), p), 1)
                self.assertGreater(decode(encode("1.000000000000000001", p), p), x)
                for v in (1.0, -1.0, 0.0, -0.0, 2.0**-1074, 1e300, np.inf, -np.inf):
                    self.assertEqual(decode(encode(v, p), p), v)
                self.assertTrue(np.isnan(decode(encode(np.nan, p), p)))

    def test_aliases_and_orders(self):
        x = np.arange(12).reshape(3, 4)
        f = np.asfortranarray(x)
        self.assertTrue(f.flags.f_contiguous)
        self.assertIs(np.asfortranarray(f), f)
        self.assertIs(np.ascontiguousarray(x), x)
        self.assertFalse(np.isfortran(x))
        self.assertEqual(np.ones((2, 3), order="F").strides, (8, 16))
        self.assertEqual(
            f.flatten("K").tolist(), [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
        )
        f[0, 0] = 10
        self.assertEqual(x[0, 0], 0)
        y = np.require(x[:, ::2], requirements=["C", "O"])
        self.assertTrue(y.flags.c_contiguous and y.flags.owndata)
        self.assertEqual(y.tolist(), [[0, 2], [4, 6], [8, 10]])

    def test_sequence_construction(self):
        x = np.fromiter((2 * i for i in range(4)), "i2")
        self.assertEqual(np.repeat(x, [1, 0, 2, 1]).tolist(), [0, 4, 4, 6])
        self.assertEqual(np.insert(x, [0, 4], -1).tolist(), [-1, 0, 2, 4, 6, -1])
        self.assertEqual(np.resize([], (2, 2)).tolist(), [[0, 0], [0, 0]])
        with self.assertRaises(ValueError):
            np.fromiter(iter([1]), int, 2)
        with self.assertRaises(ValueError):
            np.block([[1, 2], [3]])

    def test_iterator_writeback(self):
        x = np.arange(12).reshape(3, 4)
        with np.nditer([x, np.arange(4), None]) as it:
            for left, right, result in it:
                result[...] = left + right
            dest = it.operands[2]
        self.assertEqual(dest[-1].tolist(), [8, 10, 12, 14])
        y = x[:, 1:]
        with np.nditer(
            y, flags=["external_loop", "buffered"], buffersize=2, op_flags=["readwrite"]
        ) as it:
            for chunk in it:
                chunk[...] = chunk * 2
        self.assertEqual(x.tolist(), [[0, 2, 4, 6], [4, 10, 12, 14], [8, 18, 20, 22]])
        self.assertEqual([int(v) for v in np.nditer(x[0])], [0, 2, 4, 6])
        self.assertRaises(TypeError, float, x[0])
        with self.assertRaises(ValueError):
            next(np.nditer(x))[...] = 42

    def test_vectorize_and_broadcast(self):
        add = np.vectorize(lambda x, y, scale: (x + y) * scale, excluded={"scale"})
        self.assertEqual(add([1, 2], [[3], [4]], scale=2).tolist(), [[8, 10], [10, 12]])
        pairs = np.broadcast([1, 2], [[10], [20]])
        self.assertEqual(next(pairs), (1, 10))
        pairs.reset()
        self.assertEqual(list(pairs), [(1, 10), (2, 10), (1, 20), (2, 20)])

    def test_array_results_and_vectorize(self):
        class Subclass(np.ndarray):
            pass

        for one, expected in (
            (1, np.ndarray),
            (np.array(1), np.ndarray),
            (np.array(1).view(Subclass), Subclass),
        ):
            for value in (
                np.add(one, 1, out=...),
                np.add.reduce(one, out=...),
                *np.divmod(one, 2, out=...),
            ):
                self.assertIs(type(value), expected)
                self.assertEqual(value.shape, ())
        with self.assertRaises(TypeError):
            np.negative(1, out=(...,))
        with self.assertRaises(TypeError):
            np.add.reduce(1, (), None, ...)
        v = np.vectorize(np.matmul, signature="(n,n),(n)->(n)")
        a = np.eye(2).view(Subclass)
        values = v(a, [[4, 5], [6, 7]])
        self.assertIsInstance(values, Subclass)
        self.assertEqual(values.tolist(), [[4.0, 5.0], [6.0, 7.0]])
        with self.assertRaises(ValueError):
            v(a, [1, 2, 3])

    def test_quantile_dtype_and_weighted_selection(self):
        from fractions import Fraction

        self.assertIs(type(np.nanquantile(np.array([1, 3], "i1"), 1)), np.int8)
        self.assertEqual(np.average([Fraction(1, 3), Fraction(1, 2)]), Fraction(5, 12))
        x = np.array([4.0, np.nan, 3.0, 1.0])
        w = np.array([1.0, 100.0, 0.0, 3.0])
        result = np.nanquantile(x, [0.0, 0.5, 1.0], method="inverted_cdf", weights=w)
        self.assertEqual(result.tolist(), [1.0, 1.0, 4.0])
        self.assertEqual(w.tolist(), [1.0, 100.0, 0.0, 3.0])
        self.assertTrue(np.isnan(x[1]))
        values = np.zeros(4, dtype=complex)
        values[::2].real = [-np.inf, 10]
        values[::2].imag = [2, 6]
        self.assertEqual(np.interp(0.5, [0, 1], values[::2]), complex(-np.inf, 4))

    def test_interpolation_and_padding(self):
        self.assertEqual(
            np.interp([-1, 0.5, 3], [0, 1, 2], [1, 5, 9]).tolist(), [1.0, 3.0, 9.0]
        )
        self.assertEqual(
            np.pad([1, 2, 3], (2, 1), mode="reflect").tolist(), [3, 2, 1, 2, 3, 2]
        )
        self.assertEqual(np.linspace(0, -5, 4, dtype=int).tolist(), [0, -2, -4, -5])
        self.assertEqual(np.gradient([0, 1, 4], edge_order=2).tolist(), [0.0, 2.0, 4.0])
        self.assertEqual(np.convolve([1, 2], [3, 4]).tolist(), [3, 10, 8])
        self.assertEqual(np.round(np.array([2.55], dtype="f4"), 1)[0], np.float32(2.6))

    def test_stats_and_polynomials(self):
        counts, edges = np.histogram([0, 1, 1, 2, 3, 4], bins=[0, 1, 2, 3])
        self.assertEqual(counts.tolist(), [1, 2, 2])
        self.assertEqual(edges.tolist(), [0, 1, 2, 3])
        out = np.empty((2,))
        self.assertIs(np.quantile([1, 3, 5], [0.25, 0.75], out=out), out)
        self.assertEqual(out.tolist(), [2.0, 4.0])
        p = np.poly1d([1, -3, 2])
        self.assertEqual(p(4), 6)
        np.testing.assert_allclose(
            np.polyfit([0, 1, 2, 3], [2, 0, 0, 2], 2), p.coeffs, atol=1e-12
        )
        np.testing.assert_allclose(
            np.sort_complex(np.roots([1, 0, 1])), [-1j, 1j], atol=1e-12
        )

    def test_records_matrices_dates(self):
        a = np.recarray(3, formats="i4,f8", names="x,y")
        a.y = 2
        a[1:].y[0] = 7
        self.assertEqual(a[1].y, 7.0)
        m = np.matrix([[2, 1], [3, 2]])
        np.testing.assert_allclose((m * m.I).A, np.eye(2), atol=1e-12)
        c = np.busdaycalendar(holidays=["2024-01-01"])
        self.assertEqual(
            str(np.busday_offset("2023-12-29", 1, busdaycal=c)), "2024-01-02"
        )
        self.assertEqual(np.busday_count("2024-01-02", "2024-01-05"), 3)
        self.assertFalse(np.is_busday("NaT"))

    def test_buffer_ownership(self):
        raw = bytearray(b"\x00\x02\x00\x04")
        a = np.frombuffer(raw, dtype=">i2")
        a[1] = 123
        self.assertEqual(raw[-1], 123)
        with self.assertRaises(ValueError):
            np.frombuffer(bytes(raw), dtype=">i2")[0] = 3
        with self.assertRaises(BufferError):
            np.from_dlpack(a)
        native = a.astype("=i2")
        b = np.from_dlpack(native)
        native[0] = 11
        self.assertEqual(b.tolist(), [11, 123])
        self.assertTrue(b.flags.writeable)
        native.setflags(write=False)
        self.assertFalse(np.from_dlpack(native).flags.writeable)
        obj = (ctypes.c_double * 2)(1.0, 3.0)
        v = np.ctypeslib.as_array(obj)
        v[1] = 6
        self.assertEqual(obj[1], 6.0)
        np.ctypeslib.as_ctypes(v)[0] = 4.0
        self.assertEqual(v[0], 4.0)

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "table.npy"
            np.save(path, np.arange(6).reshape(2, 3))
            mapped = np.load(path, mmap_mode="r+")
            mapped[:, 1] = 5
            mapped.flush()
            self.assertEqual(np.load(path).tolist(), [[0, 5, 2], [3, 5, 5]])
            with self.assertRaises(ValueError):
                np.load(path, max_header_size=2)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                np.load(path, mmap_mode="w+")
            self.assertEqual(path.read_bytes(), before)
            np.savez_compressed(path.with_suffix(""), x=mapped[1], y=mapped[:, 0])
            with np.load(path.with_suffix(".npz")) as data:
                self.assertIsInstance(data, np.lib.npyio.NpzFile)
                self.assertEqual(data["x"].tolist(), [3, 5, 5])
                self.assertEqual(data["y"].tolist(), [0, 3])
        f = io.BytesIO()
        np.save(f, np.array([None], dtype=object))
        f.seek(0)
        with self.assertRaises(ValueError):
            np.load(f)

    def test_text(self):
        a = np.loadtxt(io.StringIO("1,2\n3,4\n"), delimiter=",", dtype=int)
        self.assertEqual(a.tolist(), [[1, 2], [3, 4]])
        b = np.genfromtxt(io.StringIO("1,,3\n4,5,6"), delimiter=",", filling_values=7)
        self.assertEqual(b[0, 1], 7.0)
        buf = io.StringIO()
        np.savetxt(buf, a, fmt="%d")
        self.assertEqual(buf.getvalue(), "1 2\n3 4\n")

    def test_print_and_configuration(self):
        original = np.get_printoptions()
        with np.printoptions(precision=2):
            np.set_printoptions(sign="+")
            self.assertEqual(np.get_printoptions()["precision"], 2)
            self.assertIn("+1.23", np.array2string([1.2345]))
        self.assertEqual(np.get_printoptions(), original)
        size = np.getbufsize()
        try:
            self.assertEqual(np.setbufsize(32), size)
            self.assertEqual(np.getbufsize(), 32)
        finally:
            np.setbufsize(size)
        self.assertIn("Python Information", np.show_config(mode="dicts"))
        self.assertTrue(Path(np.get_include()).is_dir())
        buf = io.StringIO()
        with redirect_stdout(buf):
            np.show_runtime()
            np.info(np.polyfit, output=buf)
        self.assertIn("polyfit", buf.getvalue())
        self.assertIn("Python", buf.getvalue())

    def test_module_entry_points(self):
        self.assertTrue(np.__version__)
        self.assertIs(np.lib.scimath, np.emath)
        self.assertIs(np.rec.recarray, np.recarray)
        self.assertIs(np.core.asarray, np.asarray)
        self.assertIs(np.core.defchararray, np.char)
        self.assertEqual(np.core.numeric.arange(3).tolist(), [0, 1, 2])
        with redirect_stderr(io.StringIO()):
            self.assertTrue(np.test(verbose=0))
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal([0, 1], [0, 2])
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "example.f90"
            target = source.with_suffix(".pyf")
            source.write_text(
                "subroutine scale(x)\n  real :: x\nend subroutine scale\n"
            )
            np.f2py.run_main(["-h", str(target), "-m", "sample", str(source)])
            self.assertIn("subroutine scale(x)", target.read_text())
            self.assertIn("real :: x", target.read_text())
