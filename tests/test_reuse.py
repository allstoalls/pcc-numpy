"""Tests for the imported helpers with only the standard library installed."""

import ast
import importlib
import io
import pkgutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pcc_numpy as np
from pcc_numpy._core import _internal, _string_helpers, records
from pcc_numpy._utils import _inspect, _pep440, asbytes, asunicode
from pcc_numpy.lib import _iotools


class PythonReuse(unittest.TestCase):
    def test_header_and_contraction_plan(self):
        header = io.BytesIO()
        metadata = {"shape": (2, 3), "fortran_order": False, "descr": "<i8"}
        np.lib.format.write_array_header_1_0(header, metadata)
        self.assertEqual(header.tell() % 64, 0)
        header.seek(0)
        self.assertEqual(np.lib.format.read_magic(header), (1, 0))
        with self.assertRaises(ValueError):
            np.lib.format.read_magic(io.BytesIO(b"short"))
        self.assertEqual(np.rec.find_duplicate(["a", "a", "b"]), ["a"])
        path, report = np.einsum_path("ij,jk->ik", np.ones((2, 3)), np.ones((3, 5)))
        self.assertEqual(path, ["einsum_path", (0, 1)])
        self.assertIn("ij,jk->ik", report)

    def test_every_module_loads_without_numpy(self):
        before = set(sys.modules)
        names = pkgutil.walk_packages(np.__path__, np.__name__ + ".")
        for item in names:
            with self.subTest(module=item.name):
                module = importlib.import_module(item.name)
                path = Path(module.__file__)
                self.assertEqual(path.suffix, ".py")
                tree = ast.parse(path.read_bytes())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and not node.level:
                        modules = [node.module]
                    else:
                        continue
                    for dependency in modules:
                        self.assertIn(dependency.split(".")[0], sys.stdlib_module_names)
        self.assertFalse(
            any(k.split(".")[0] == "numpy" for k in set(sys.modules) - before)
        )
        for name in np.__all__:
            getattr(np, name)

    def test_upstream_tools(self):
        self.assertEqual(asunicode(asbytes("café")), "café")
        self.assertEqual(_string_helpers.english_upper("aäz"), "AäZ")
        self.assertLess(_pep440.Version("2.4.4rc1"), _pep440.Version("2.4.4"))
        self.assertFalse(_inspect.isfunction(np.ndim))
        self.assertTrue(_inspect.isfunction(np.ndim.__wrapped__))
        self.assertEqual(_internal._lcm(6, 8), 24)
        self.assertEqual(
            str(np.exceptions.AxisError(2, 1)),
            "axis 2 is out of bounds for array of dimension 1",
        )
        self.assertTrue(issubclass(np.linalg.LinAlgError, ValueError))
        self.assertTrue(issubclass(np.ma.MaskError, np.ma.MAError))
        self.assertEqual(np.ma.extras.flatten_inplace([[1, 2], [3], []]), [1, 2, 3])
        self.assertEqual(np.lib.NumpyVersion("2.4.4").major, 2)
        self.assertEqual(np.polynomial.polyutils.trimseq([0, 3, 0, 0]), [0, 3])
        self.assertEqual(np.polynomial.polyutils.mapparms([0, 4], [-1, 1]), (-1.0, 0.5))

    def test_io_helpers(self):
        source = io.BytesIO(b"abcde")
        source.seek(2)
        self.assertEqual(records.get_remaining_size(source), 3)
        self.assertEqual(source.tell(), 2)
        self.assertEqual(_iotools.LineSplitter([2, 3])("12345"), ["12", "345"])
        self.assertEqual(_iotools.LineSplitter(",")("a, b # extra"), ["a", "b"])
        self.assertTrue(_iotools.str2bool("TRUE"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "data.txt")
            path.write_text("a,b\n", encoding="utf-8")
            data = np.lib.npyio.DataSource(destpath=tmp)
            with data.open(str(path), mode="rt", encoding="utf-8") as stream:
                self.assertEqual(stream.read(), "a,b\n")

    def test_views_and_indices(self):
        a = np.arange(6).reshape(2, 3)
        self.assertEqual(np.shape(a), (2, 3))
        self.assertEqual(np.size(a, axis=(0, -1)), 6)
        self.assertEqual(np.index_exp[1], (1,))
        self.assertEqual(np.s_[:, -1], (slice(None), -1))
        self.assertEqual(list(np.ndindex(())), [()])
        self.assertEqual(list(np.ndindex((2, 0))), [])
        self.assertEqual(list(np.ndenumerate(a.T[::-1]))[1], ((0, 1), 5))
        self.assertEqual(list(np.lib.Arrayterator(a, 2).flat), list(range(6)))
        view = np.rot90(a)
        view[0, 1] = 8
        self.assertEqual(a[1, 2], 8)
        np.array_split(view, 2)[1][0, 0] = -1
        self.assertEqual(a[0, 0], -1)
        self.assertFalse(np.iterable(np.array(1)))
        self.assertIs(np.real(a), a)
        with self.assertRaises(ValueError):
            np.imag(a)[0, 1] = 1

    def test_copy_and_casting(self):
        a = np.arange(6).reshape(2, 3)
        with self.assertRaises(ValueError):
            np.reshape(a.T, 6, copy=False)
        b = np.reshape(a, 6, copy=True)
        b[0] = -1
        self.assertEqual(a[0, 0], 0)
        c = np.ravel(a[:, ::-1])
        self.assertEqual(c.strides, (8,))
        c[0] = -2
        self.assertEqual(a[0, 2], 2)
        out = np.zeros((2, 3), dtype=int)
        self.assertIs(np.stack([a[1], a[0]], out=out), out)
        self.assertEqual(out.tolist(), [[3, 4, 5], [0, 1, 2]])
        with self.assertRaises(TypeError):
            np.concatenate(([1.5], [2]), dtype=np.int64)
        with self.assertRaises(ValueError):
            np.stack(([1], [1, 2]))
        with self.assertRaises(np.exceptions.AxisError):
            a.swapaxes(0, 2)

    def test_grid_and_splits(self):
        self.assertEqual(np.eye(2, 3, 1, int).tolist(), [[0, 1, 0], [0, 0, 1]])
        self.assertEqual(
            np.fromfunction(lambda i, j: 2 * i + j, (2, 2), dtype=int).tolist(),
            [[0, 1], [2, 3]],
        )
        self.assertEqual(np.outer([1, -1], [2, 3]).tolist(), [[2, 3], [-2, -3]])
        x = np.arange(8).reshape(2, 2, 2)
        self.assertEqual(np.dstack(np.dsplit(x, 2)).tolist(), x.tolist())
        self.assertEqual(np.vstack(np.vsplit(x, 2)).tolist(), x.tolist())
        self.assertEqual(np.hstack(np.hsplit(x, 2)).tolist(), x.tolist())
        self.assertEqual(np.stack(np.unstack(x, axis=-1), axis=-1).tolist(), x.tolist())
        self.assertEqual(np.fft.fftfreq(4).tolist(), [0.0, 0.25, -0.5, -0.25])
        self.assertEqual(np.fft.rfftfreq(4).tolist(), [0.0, 0.25, 0.5])
        self.assertEqual(np.binary_repr(-5, 8), "11111011")
        self.assertEqual(np.base_repr(255, 16), "FF")
