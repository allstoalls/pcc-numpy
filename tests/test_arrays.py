import unittest

import pcc_numpy as np


class ArrayTests(unittest.TestCase):
    def test_nested_object_allocation_and_unsized_void(self):
        for ctor in (np.empty, np.ndarray):
            a = ctor(3, dtype="O,(2,)O")
            self.assertEqual(a["f0"].tolist(), [None] * 3)
            self.assertEqual(a["f1"].tolist(), [[None, None]] * 3)
            self.assertEqual(a.tobytes(), np.array(None).tobytes() * 9)
            self.assertEqual(np.zeros_like(a)["f1"].tolist(), [[0, 0]] * 3)
        self.assertEqual(np.array([b"ab", b"cd"], dtype="V").dtype, "V2")
        self.assertRaises(TypeError, np.array, [b"a", b"bc"], "V")
        a = np.array([b"ab", b"cd"], dtype=object)
        self.assertEqual(a.astype("V").tobytes(), b"abcd")

    def test_copy_owner_and_bounds(self):
        a = np.array([1, 2], dtype="i,i")
        scalar = a[0]
        self.assertIs(np.asarray(scalar).base, scalar)
        self.assertIsNone(np.asarray(scalar, dtype=a.dtype).base)
        self.assertRaises(ValueError, np.array, a, dtype="f8,f8", copy=False)

        class Provider:
            __array_interface__ = dict(np.arange(4).__array_interface__)

        p = Provider()
        b = np.asarray(p)
        self.assertEqual(b.tolist(), [0, 1, 2, 3])
        self.assertIs(b.base, p)
        p.__array_interface__["shape"] = (5,)
        self.assertRaises(ValueError, np.asarray, p)

    def test_pickle_transposed_axes_and_writeback(self):
        import pickle
        from pcc_numpy._core import _multiarray_tests as helpers

        a = np.arange(24).reshape(3, 2, 4).transpose(2, 0, 1)
        self.assertEqual(pickle.loads(pickle.dumps(a, 5)).tolist(), a.tolist())
        temp = helpers.npy_create_writebackifcopy(a)
        self.assertFalse(a.flags.writeable)
        temp[0, 0, 0] = -1
        helpers.npy_resolve(temp)
        self.assertTrue(a.flags.writeable)
        self.assertEqual(a[0, 0, 0], -1)
        self.assertIsNone(temp.base)

    def test_nested_array_protocols(self):
        class Wrap:
            def __array__(self, dtype=None, copy=None):
                return np.array([2, 3], dtype=dtype)

        self.assertEqual(np.array([Wrap(), Wrap()]).tolist(), [[2, 3], [2, 3]])
        a = np.array([3, 4])
        owner = np.asarray(a, dtype=np.dtype(a.dtype, metadata={"tag": 42}))
        self.assertTrue(np.shares_memory(a, owner))
        self.assertEqual(owner.dtype.metadata, {"tag": 42})
        out = np.empty(1, object)
        out[:] = [a]
        self.assertIs(out[0], a)
        loop = []
        loop.append(loop)
        recursive = np.array(loop, dtype=object)
        self.assertEqual(recursive.ndim, 64)
        self.assertIs(recursive.item(), loop)
        self.assertRaises(ValueError, np.array, loop)
        self.assertEqual(a.astype("(2,2)f").shape, (2, 2, 2))

    def test_storage_and_conversion(self):
        a = np.array([[1, 2], [3, 4]])
        self.assertEqual((a.shape, a.strides, a.size), ((2, 2), (16, 8), 4))
        self.assertEqual(a.dtype, np.int64)
        self.assertIs(np.asarray(a), a)
        self.assertIsNot(np.array(a), a)
        b = np.asarray(a, dtype="float64")
        b[0, 0] = 2.5
        self.assertEqual(a[0, 0], 1)
        self.assertEqual(b.tolist(), [[2.5, 2.0], [3.0, 4.0]])
        self.assertEqual(np.array([1, 0.5]).dtype, np.float64)

    def test_scalar_and_empty(self):
        scalar = np.array(7)
        self.assertEqual((scalar.shape, scalar.size, scalar[()]), ((), 1, 7))
        scalar[...][()] = 9
        self.assertEqual(scalar.tolist(), 9)
        self.assertEqual(np.array([[], []]).shape, (2, 0))
        self.assertEqual(np.zeros((2, 0, 3)).tolist(), [[], []])
        self.assertEqual(np.arange(0).reshape(-1, 3).shape, (0, 3))

    def test_reinterpret_empty_and_singleton_axes(self):
        empty = np.empty((0, 3)).view("u4")
        self.assertEqual((empty.shape, empty.strides), ((0, 6), (0, 4)))
        a = np.zeros((3, 2), dtype="u8")
        halves = a[:, ::3].view("u4")
        halves[...] = 1
        self.assertEqual(a.tolist(), [[2**32 + 1, 0]] * 3)
        with self.assertRaises(ValueError):
            a[:, ::-1].view("u4")

    def test_views_keep_the_owner(self):
        owner = np.arange(12)
        view = owner.reshape(3, 4).T[::-2, ..., np.newaxis]
        self.assertIs(view.base, owner)
        self.assertEqual(view.strides, (-16, 32, 0))
        view[0, 1, 0] = -1
        self.assertEqual(owner[7], -1)
        copy = view.copy()
        self.assertIsNone(copy.base)
        copy[...] = 0
        self.assertEqual(view[0, 1, 0], -1)

    def test_reshape_views_and_copies(self):
        a = np.arange(12)
        b = a[::2].reshape(2, -1)
        b[-1, -1] = 99
        self.assertEqual(a[10], 99)
        flat = b.T.reshape(-1)
        self.assertEqual(flat.tolist(), [0, 6, 2, 8, 4, 99])
        flat[0] = -1
        self.assertEqual(a[0], 0)

    def test_overlapping_assignment_and_broadcast(self):
        a = np.arange(6)
        a[1:] = a[:-1]
        self.assertEqual(a.tolist(), [0, 0, 1, 2, 3, 4])
        a[::-1] = a
        self.assertEqual(a.tolist(), [4, 3, 2, 1, 0, 0])
        b = a.reshape(2, 3)
        b[:, :] = b[:, :1]
        self.assertEqual(b.tolist(), [[4, 4, 4], [1, 1, 1]])

    def test_shape_helpers_use_views(self):
        a = np.arange(3)
        self.assertIs(np.atleast_1d(a), a)
        row, scalar = np.atleast_2d(a, 4)
        self.assertEqual(scalar.shape, (1, 1))
        np.fliplr(row)[0, 0] = 17
        self.assertEqual(a[-1], 17)
        self.assertEqual(np.atleast_3d(a).shape, (1, 3, 1))
        self.assertEqual(np.flipud(a).tolist(), [17, 1, 0])

    def test_arithmetic_and_promotions(self):
        a = np.arange(3).reshape(3, 1)
        b = 0.5 * (a + [2, 4])
        self.assertEqual(b.dtype, np.float64)
        self.assertEqual(b.tolist(), [[1.0, 2.0], [1.5, 2.5], [2.0, 3.0]])
        self.assertEqual((np.ones((0, 1)) + a.T).shape, (0, 3))
        self.assertEqual((np.array([2**63 - 1]) + 1)[0], -(2**63))
        self.assertEqual((np.array([2**62]) * 4)[0], 0)
        with self.assertRaises(OverflowError):
            np.array([2**63], dtype="int64")

    def test_strided_matmul_and_empty_contraction(self):
        a = np.arange(6).reshape(2, 3)[:, ::-1]
        self.assertEqual((a @ a.T).tolist(), [[5, 14], [14, 50]])
        self.assertEqual((np.zeros((2, 0)) @ np.ones((0, 1))).tolist(), [[0.0], [0.0]])

    def test_unsupported_inputs_fail_explicitly(self):
        self.assertEqual(np.zeros(2, dtype="complex128").tolist(), [0j, 0j])
        self.assertEqual(np.array(["1", "2"]).tolist(), ["1", "2"])
        with self.assertRaises(TypeError):
            np.zeros(2, dtype="invalid")
        self.assertEqual(np.arange(3)[[1, 0]].tolist(), [1, 0])
        with self.assertRaises(IndexError):
            np.arange(3)[[1.0, 0.0]]
        self.assertEqual(np.matmul([1], [2]), 2)
        with self.assertRaises(ValueError):
            np.matmul([1, 2], [2])
