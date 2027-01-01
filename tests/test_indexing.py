"""Advanced indexing and mask regressions without a reference installation."""

import unittest

import pcc_numpy as np


class AdvancedIndices(unittest.TestCase):
    def test_flat_mask_write_and_object_aliases(self):
        a = np.arange(6).reshape(2, 3)
        view = a.T[:, ::-1]
        mask = np.array([True, False, True, True, False, True])
        self.assertEqual(view.flat[mask].tolist(), [3, 4, 1, 2])
        view.flat[mask] = [8, 9]
        self.assertEqual(a.tolist(), [[0, 8, 9], [8, 9, 5]])
        item = np.array(0)
        values = np.array([item, None])
        self.assertIs(values[[0]][0], item)
        with self.assertRaises(IndexError):
            view.flat[None]

    def test_identity_lookup_does_not_compare_keys(self):
        from pcc_numpy._core._multiarray_tests import identityhash_tester

        a, b = [], []
        pairs = [((a,), 1), ((b,), 2), ((a,), None)]
        self.assertEqual(identityhash_tester(1, pairs), 1)

    def test_broadcast_metadata_and_writes(self):
        out, _ = np.broadcast_arrays(0, np.ones(3))
        with self.assertWarns(FutureWarning):
            self.assertTrue(out.flags.writeable)
        with self.assertWarns(DeprecationWarning):
            out[1] = 5
        self.assertEqual(out.tolist(), [5, 5, 5])
        a = np.arange(4, dtype="i4")
        a.dtype = [("empty", "0i4"), ("pair", "2i4")]
        self.assertEqual(a["empty"].shape, (2, 0))
        self.assertEqual(a["pair"].tolist(), [[0, 1], [2, 3]])

    def test_separated_and_adjacent_blocks(self):
        x = np.arange(60).reshape(3, 4, 5)
        rows, cols = [[0], [2]], [0, -1]
        self.assertEqual(x[rows, :, cols].shape, (2, 2, 4))
        self.assertEqual(x[:, rows, cols].shape, (3, 2, 2))
        self.assertEqual(x[:, rows, cols][1].tolist(), [[20, 24], [30, 34]])
        self.assertEqual(x[:, [0, 1], ..., 2].shape, (2, 3))
        self.assertEqual(x[:, [0, 1], 2].shape, (3, 2))
        self.assertEqual(x[1, :, [0, 1]].shape, (2, 4))
        self.assertEqual(x[None, [1, 0], :, [3, 2]].shape, (2, 1, 4))

    def test_copies_and_overlapping_assignment(self):
        a = np.arange(12).reshape(3, 4)
        selected = a[:, [2, 1]]
        selected[0, 0] = -1
        self.assertEqual(a[0, 2], 2)
        a[:, [2, 1]] = a[:, 1:3]
        self.assertEqual(a[1].tolist(), [4, 6, 5, 7])
        a[np.array(1)][0] = -10
        self.assertEqual(a[1, 0], 4)
        a[1][0] = -5
        self.assertEqual(a[1, 0], -5)
        v = np.array([2, 0, 1])
        v[v] = [11, 12, 13]
        self.assertEqual(v.tolist(), [12, 13, 11])
        with self.assertRaises(IndexError):
            v[[1, 5]] = [10, 20]
        self.assertEqual(v.tolist(), [12, 13, 11])

    def test_mask_rank_and_boolean_scalars(self):
        x = np.arange(12).reshape(2, 3, 2)
        mask = [[True, False, True], [False, True, False]]
        self.assertEqual(x[mask].tolist(), [[0, 1], [4, 5], [8, 9]])
        self.assertEqual(x[mask, [1, 0, 1]].tolist(), [1, 4, 9])
        self.assertEqual(x[:, True, ...].shape, (2, 1, 3, 2))
        self.assertEqual(x[np.bool_(False)].shape, (0, 2, 3, 2))
        self.assertEqual(x[[]].shape, (0, 3, 2))
        self.assertEqual(x[np.zeros((0, 3), bool)].shape, (0, 2))
        self.assertEqual(np.array(5)[True].tolist(), [5])
        with self.assertRaises(IndexError):
            x[[True]]
        with self.assertRaises(IndexError):
            x[np.array([], dtype=float)]
        with self.assertRaises(IndexError):
            x[[0, 1], [0, 1, 2]]
        with self.assertRaises(TypeError):
            x[x > 0] = [[1]]

    def test_repeated_updates_and_mask_overlap(self):
        x = np.zeros((3, 2), int)
        x[[1, 1]] += 1
        self.assertEqual(x[1].tolist(), [1, 1])
        np.add.at(x, ([1, 1], slice(None)), [[1, 3], [4, 5]])
        self.assertEqual(x[1].tolist(), [6, 9])
        np.negative.at(x, x > 7)
        self.assertEqual(x[1].tolist(), [6, -9])
        a = np.arange(6)
        a[a < 4] = a[2:]
        self.assertEqual(a.tolist(), [2, 3, 4, 5, 4, 5])
        b = np.array([True, True, False, True])
        b[b] = False
        self.assertFalse(b.any())

    def test_noncontiguous_and_structured_arrays(self):
        a = np.arange(12).reshape(3, 4)[:, ::-1]
        a[[0, 2], [-1, 0]] = [-1, -2]
        self.assertEqual(a[0, 3], -1)
        self.assertEqual(a[2, 0], -2)
        a.flat[1::4] = [30, 40, 50]
        self.assertEqual(a[:, 1].tolist(), [30, 40, 50])
        records = np.array(
            [(1, 9, 3), (4, 7, 6)], dtype=[("x", "i4"), ("y", "i4"), ("z", "i4")]
        )
        view = records[["z", "x"]]
        view[0] = (40, 10)
        self.assertEqual(records[0], (10, 9, 40))
        records["y"][[0, 1]] = [5, 2]
        self.assertEqual(records[[1, 0]].tolist(), [(4, 2, 6), (10, 5, 40)])

    def test_cross_indices_and_coordinate_conversion(self):
        x = np.arange(12).reshape(3, 4)
        self.assertEqual(
            x[np.ix_([2, 1], [True, False, False, True])].tolist(), [[8, 11], [4, 7]]
        )
        coords = np.unravel_index([1, 5, 11], x.shape, order="F")
        self.assertEqual(x[coords].tolist(), [4, 9, 11])
        self.assertEqual(
            np.ravel_multi_index(coords, x.shape, order="F").tolist(), [1, 5, 11]
        )
        self.assertEqual(
            np.ravel_multi_index(
                ([-1, 3], [8, -1]), (3, 4), mode=("wrap", "clip")
            ).tolist(),
            [11, 0],
        )
        self.assertEqual(np.argwhere(x >= 10).tolist(), [[2, 2], [2, 3]])
        self.assertEqual(np.argwhere(1).shape, (1, 0))
        self.assertEqual(np.argwhere(0).shape, (0, 0))

    def test_take_put_and_clip(self):
        a = np.arange(6).reshape(2, 3)
        self.assertEqual(
            a.take([3, -1], axis=1, mode="clip").tolist(), [[2, 0], [5, 3]]
        )
        self.assertEqual(np.take(a, [7, -8], mode="wrap").tolist(), [1, 4])
        out = np.empty((2, 2), int)
        self.assertIs(a.take([1, 0], axis=1, out=out), out)
        self.assertEqual(out.tolist(), [[1, 0], [4, 3]])
        b = a.T
        b.put([0, -1, 3], [7, 8])
        self.assertEqual(a.tolist(), [[7, 1, 2], [3, 7, 8]])
        np.put_along_axis(b, np.array([[0], [1], [0]]), 9, axis=1)
        self.assertEqual(b.tolist(), [[9, 3], [1, 9], [9, 8]])
        np.put_along_axis(b, np.array([0, 1]), [4, 6], axis=None)
        self.assertEqual(a[:, 0].tolist(), [4, 6])
        self.assertEqual(
            np.take_along_axis(b, np.array([[1, 0]]), axis=-1).tolist(),
            [[6, 4], [9, 1], [8, 9]],
        )

    def test_masks_have_distinct_write_rules(self):
        mask = [False, True, False, True, True]
        a, b = np.zeros(5, int), np.zeros(5, int)
        np.putmask(a, mask, [10, 20])
        np.place(b, mask, [10, 20])
        self.assertEqual(a.tolist(), [0, 20, 0, 20, 10])
        self.assertEqual(b.tolist(), [0, 10, 0, 20, 10])
        self.assertEqual(np.extract(mask, b).tolist(), [10, 20, 10])
        self.assertEqual(b.compress(mask).tolist(), [10, 20, 10])
        self.assertEqual(np.flatnonzero(b).tolist(), [1, 3, 4])
        np.copyto(b, b[::-1], where=mask)
        self.assertEqual(b.tolist(), [0, 20, 0, 10, 0])
        with self.assertRaises(ValueError):
            np.place(a, mask, [])
        with self.assertRaises(ValueError):
            np.copyto(np.broadcast_to(a, (2, 5)), 0)

    def test_selection_and_triangles(self):
        a = np.arange(6).reshape(2, 3)
        self.assertEqual(np.where(a < 2, a, -1).tolist(), [[0, 1, -1], [-1, -1, -1]])
        self.assertEqual(
            np.select([a < 2, a < 4], [9, 8], default=7).tolist(),
            [[9, 9, 8], [8, 7, 7]],
        )
        self.assertEqual(
            np.choose([0, 1, 0], [a, -a]).tolist(), [[0, -1, 2], [3, -4, 5]]
        )
        self.assertEqual(a[np.triu_indices_from(a, k=1)].tolist(), [1, 2, 5])
        self.assertEqual(np.tril(a).tolist(), [[0, 0, 0], [3, 4, 0]])
        np.fill_diagonal(a, -1)
        self.assertEqual(a.tolist(), [[-1, 1, 2], [3, -1, 5]])
        self.assertEqual(
            np.diag([4, 5], -1).tolist(), [[0, 0, 0], [4, 0, 0], [0, 5, 0]]
        )

    def test_bit_masks(self):
        a = np.array([[1, 0, 1], [0, 0, 1]], bool)
        self.assertEqual(np.packbits(a, axis=-1).tolist(), [[160], [32]])
        small = np.packbits(a, axis=0, bitorder="little")
        self.assertEqual(small.tolist(), [[1, 0, 3]])
        self.assertEqual(
            np.unpackbits(small, axis=0, count=2, bitorder="little").tolist(),
            a.tolist(),
        )
        self.assertEqual(
            np.unpackbits(np.packbits(a), count=-2).tolist(), [1, 0, 1, 0, 0, 1]
        )

    def test_index_grids_and_axis_functions(self):
        rows, cols = np.ogrid[:3, 1:5:3j]
        self.assertEqual((rows.shape, cols.shape), ((3, 1), (1, 3)))
        self.assertEqual((rows + cols).tolist(), [[1, 3, 5], [2, 4, 6], [3, 5, 7]])
        self.assertEqual(
            np.mgrid[:2, 1:3].tolist(), [[[0, 0], [1, 1]], [[1, 2], [1, 2]]]
        )
        self.assertEqual(np.r_[0:4:2, 7, 1:3].tolist(), [0, 2, 7, 1, 2])
        self.assertEqual(np.c_[1:3, [4, 5]].tolist(), [[1, 4], [2, 5]])
        x = np.arange(12).reshape(3, 4)
        self.assertEqual(np.apply_along_axis(np.sum, 1, x).tolist(), [6, 22, 38])
        self.assertEqual(np.apply_over_axes(np.sum, x, [0, 1]).tolist(), [[66]])

    def test_byte_overlap(self):
        x = np.arange(20, dtype="i4")
        self.assertTrue(np.shares_memory(x, x[::-2]))
        self.assertFalse(np.shares_memory(x, x[[1, 2]]))
        self.assertFalse(np.shares_memory(x, x[x > 10]))
        self.assertFalse(np.shares_memory(x[::2], x[1::2]))
        self.assertTrue(np.may_share_memory(x[::2], x[1::2]))
        self.assertTrue(np.shares_memory(x[1:2], x.view("u1")[7:8]))
        self.assertFalse(np.shares_memory(x[:0], x))
        with self.assertRaises(np.exceptions.TooHardError):
            np.shares_memory(x, x, max_work=0)
        z = np.array([1 + 2j, 3 + 4j])
        self.assertFalse(np.shares_memory(z.real, z.imag))
        self.assertTrue(np.shares_memory(z, z.imag))
