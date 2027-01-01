"""Check Python sorting, rank selection and membership on strided values."""

import unittest

import pcc_numpy as np


class Ordering(unittest.TestCase):
    def test_modes_and_indices(self):
        data = [(19 * i) % 37 for i in range(37)]
        a = np.array(data)
        for kind in ("quicksort", "heapsort", "mergesort", "stable"):
            with self.subTest(kind=kind):
                self.assertEqual(np.sort(a, kind=kind).tolist(), list(range(37)))
                self.assertEqual(a[np.argsort(a, kind=kind)].tolist(), list(range(37)))
        self.assertEqual(a.tolist(), data)
        ties = np.array([3, 1, 1, 4, 1, 2, 3])
        self.assertEqual(ties.argsort(stable=True).tolist(), [1, 2, 4, 5, 0, 6, 3])
        self.assertEqual(np.argsort(np.array(3)).tolist(), [0])
        self.assertEqual(np.sort(np.empty((2, 0))).shape, (2, 0))
        with self.assertRaises(ValueError):
            np.sort(a, kind="stable", stable=True)
        with self.assertRaises(ValueError):
            np.sort(a, kind="invalid")

    def test_inplace_strides_and_readonly(self):
        a = np.array([[6, 2, 3], [1, 4, 0]])
        self.assertIsNone(a[:, ::-1].sort())
        self.assertEqual(a.tolist(), [[6, 3, 2], [4, 1, 0]])
        a.T.sort()
        self.assertEqual(a.tolist(), [[4, 1, 0], [6, 3, 2]])
        with self.assertRaises(ValueError):
            a.diagonal().sort()
        with self.assertRaises(TypeError):
            a.sort(axis=None)
        self.assertEqual(np.sort(a, axis=None).tolist(), [0, 1, 2, 3, 4, 6])

    def test_special_values_and_fields(self):
        a = np.array([np.nan, 3.0, -np.inf, np.inf, np.nan, -1.0])
        self.assertEqual(a.argsort(stable=True).tolist(), [2, 5, 1, 3, 0, 4])
        z = np.array(
            [
                complex(np.nan, 2),
                complex(1, np.nan),
                3 + 2j,
                3 - 1j,
                complex(np.nan, np.nan),
            ]
        )
        self.assertEqual(z.argsort(stable=True).tolist(), [3, 2, 1, 0, 4])
        t = np.array(["NaT", "2020-04-02", "2017-06-01"], dtype="M8[D]")
        self.assertEqual(t.argsort().tolist(), [2, 1, 0])
        records = np.array([(2, 1), (0, 2), (1, 1)], dtype=[("x", "i4"), ("y", "i2")])
        self.assertEqual(records.argsort(order="y").tolist(), [2, 0, 1])
        with self.assertRaises(ValueError):
            records.sort(order=["y", "y"])

    def test_partition_and_index_agreement(self):
        a = np.array([7, 5, 0, 2, 4, 9, 3, 6, 8, 1])
        p = np.partition(a, [2, 6, -1])
        self.assertEqual(p.tolist(), a[a.argpartition([2, 6, -1])].tolist())
        self.assertEqual(p[[2, 6, 9]].tolist(), [2, 6, 9])
        for k in (2, 6, 9):
            self.assertTrue((p[:k] <= p[k]).all())
            self.assertTrue((p[k:] >= p[k]).all())
        a[::-1].partition(4)
        self.assertEqual(a[-5], 4)
        self.assertEqual(np.partition([], 0).size, 0)
        with self.assertRaises(ValueError):
            np.partition(a, 10)
        with self.assertRaises(TypeError):
            np.partition(a, 1.5)

    def test_lexsort_search_and_bins(self):
        self.assertEqual(
            np.lexsort(([2, 1, 0, 1], [0, 0, 1, 0])).tolist(), [1, 3, 0, 2]
        )
        a = np.array([4, 1, 2, 2, 10])
        self.assertEqual(
            a.searchsorted([0, 1, 2, 11], sorter=a.argsort()).tolist(), [0, 0, 1, 5]
        )
        self.assertEqual(
            np.searchsorted(
                [1.0, 2.0, 2.0, np.nan], [2, np.nan], side="right"
            ).tolist(),
            [3, 4],
        )
        self.assertEqual(np.digitize([0, 1, 2, 3], [2, 1, 0]).tolist(), [2, 1, 0, 0])
        with self.assertRaises(ValueError):
            np.digitize([1], [1, 0, 2])
        self.assertEqual(np.sort_complex([3, 1, 2]).tolist(), [1 + 0j, 2 + 0j, 3 + 0j])

    def test_unique_and_membership(self):
        a = np.array([[3, 2], [2, 1], [3, 2]])
        values, indices, inverse, counts = np.unique(a, True, True, True, axis=0)
        self.assertEqual(values[inverse].tolist(), a.tolist())
        self.assertEqual(indices.tolist(), [1, 0])
        self.assertEqual(counts.tolist(), [1, 2])
        result = np.unique_all(a)
        self.assertEqual(result.values[result.inverse_indices].tolist(), a.tolist())
        self.assertEqual(result.counts.tolist(), [1, 3, 2])
        self.assertEqual(np.unique([np.nan, 1, np.nan]).size, 2)
        self.assertEqual(np.unique_counts([np.nan, 1, np.nan]).values.size, 3)
        for kind in ("sort", "table", None):
            self.assertEqual(
                np.isin(a, [2], kind=kind).tolist(),
                [[False, True], [True, False], [False, True]],
            )
        self.assertEqual(np.setxor1d([1, 2, 2, 3], [2, 4]).tolist(), [1, 3, 4])
        self.assertEqual(np.setdiff1d(a, [1, 3]).tolist(), [2])
        self.assertEqual(np.union1d(a, [4]).tolist(), [1, 2, 3, 4])
        self.assertEqual(
            [x.tolist() for x in np.intersect1d(a, [1, 4, 2], return_indices=True)],
            [[1, 2], [3, 1], [0, 2]],
        )
