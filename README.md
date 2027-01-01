# pcc-numpy

How much of NumPy can we write in Python, right down to the inner loops?

We're building a NumPy-compatible array library in pure Python for
[PCC](https://github.com/allstoalls/pcc). You can read the
[matrix multiplication loop](pcc_numpy/_ufunc.py), run it on CPython and compile
the same source with PCC as compiler support develops. The library has no
runtime dependencies. The [native example check](docs/numerics.md#pcc-compiler-dependency)
is pending on the compiler revision with `complex` subclass support.

The [NumPy 2.4.4 inventory](docs/numpy-2.4.4/README.md) tracks the
[Python sources we reuse](docs/numpy-2.4.4/reuse.tsv), the
[implementation checklist](docs/numpy-2.4.4/README.md#pure-python-rewrite-checklist)
and the [C API slots](docs/numpy-2.4.4/c-api.tsv). To pick an issue, start
with the [migration guide](docs/migration.md).

All 497 names in NumPy 2.4.4's top-level `__all__` on macOS arm64 resolve
in `pcc_numpy`. Linux x86-64 also exposes `float128` and `complex256`.
The [submodule inventory](docs/submodules.md) also checks 1,692 members of
modules and classes. The [top-level guide](docs/top-level.md) describes the
behavior we test and the limits of the implementations.

[Upstream tests](docs/upstream-tests.md) exercise complete NumPy test files
against this package in isolation. The dependency-free checks include 26,610
floating-point vectors with per-input error limits and 10,000 raw random
generator outputs from the release.

## Try it

PCC and pcc-numpy target exactly Python 3.15.3. From the checkout, run
`uv run --no-project --python 3.15.3 python -S example.py`.

```python
import pcc_numpy as np

a = np.arange(6).reshape(2, 3)
last_column = a[:, -1]
last_column[0] = 10
print(a.tolist())  # [[0, 1, 10], [3, 4, 5]]
print((a + np.atleast_2d([1, 2, 3])).tolist())  # [[1, 3, 13], [4, 6, 8]]
b = np.fliplr(a)
print((b @ b.T).tolist())  # [[101, 54], [54, 50]]
columns = np.hsplit(a, 3)
print(np.rot90(np.hstack(columns)).tolist())  # [[10, 5], [1, 4], [0, 3]]
print(np.einsum_path("ij,jk->ik", a, a.T)[0])  # ['einsum_path', (0, 1)]
print(np.einsum("ij,kj->ik", a, a).tolist())  # [[101, 54], [54, 50]]
```

[The numerical guide](docs/numerics.md) walks through dtype selection,
masked ufuncs, reductions and the native compiler check for the example.

## What works today

- Array creation, typed scalars, casting and promotion. Numeric storage covers
  booleans, signed and unsigned integers, real floating point and complex
  numbers. Selected date, string, object and record operations are available.
- [Indexing and masks](docs/numerics.md#indexing-and-masks). Basic slices
  keep the original storage. Integer arrays and boolean masks gather a
  copy. Indexed assignment writes to the original, including strided views.
- [Sorting and selection](docs/numerics.md#sorting-and-selection) with direct
  and indirect sorts, partitions, binary search, membership and unique values.
- C and Fortran memory order, strided iterators, axis movement, transposes,
  splitting, stacking, padding and repeating array elements.
- Real, complex and Hermitian FFTs, including multidimensional transforms,
  frequency shifts and bins.
- Linear solves, QR and Cholesky factorizations, singular values, eigenpairs,
  least squares and matrix norms.
- Polynomial, Chebyshev, Legendre, Hermite, HermiteE and Laguerre series.
- Masked arrays, structured records, field conversions and sliding windows.
- Seeded PCG64, PCG64DXSM, MT19937, SFC64 and Philox streams.
- All 106 top-level NumPy 2.4.4 ufunc names, including aliases. The Python
  implementation supports broadcasting, masks, output buffers, reductions,
  scans, indexed updates and batched matrix products.
- Reductions and statistics including `sum`, `prod`, extrema, mean, variance,
  standard deviation, cumulative operations and NaN-aware variants.
- [Tensor products and contractions](docs/numerics.md#tensor-products-and-contractions)
  including `dot`, `inner`, `vdot`, `tensordot`, `kron`, `einsum` and
  `linalg.multi_dot`. Both `diagonal` and `trace` accept arbitrary axis pairs.
- Quantiles, histograms, interpolation, finite differences, windows,
  convolution, polynomial arithmetic and least-squares fits.
- NPY and NPZ reading and writing, memory maps, delimited text and
  standard-library buffers. Calendar operations accept week masks and holidays.

Importing `pcc_numpy` leaves `numpy` available for side-by-side comparisons.
Names and categories match the checked reference. Numerical accuracy on
difficult inputs, custom subclasses, specialized loops, native performance
and the NumPy C API still need separate qualification.

## Where to start

[Numeric storage](pcc_numpy/_storage.py) uses a Python `bytearray` and a typed
`memoryview`. An [array](pcc_numpy/_array.py) keeps the owner alive across
views. The [layout code](pcc_numpy/_layout.py) works in element offsets.
The public `strides` property reports bytes. [Shape helpers](pcc_numpy/_shape.py)
use the same indexing operations as application code.

The first command runs the dependency-free tests. The second compares results
with an [isolated build of NumPy 2.4.4](docs/migration.md#reference-environment)
on the same CPython 3.15.3 version. Set up that environment once before the
second command.

```sh
uv run --no-project --python 3.15.3 python -S -m unittest tests.test_arrays tests.test_reuse tests.test_inventory tests.test_numeric tests.test_indexing tests.test_sorting tests.test_top_level tests.test_submodules tests.test_reference_vectors
build/ref-python3153/bin/python -m unittest tests.against_numpy tests.compare_reuse tests.compare_numeric tests.compare_indexing tests.compare_sorting tests.compare_top_level tests.compare_submodules
```

We track three goals separately.

1. **Behavior and accuracy.** Add an operation with a small standalone test
   and a comparison against NumPy. Check shape, dtype, values, errors and
   whether writes propagate. Keep checking cancellation in floating reductions
   and the precision of complex functions near their branch cuts.
2. **Extension compatibility.** The first target is an unchanged downstream
   extension reading shape and strides and writing through a view using the
   NumPy C API. The implementation must stay in Python.
3. **Performance.** Compare the same pcc-numpy workload compiled by `pcc0`
   and `pcc1` with official NumPy 2.4.4 on CPython 3.15.3. All three use
   Python 3.15.3, identical inputs, layouts and thread counts. Report compiler
   identity, numerical error and runtime separately from compilation time.
   These measurements are pending.

## License and source

Original work is [MIT licensed](LICENSE). The [reuse record](docs/numpy-2.4.4/reuse.tsv)
maps each transfer to [NumPy 2.4.4](https://github.com/numpy/numpy/tree/v2.4.4/numpy).
See the [NumPy license](licenses/NUMPY.txt), [masked array notice](licenses/NUMPY-MA.txt),
[random algorithm notices](licenses/NUMPY-RANDOM.txt) and [packaging notice](licenses/PACKAGING.txt) for the imported Python code.
