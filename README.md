# pcc-numpy

How much of NumPy can we write in Python, right down to the inner loops?

We're building a NumPy-compatible array library in pure Python for
[PCC](https://github.com/allstoalls/pcc). You can read the
[matrix multiplication loop](pcc_numpy/_ops.py), run it on CPython and compile
the same code to a native executable with PCC. The library has no runtime
dependencies.

The [NumPy 2.4.4 inventory](docs/numpy-2.4.4/README.md) tracks the
[Python sources we reuse](docs/numpy-2.4.4/reuse.tsv), the
[implementation checklist](docs/numpy-2.4.4/README.md#pure-python-rewrite-checklist)
and the [C API slots](docs/numpy-2.4.4/c-api.tsv). To pick an issue, start
with the [migration guide](docs/migration.md).

## Try it

From the checkout, run `python -S example.py` with Python 3.11 or later.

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
```

You can also compile [example.py](example.py) with `pcc1` and its matching runtime.

```sh
mkdir -p build
pcc1 --backend self example.py -o build/example
./build/example
```

## What works today

- `array`, `asarray`, `zeros`, `ones` and integer `arange`. Inputs can be Python
  integers, floats or rectangular sequences of those values.
- Native-endian `int64` and `float64` storage. The two names are dtype
  descriptors. Scalar indexing returns Python numbers.
- Basic indexing, slices, ellipses, `newaxis`, `ndindex`, `ndenumerate` and
  flat iteration. Views share writes with the original array.
- C-order reshape and ravel, axis movement, transposes, flips, rotations,
  splitting, concatenation and stacking.
- Coordinate grids, identity matrices, real-valued outer products and
  frequency bins from `fft.fftfreq` and `fft.rfftfreq`.
- Broadcast addition and multiplication, and two-dimensional matrix products.
- `einsum_path` planning, NPY format magic and header writing. Executing
  `einsum` and loading or saving full NPY arrays are still open.

This is an early subset. Importing `pcc_numpy` leaves `numpy` available for
side-by-side comparisons. Advanced indexing, NumPy scalar types, general
ufunc dispatch and the NumPy C API are still open. Some namespaces expose
only helpers. For example, FFT transforms and linear solvers are pending.

## Where to start

[Storage](pcc_numpy/_dtype.py) uses a Python `bytearray` and a typed
`memoryview`. An [array](pcc_numpy/_array.py) keeps the owner alive across
views. The [layout code](pcc_numpy/_layout.py) works in element offsets.
The public `strides` property reports bytes. [Shape helpers](pcc_numpy/_shape.py)
use the same indexing operations as application code.

The first command runs the dependency-free tests. The second compares results
with an isolated installation of NumPy 2.4.4.

```sh
python -S -m unittest tests.test_arrays tests.test_reuse tests.test_inventory
uv run --no-project --python 3.14 --with numpy==2.4.4 python -m unittest tests.against_numpy tests.compare_reuse
```

We track three goals separately.

1. **Behavior and accuracy.** Add an operation with a small standalone test
   and a comparison against NumPy. Check shape, dtype, values, errors and
   whether writes propagate. A useful next operation is `sum` over one axis
   of a reversed view.
2. **Extension compatibility.** The first target is an unchanged downstream
   extension reading shape and strides and writing through a view using the
   NumPy C API. The implementation must stay in Python.
3. **Performance.** Compare PCC-compiled kernels against OpenBLAS and MKL
   using equal inputs, layouts and thread counts. Report numerical error
   alongside timings. These comparisons are pending.

## License and source

Original work is [MIT licensed](LICENSE). The [reuse record](docs/numpy-2.4.4/reuse.tsv)
maps each transfer to [NumPy 2.4.4](https://github.com/numpy/numpy/tree/v2.4.4/numpy).
See the [NumPy license](licenses/NUMPY.txt), [masked array notice](licenses/NUMPY-MA.txt)
and [packaging notice](licenses/PACKAGING.txt) for the imported Python code.
