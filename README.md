# pcc-numpy

How much of NumPy can we write in Python, right down to the inner loops?

We're building a NumPy-compatible array library in pure Python for
[PCC](https://github.com/allstoalls/pcc). You can read the
[matrix multiplication loop](pcc_numpy/_ops.py), run it on CPython and compile
the same code to a native executable with PCC. The library has no runtime
dependencies.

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
- Basic indexing, slicing, ellipses, `newaxis`, transpose via `.T`, C-order
  `reshape`, `copy` and `tolist`. Views share writes with the original array.
- `atleast_1d`, `atleast_2d`, `atleast_3d`, `flipud` and `fliplr`.
- Broadcast addition and multiplication, and two-dimensional matrix products.

This is an early subset. Importing `pcc_numpy` leaves `numpy` available for
side-by-side comparisons. Advanced indexing, NumPy scalar types, general
ufunc dispatch and the NumPy C API are still open.

## Where to start

[Storage](pcc_numpy/_dtype.py) uses a Python `bytearray` and a typed
`memoryview`. An [array](pcc_numpy/_array.py) keeps the owner alive across
views. The [layout code](pcc_numpy/_layout.py) works in element offsets.
The public `strides` property reports bytes. [Shape helpers](pcc_numpy/_shape.py)
use the same indexing operations as application code.

The first command runs the dependency-free tests. The second compares results
with an isolated installation of NumPy 2.4.4.

```sh
python -S -m unittest tests.test_arrays
uv run --no-project --python 3.14 --with numpy==2.4.4 python -m unittest tests.against_numpy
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

Original code is [MIT licensed](LICENSE). The five functions in
[`_shape.py`](pcc_numpy/_shape.py) adapt Python code from NumPy 2.4.4
[`shape_base.py`](https://github.com/numpy/numpy/blob/v2.4.4/numpy/_core/shape_base.py)
and [`_twodim_base_impl.py`](https://github.com/numpy/numpy/blob/v2.4.4/numpy/lib/_twodim_base_impl.py)
under the [NumPy BSD license](licenses/NUMPY.txt). They use local array
conversion and indexing and omit NumPy's subclass dispatch decorators.
