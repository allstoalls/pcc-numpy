# Running the NumPy 2.4.4 tests

The [test inventory](numpy-2.4.4/tests.tsv) tracks 195 Python test files in the
NumPy source archive. The mirror in [tests/upstream](../tests/upstream)
contains 144 test files with 6,718 test definitions, plus 47 helpers and data
files. Parametrization changes the number of cases that pytest runs.

## What runs

Each group runs whole files. The [group list](../tools/numpy_upstream.py)
and the `group` column in the inventory identify the 141 files enabled in CI.
Run one group at a time in a fresh interpreter. The runner requires an
environment without NumPy and disables automatic pytest plugin loading.
For `display`, `scalarmath`, `statistics`, `operations` and `descriptors`, Hypothesis imports
`numpy` by name. The isolated runner binds
that name and the typing and random modules to their `pcc_numpy` equivalents
during the test and verifies each binding on exit.
The package itself never sets this alias.
Python 3.15.3 provides the Python-level buffer protocol used by the Unicode tests.
CI sets `NPY_AVAILABLE_MEM=2GiB` for NumPy’s memory guard. Four string cases
that request about 4.3 GB each require a larger test environment. The format
tests read historical NumPy object arrays from the verified archive. Object
loading requires explicit pickle permission. Only enable it for trusted data.

```sh
for group in transforms arrays numeric scalars storage strings precision sampling casting display scalarmath statistics assertions operations descriptors linalg randomstate masked iterators io threads platform regression vectors overlap ufunc umath generator multiarray
do
    uv run --no-project --isolated --python 3.15.3 --with pytest==9.2.0 --with hypothesis==6.179.0 python tools/numpy_upstream.py "$group" || exit 1
done
uv build --python 3.15.3 --wheel
uv run --no-project --isolated --python 3.15.3 --with pytest==9.2.0 --with dist/*.whl python -I tools/numpy_upstream.py commands
uv run --no-project --python 3.15.3 python -S -m unittest tests.test_reference_vectors tests.test_inventory
```

| Group | Files | Coverage |
| --- | ---: | --- |
| transforms | 19 | Polynomial families, legacy polynomials, FFT, seed sequences and array helpers |
| arrays | 18 | Indexing, padding, bit packing, scalar methods, matrix views and error handling |
| numeric | 15 | Dates, intervals, calendars, limits, binary16 conversions and rounding, scalar inheritance, Unicode, set operations, histograms and matrix interactions |
| strings | 3 | Fixed-width strings, chararray and variable-length UTF-8 storage |
| storage | 14 | DLPack, loadtxt, NPY and NPZ, memory maps, formatting, masked subclasses, casts, NaN statistics and index grids |
| scalars | 15 | NEP 50 promotions, constructors, array protocols, typing, records, masks, shared memory and einsum |
| precision | 7 | Unary half-precision loops, complex special values, indexing, identity tables, numeric types, strides and warnings |
| io | 1 | Text and record parsing, NPY and NPZ round trips, archive ownership and large arrays |
| platform | 9 | CPU detection, dispatch, reloads, build configuration and optional compiled interfaces |
| commands | 2 | Wheel console scripts, module execution and pkg-config metadata |
| multiarray | 1 | Array creation, records, copying, serialization, sorting, partitions, indexing, products and reductions |
| generator | 1 | MT19937 draws, sampling without replacement, distributions, serialization and large-sample checks |
| umath | 1 | Scalar and array arithmetic, complex branch cuts, floating-point accuracy and ufunc overrides |
| ufunc | 1 | Generalized signatures, core axes, casting, reductions, indexed updates and strided loop access |
| overlap | 1 | Exact byte overlap, shared output buffers and overlapping views in reductions and universal functions |
| regression | 2 | Scalar buffer exports, array and scalar serialization, shape and stride rules, object ownership, conversion and numerical edge cases |
| vectors | 2 | Integer, floating-point and mask lanes, conversions, strided transfers and reductions |
| threads | 1 | Concurrent array creation, record views, strided indexing, temporary arrays, reductions, random draws and formatting |
| iterators | 1 | Stride order, axis remapping, cast buffers, overlap, masked writeback, nested loops and reductions |
| masked | 1 | Masked scalars, shared data and masks, structured fields, filling, sorting, dtype changes and reductions |
| randomstate | 2 | Legacy MT19937 sampling, state interchange, choice, shuffle, broadcasting and eight million-draw distribution checks |
| sampling | 5 | Seeded distributions, output buffers, broadcast bounds, state restoration and legacy random streams |
| descriptors | 3 | Deprecation warnings, structured fields, nested shapes, dtype classes, metadata, promotion, pickling, ctypes layouts and scaled float loops |
| linalg | 2 | Solvers, matrix rank, factorizations, condition numbers, norms, batched and strided operands, and large matrix products |
| operations | 2 | Type promotion and metadata, clipping, broadcasting, masked statistics, array construction, floating point exceptions and matrix factorizations |
| assertions | 1 | Numerical comparisons, precision diagnostics, warning filters and cycle detection |
| statistics | 1 | Quantiles, weighted averages, interpolation, array editing, filter windows, vectorize and gradients |
| scalarmath | 1 | Scalar operators, comparison dispatch, overflow, signed zeros and integer and floating point division |
| display | 1 | Scalar and array formatting, thread and task isolation, and Hypothesis string strategies |
| casting | 8 | Lazy import, nested arrays, array construction, casting methods, exact-value checks, extended integers and argument conversion |

Run `python tools/numpy_upstream.py linalg` to run both linear algebra files.
CI distributes the same collection across four jobs by test class. The
`condition`, `eigen` and `solve` jobs take the most expensive classes. All
remaining classes and standalone functions run in `other`. Pytest reports
tests assigned to the other three jobs as deselected in each job.

Each test retains its assertions, tolerance, parameters and pytest marks.
The generator redirects imports and qualified package names in checks of
`__module__` and in pytest warning filters. The same namespace change
applies to imports and module lookups in embedded subprocess code. A warning's
caller filename uses the mirrored `case_` prefix when the original assertion
checks the test file's own name. Imports of `pickle` use
[pcc_numpy._pickle](../pcc_numpy/_pickle.py), which resolves NumPy globals
through the same unpickler as `load(..., allow_pickle=True)`. Serialization
uses the standard library. The command tests use the installed package's
`pcc-numpy-config`, `pcc-f2py` and `pcc_numpy` pkg-config entry point.
Embedded pickle bytes stay unchanged. Independent tests also use the standard library directly.
The runner reports skips, expected failures and unexpected passes separately.
The [independent vector checks](../tests/test_reference_vectors.py) read
20 floating-point datasets. They compare IEEE encodings against the error
budget in each row, including exceptional values. The 10 generator datasets
compare each raw word exactly. These checks run on CPython 3.15.3.
The two legacy random files also verify the release hashes of one million
samples each for eight integer distributions on CPython 3.15.3.
The official NumPy 2.4.4 reference runs separately on the same interpreter version.

The masked group includes a 10,000 by 10,000 unsigned integer mean with a
float64 input mask. Its input arrays alone need about 1 GB of memory.

The precision group tests all 65,536 binary16 encodings for each unary
loop selected by the upstream test. The CPU feature map is empty because
the implementation has no SIMD dispatch. The upstream AVX and SVML cases
retain their platform skips. The independent vector checks above run on
all platforms.

The iterators group runs the original tests for 65,537 operands and
signed-stride reductions. The io group writes and reads a ZIP64 array
of 2,147,583,648 bytes. Allow at least that much temporary disk space.
These groups, regression and ufunc default to a 2 GiB test budget when `NPY_AVAILABLE_MEM` is unset.
NumPy’s own guard skips the separate tests that request 19.3 GB to
construct over two billion references and 7 GB for a larger ZIP archive.

The project keeps one protective difference for file loading. With
`mmap_mode="w+"`, `load` raises `ValueError` before opening an existing NPY
file for writing. NumPy 2.4.4 can truncate the file and then raise `TypeError`.
Use `lib.format.open_memmap` with an explicit shape to create a mapped file.

The platform group includes six files with prerequisite checks that can skip
every case in a source checkout. `array_interface`, `mem_policy`, `cython`,
`limited_api`, `numpy_config` and `extending` need compiled dependencies,
a different build system or an installed native package. These files are
tracked separately from successful test executions. The installed command
group exercises the wheel in isolation. It does not verify a native ABI.
`_get_ndarray_c_version()` returns zero for the Python backend.

The vectors group uses two Python implementations of the NPYV interface
with 128-bit and 256-bit vectors. Each lane is computed in Python. These
targets exercise vector semantics independently of CPU dispatch. Their
results do not measure SIMD hardware performance.

Twenty-nine enabled files originally import native modules. The replacements
exercise Python arithmetic, descriptor resolution, sequence indexing, argument
conversion, object identity, iterator size checks and rational scalars. Passing these helpers does
not establish NumPy C ABI compatibility. Python's ctypes supplies pointer
and capsule interfaces to Python-owned memory. For plain object arrays the
owner keeps strong references and recognizes cleared slots. Writing arbitrary
external addresses into these slots is unsupported.
On CPython 3.12 and newer, a PEP 688 exporter pins Python-owned storage
and its PEP 3118 description, including signed strides and record fields.
Python's ctypes passes the layout to the interpreter's memoryview API.
The tests check scalar format strings, Unicode, complex values, shape,
size, strides, permissions and the bytes before and after a write.
Out-of-bounds layouts created with as_strided support metadata queries
only. Access to the underlying data is rejected.

The multiarray group splits the same file across five jobs. The sort and
partition jobs cover the parametrized ordering cases, including million-element
inputs. The counts job handles the exhaustive boolean vectors and large zero
arrays. The products job checks aligned matrix-vector products and in-place
multiplication shapes. Every remaining case runs in the other job. The entry
point tests import modules by name, so the mirror relocates package prefixes
in those strings as well as import statements.

The generator group runs four parts. The large part checks the distribution
of up to 50 million bounded integers, a very small binomial probability and a
circular distribution. The dirichlet part draws 20 million triples. The
hypergeometric part checks both sampling methods. The other part collects
all remaining tests.

CI runs the million-element float32 exponential, logarithm and sine/cosine
comparisons separately in the exp, log and sincos parts of umath. The other
part covers every remaining case, including small strided inputs.

CI splits overlap by test function. The eight parts are unary, binary,
slices, complex, reduce, reduceat, accumulate and other. Each collected
case runs in one part. Running the group without a part runs the whole file.

The ufunc group uses the same test budget for the separate 6 GiB reduction
test. The experimental strided loop capsule holds a Python callback and
its resolved numeric dtypes. As with the upstream low-level protocol, the
caller supplies valid, live data pointers. The loop uses Python arithmetic.

A zero-stride broadcast exports a read-only snapshot via Python’s buffer
protocol. Later writes to the source are visible through the array view,
but the exported snapshot cannot reflect those updates.

## Scope of the mirror

- `pending` marks the other 3 mirrored test modules. These files have not
  passed as a group. The `native_imports` column flags one of these files
  for an explicit import of `_multiarray_umath`.
  This includes function-local imports. Dynamic imports and indirect
  dependencies can impose additional requirements.
  The remaining cases cover three distinct contracts.
  - `package/case_ctypeslib.py` loads `_multiarray_umath` and
    `_multiarray_tests` as shared libraries during collection. It needs a
    callable `forward_pointer` symbol. Python code can validate `ndpointer`
    arguments, share ctypes buffers and describe unions without these libraries.
  - `package/case_public_api.py` opens the test module's file with
    `ctypes.CDLL`. It also checks imports of private modules, including the
    upstream pytest configuration, F2PY build helpers and `linalg.lapack_lite`.
    The package exposes the `pcc_numpy` Array API entry point. Public import
    names and qualified names in these tests use the package prefix.
  - One known failure in `_core/case_shape_base.py` is
    `TestConcatenate.test_operator_concat`. CPython falls back to arithmetic
    addition for these Python sequence objects. NumPy can reject sequence
    concatenation separately. The test still expects a TypeError. Its file is
    pending even though the block, stack and array concatenation cases pass.
    Run with `NPY_AVAILABLE_MEM=2GiB` to use the upstream guard for the
    separate test that builds a tuple of over two billion references.
- `fixture` covers helpers and data. The archive's non-Python fixtures are
  copied byte for byte. Binary pickle fixtures are data for the upstream
  tests and are never executed by the inventory tool.
- `excluded` covers 51 files for build tooling, package stubs, static
  type checking and vendored C API compatibility tests. Runtime typing tests
  are included in the scalars group.

[Regenerate the inventory](migration.md#reproduce-the-inventory) with
`--copy-tests` to reproduce the mirror. The generator verifies the source
archive and uses AST byte offsets to relocate Python imports. The
`case_` filename prefix keeps the mirrored files separate from the local
unittest suite. The inventory records SHA-256 digests of source and destination.
The default inventory check detects local edits to the mirrored files.

NumPy's [license](../licenses/NUMPY.txt), [masked array notice](../licenses/NUMPY-MA.txt)
and [random algorithm notices](../licenses/NUMPY-RANDOM.txt) accompany the sources.
