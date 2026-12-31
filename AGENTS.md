# pcc-numpy

Keep the implementation in Python, including storage, arithmetic and inner
loops. Use Python built-ins and compile the same source with PCC. Keep NumPy,
BLAS and other numerical libraries out of the runtime import and call paths.

You can adapt upstream NumPy Python code. Record the version and source file,
keep attribution and the applicable license in source and distributions, and
implement the underlying operations in Python. Keep the upstream tree intact.
Record each transfer in `tools/numpy_inventory.py` and regenerate the
[inventory](docs/migration.md#reproduce-the-inventory) when its inputs change.

Use `pcc_numpy` as the import name so tests can load the real `numpy` alongside
it. Add a small independent regression and compare observable behavior with
the reference. See the README for the commands. Report CPython, native PCC,
C API compatibility and performance results separately.
