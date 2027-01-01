# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from contextvars import ContextVar
import operator
import os
import sys
from . import (
    bool,
    complex64,
    complex128,
    dtype,
    float32,
    float64,
    int8,
    int16,
    int32,
    int64,
    intp,
    uint8,
    uint16,
    uint32,
    uint64,
)

_size = ContextVar("pcc_numpy_bufsize", default=8192)


def getbufsize():
    return _size.get()


def setbufsize(size):
    size = operator.index(size)
    if not 16 <= size <= 16000000 or size % 16:
        raise ValueError("buffer size must be a multiple of 16 between 16 and 16000000")
    old = _size.get()
    _size.set(size)
    return old


def get_include():
    """Return the package include directory. C API headers are pending."""
    return os.path.join(os.path.dirname(__file__), "_core", "include")


def show_config(mode="stdout"):
    import platform

    config = {
        "Compilers": {},
        "Machine Information": {"system": platform.system(), "cpu": platform.machine()},
        "Build Dependencies": {},
        "Python Information": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "SIMD Extensions": {},
    }
    if mode == "dicts":
        return config
    if mode != "stdout":
        raise ValueError("mode must be stdout or dicts")
    for key, value in config.items():
        print(key, value)


def show_runtime():
    print("pcc_numpy", sys.modules[__package__].__version__)
    print("Python", sys.version)
    print("Numerical backend: Python, CPU")


def info(object=None, maxwidth=76, output=None, toplevel="pcc_numpy"):
    import inspect
    import textwrap

    if output is None:
        output = sys.stdout
    obj = sys.modules[__package__] if object is None else object
    if isinstance(obj, str):
        obj = getattr(sys.modules[__package__], obj, None)
        if obj is None:
            print("No matching object", file=output)
            return
    name = getattr(obj, "__name__", type(obj).__name__)
    try:
        name += str(inspect.signature(obj))
    except (TypeError, ValueError):
        pass
    print(name, file=output)
    if hasattr(obj, "shape") and not isinstance(obj, type):
        print("shape", obj.shape, "dtype", obj.dtype, file=output)
    doc = inspect.getdoc(obj)
    if doc:
        print(textwrap.fill(doc, width=maxwidth), file=output)
    if isinstance(obj, type):
        methods = [
            name
            for name, method in inspect.getmembers(obj, callable)
            if not name.startswith("_")
        ]
        if methods:
            print("Methods:", file=output)
            for name in methods:
                print("  " + name, file=output)


def test(
    label="fast", verbose=1, extra_argv=None, coverage=False, durations=-1, tests=None
):
    """Run the supplied unittest names or the installed smoke tests."""
    import unittest

    names = tests or ["pcc_numpy.testing.test_runtime"]
    if isinstance(names, str):
        names = [names]
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    return unittest.TextTestRunner(verbosity=verbose).run(suite).wasSuccessful()


# numpy/_array_api_info.py
class __array_namespace_info__:
    """Get the array API inspection namespace for NumPy."""

    def capabilities(self):
        """Return a dictionary of array API library capabilities."""
        return {
            "boolean indexing": True,
            "data-dependent shapes": True,
            "max dimensions": 64,
        }

    def default_device(self):
        """The default device used for new NumPy arrays."""
        return "cpu"

    def default_dtypes(self, *, device=None):
        """The default data types used for new NumPy arrays."""
        if device not in ["cpu", None]:
            raise ValueError(
                f'Device not understood. Only "cpu" is allowed, but received: {device}'
            )
        return {
            "real floating": dtype(float64),
            "complex floating": dtype(complex128),
            "integral": dtype(intp),
            "indexing": dtype(intp),
        }

    def dtypes(self, *, device=None, kind=None):
        """The array API data types supported by NumPy."""
        if device not in ["cpu", None]:
            raise ValueError(
                f'Device not understood. Only "cpu" is allowed, but received: {device}'
            )
        if kind is None:
            return {
                "bool": dtype(bool),
                "int8": dtype(int8),
                "int16": dtype(int16),
                "int32": dtype(int32),
                "int64": dtype(int64),
                "uint8": dtype(uint8),
                "uint16": dtype(uint16),
                "uint32": dtype(uint32),
                "uint64": dtype(uint64),
                "float32": dtype(float32),
                "float64": dtype(float64),
                "complex64": dtype(complex64),
                "complex128": dtype(complex128),
            }
        if kind == "bool":
            return {"bool": bool}
        if kind == "signed integer":
            return {
                "int8": dtype(int8),
                "int16": dtype(int16),
                "int32": dtype(int32),
                "int64": dtype(int64),
            }
        if kind == "unsigned integer":
            return {
                "uint8": dtype(uint8),
                "uint16": dtype(uint16),
                "uint32": dtype(uint32),
                "uint64": dtype(uint64),
            }
        if kind == "integral":
            return {
                "int8": dtype(int8),
                "int16": dtype(int16),
                "int32": dtype(int32),
                "int64": dtype(int64),
                "uint8": dtype(uint8),
                "uint16": dtype(uint16),
                "uint32": dtype(uint32),
                "uint64": dtype(uint64),
            }
        if kind == "real floating":
            return {"float32": dtype(float32), "float64": dtype(float64)}
        if kind == "complex floating":
            return {"complex64": dtype(complex64), "complex128": dtype(complex128)}
        if kind == "numeric":
            return {
                "int8": dtype(int8),
                "int16": dtype(int16),
                "int32": dtype(int32),
                "int64": dtype(int64),
                "uint8": dtype(uint8),
                "uint16": dtype(uint16),
                "uint32": dtype(uint32),
                "uint64": dtype(uint64),
                "float32": dtype(float32),
                "float64": dtype(float64),
                "complex64": dtype(complex64),
                "complex128": dtype(complex128),
            }
        if isinstance(kind, tuple):
            res = {}
            for k in kind:
                res.update(self.dtypes(kind=k))
            return res
        raise ValueError(f"unsupported kind: {kind!r}")

    def devices(self):
        """The devices supported by NumPy."""
        return ["cpu"]
