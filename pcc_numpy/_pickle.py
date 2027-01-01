"""Read trusted NumPy pickles without requiring NumPy at import time.

Only the module lookup for NumPy globals is special. The byte stream, dump
implementation, and lookup of all other classes use the standard library.
Like pickle, this API can execute code and must never read untrusted input.
"""

from io import BytesIO
import pickle as _stdlib

from ._io import _load_pickle


def __getattr__(name):
    return getattr(_stdlib, name)


def load(file, /, **kwargs):
    return _load_pickle(file, **kwargs)


def loads(data, /, **kwargs):
    return load(BytesIO(data), **kwargs)
