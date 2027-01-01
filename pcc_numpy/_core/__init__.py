"""Internal Python helpers shared by array operations."""

from . import _exceptions as _exceptions, multiarray as multiarray


def __getattr__(name):
    import sys

    np = sys.modules[__package__.rpartition(".")[0]]
    if name == "sctypes":
        return {
            "int": [np.int8, np.int16, np.int32, np.int64, np.longlong],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64, np.ulonglong],
            "float": [np.float16, np.float32, np.float64, np.longdouble],
            "complex": [np.complex64, np.complex128, np.clongdouble],
            "others": [np.void, np.str_, np.bytes_, np.bool_, np.object_],
        }
    if name in {"_multiarray_tests", "_multiarray_umath"}:
        from importlib import import_module

        return import_module("." + name, __name__)
    if name == "umath":
        from importlib import import_module

        return import_module(".umath", __name__)
    if name == "numeric":
        from importlib import import_module

        return import_module(".numeric", __name__)
    if name in (
        "numerictypes",
        "issctype",
        "maximum_sctype",
        "obj2sctype",
        "sctype2char",
        "issubclass_",
    ):
        from importlib import import_module

        types = import_module(".numerictypes", __name__)
        return types if name == "numerictypes" else getattr(types, name)
    if name in getattr(np, "__all__", ()):
        return getattr(np, name)
    raise AttributeError(name)
