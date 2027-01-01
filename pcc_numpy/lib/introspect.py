"""Report the Python implementations selected for ufunc loops."""


def opt_func_info(*, func_name="", signature=""):
    import re, sys

    np = sys.modules[__package__.rpartition(".")[0]]
    result = {}
    for name in np.__all__:
        if re.search(func_name, name):
            op = getattr(np, name)
            if isinstance(op, np.ufunc):
                matches = {
                    s: {"current": "Python", "available": "Python"}
                    for s in op.types
                    if re.search(signature, s)
                }
                if matches:
                    result[name] = matches
    return result


__all__ = ["opt_func_info"]
