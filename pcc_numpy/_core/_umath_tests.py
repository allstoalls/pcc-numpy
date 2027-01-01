"""Python dispatch and generalized-ufunc test helpers."""


def test_dispatch():
    from ._multiarray_umath import __cpu_dispatch__, __cpu_features__

    active = [name for name in reversed(__cpu_dispatch__) if __cpu_features__[name]]
    names = ["func_" + name for name in active] + ["func"]
    suffix = "_" + active[0] if active else ""
    return {
        "func": names[0],
        "var": "var" + suffix,
        "all": names,
        "func_xb": names[0] if active else "nobase",
        "var_xb": "var" + suffix if active else "nobase",
    }
