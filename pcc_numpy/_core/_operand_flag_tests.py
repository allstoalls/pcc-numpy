"""In-place iteration that allows a broadcast reduction operand."""

from .. import nditer


def inplace_add(a, b):
    with nditer(
        [a, b],
        flags=["reduce_ok", "zerosize_ok"],
        op_flags=[["readwrite"], ["readonly"]],
    ) as it:
        for x, y in it:
            x[...] += y
