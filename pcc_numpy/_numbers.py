# Adapted from NumPy 2.4.4. See licenses/NUMPY.txt.
# Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import builtins
import operator


# numpy/_core/numeric.py
def binary_repr(num, width=None):
    """Return the binary representation of the input number as a string."""

    def err_if_insufficient(width, binwidth):
        if width is not None and width < binwidth:
            raise ValueError(f"Insufficient bit {width=} provided for {binwidth=}")

    # Ensure that num is a Python integer to avoid overflow or unwanted
    # casts to floating point.
    num = operator.index(num)

    if num == 0:
        return "0" * (width or 1)

    elif num > 0:
        binary = f"{num:b}"
        binwidth = len(binary)
        outwidth = binwidth if width is None else builtins.max(binwidth, width)
        err_if_insufficient(width, binwidth)
        return binary.zfill(outwidth)

    elif width is None:
        return f"-{-num:b}"

    else:
        poswidth = len(f"{-num:b}")

        # See gh-8679: remove extra digit
        # for numbers at boundaries.
        if 2 ** (poswidth - 1) == -num:
            poswidth -= 1

        twocomp = 2 ** (poswidth + 1) + num
        binary = f"{twocomp:b}"
        binwidth = len(binary)

        outwidth = builtins.max(binwidth, width)
        err_if_insufficient(width, binwidth)
        return "1" * (outwidth - binwidth) + binary


def base_repr(number, base=2, padding=0):
    """Return a string representation of a number in the given base system."""
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if base > len(digits):
        raise ValueError("Bases greater than 36 not handled in base_repr.")
    elif base < 2:
        raise ValueError("Bases less than 2 not handled in base_repr.")

    num = abs(int(number))
    res = []
    while num:
        res.append(digits[num % base])
        num //= base
    if padding:
        res.append("0" * padding)
    if number < 0:
        res.append("-")
    return "".join(reversed(res or "0"))


# numpy/lib/_function_base_impl.py
def iterable(y):
    """Check whether or not an object can be iterated over."""
    try:
        iter(y)
    except TypeError:
        return False
    return True
