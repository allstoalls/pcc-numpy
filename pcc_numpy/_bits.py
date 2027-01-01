"""Pack and unpack boolean masks along a selected axis."""

import operator

from ._array import asarray, ndarray
from ._axes import normalize_axis_index
from ._sorting import _rows


def _bits(a, axis, bitorder, count, pack):
    a = asarray(a)
    if not isinstance(bitorder, str):
        raise TypeError("bitorder must be a string")
    if bitorder not in ("big", "little"):
        raise ValueError("bitorder must be 'big' or 'little'")
    if axis is None or not a.ndim:
        a = a.ravel()
        if axis is None:
            axis = 0
    axis = normalize_axis_index(axis, a.ndim)
    n = a.shape[axis]
    if pack:
        if a.dtype.kind not in "biu":
            raise TypeError("packbits requires integer or boolean values")
        length = (n + 7) // 8
    else:
        if a.dtype.char != "B":
            raise TypeError("unpackbits requires uint8 values")
        length = n * 8 if count is None else operator.index(count)
        if length < 0:
            length += n * 8
            if length < 0:
                raise ValueError("cannot trim more bits than the array contains")
    result = ndarray(a.shape[:axis] + (length,) + a.shape[axis + 1 :], "u1")
    if (
        pack
        and a.dtype.kind == "b"
        and a.flags.c_contiguous
        and axis == a.ndim - 1
        and n
        and a._storage.pitch == 1
    ):
        # Fold eight adjacent bool bytes into the high byte of their product.
        source = a._storage.raw
        start = a._storage.offset + a._offset
        factor = 0x8040201008040201 if bitorder == "big" else 0x0102040810204080
        for j in range(a.size // n):
            row = start + j * n
            for k in range(length):
                pos = row + 8 * k
                word = int.from_bytes(source[pos : min(row + n, pos + 8)], "little")
                # Views of byte arrays may contain true values other than 1.
                word |= word >> 4
                word |= word >> 2
                word |= word >> 1
                result._storage.raw[j * length + k] = (
                    (word & 0x0101010101010101) * factor >> 56
                ) & 255
        return result
    for src, dest in zip(_rows(a, axis), _rows(result, axis), strict=True):
        for i in range(n if pack else min(length, 8 * n)):
            byte, bit = divmod(i, 8)
            shift = bit if bitorder == "little" else 7 - bit
            if pack:
                if a._storage[src[i]]:
                    result._storage[dest[byte]] |= 1 << shift
            else:
                result._storage[dest[i]] = (a._storage[src[byte]] >> shift) & 1
    return result


def packbits(a, /, axis=None, bitorder="big"):
    return _bits(a, axis, bitorder, None, True)


def unpackbits(a, /, axis=None, count=None, bitorder="big"):
    return _bits(a, axis, bitorder, count, False)
