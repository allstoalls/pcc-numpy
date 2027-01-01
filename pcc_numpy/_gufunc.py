"""Generalized ufunc core dimensions, axis placement and shape validation."""

import operator
import re

from ._axes import normalize_axis_tuple
from .exceptions import AxisError


def parse_signature(nin, nout, signature):
    """Number core dimensions in order of first use, including fixed sizes."""
    slots, flags, sizes, counts, indices = {}, [], [], [], []
    inputs, arrow, outputs = signature.partition("->")
    if not arrow:
        raise ValueError("missing arrow in gufunc signature")
    for text, count in ((inputs, nin), (outputs, nout)):
        rest = text.strip()
        for i in range(count):
            if i:
                if not rest.startswith(","):
                    raise ValueError("expected comma between arguments")
                rest = rest[1:].lstrip()
            arg = re.match(r"\(([^()]*)\)", rest)
            if arg is None:
                raise ValueError("expected a parenthesized list of core dimensions")
            rest = rest[arg.end() :].lstrip()
            names = arg[1].split(",") if arg[1].strip() else []
            counts.append(len(names))
            for name in names:
                match = re.fullmatch(
                    r"([a-zA-Z_]\w*|[0-9]+)(\??)", name.strip(), re.ASCII
                )
                if match is None:
                    raise ValueError(f"invalid dimension name {name!r}")
                name, optional = match.groups()
                fixed = name.isdecimal()
                if fixed:
                    name = int(name)
                    if not name:
                        raise ValueError("fixed dimensions must be positive")
                flag = (0 if fixed else 2) | (4 if optional else 0)
                if name not in slots:
                    slots[name] = len(slots)
                    flags.append(flag)
                    sizes.append(name if fixed else -1)
                idx = slots[name]
                if flags[idx] != flag:
                    raise ValueError("inconsistent use of optional dimension")
                indices.append(idx)
        if rest:
            raise ValueError("unexpected text at end of signature")
    return bool(indices), tuple(counts), tuple(indices), tuple(flags), tuple(sizes)


def _axes(spec, rank, width):
    if not isinstance(spec, tuple):
        spec = (operator.index(spec),)
    if len(spec) != width:
        raise AxisError(f"expected {width} core axes, got {len(spec)}")
    return normalize_axis_tuple(spec, rank)


def prepare(arrays, widths, nout, *, axis=None, axes=None, keepdims=False):
    """Move input core axes to the end. Return a function restoring the output."""
    from . import moveaxis, asarray

    if keepdims and (nout or len(set(widths)) != 1):
        raise TypeError("keepdims requires matching inputs and scalar output")
    if axis is not None:
        if axes is not None or any(n != 1 for n in widths) or nout:
            raise TypeError("axis requires one shared core dimension")
        axis = operator.index(axis)
        axes = [axis] * len(arrays)
        if keepdims:
            axes.append(axis)
    if axes is not None:
        if not isinstance(axes, list):
            raise TypeError("axes should be a list")
        if len(axes) != len(arrays) + 1 and (len(axes) != len(arrays) or nout):
            raise ValueError("incorrect number of axes")
    operands = []
    for i, (a, width) in enumerate(zip(arrays, widths, strict=True)):
        if a.ndim < width:
            raise ValueError(f"input operand {i} does not have enough dimensions")
        if axes is not None:
            selected = _axes(axes[i], a.ndim, width)
            a = moveaxis(a, selected, tuple(range(-width, 0)))
        operands.append(a)

    def restore(result):
        width = nout
        if keepdims:
            width = widths[0]
            result = asarray(result)
            result = result.reshape(result.shape + (1,) * width)
        if axes is not None and len(axes) > len(arrays):
            dest = _axes(axes[-1], result.ndim, width)
            if width:
                result = moveaxis(result, tuple(range(-width, 0)), dest)
        return result

    return tuple(operands), restore
