"""Shape and stride arithmetic. Internal offsets and strides count elements."""

import sys


def check_size(shape, itemsize):
    """Validate byte counts before allocating or materializing index lists."""
    limit = sys.maxsize // max(1, itemsize)
    size = 1
    for n in shape:
        if n > sys.maxsize:
            raise ValueError("Maximum allowed dimension exceeded")
        size *= max(1, n)
        if size > limit:
            raise ValueError("array is too big for the requested shape and dtype")


def size_of(shape):
    size = 1
    for length in shape:
        size *= length
    return size


def normalize_shape(shape, size=None):
    if hasattr(shape, "__index__") and not getattr(shape, "ndim", 0):
        shape = (shape,)
    shape = tuple(
        n.__index__() if hasattr(n, "__index__") and not isinstance(n, bool) else n
        for n in shape
    )
    if len(shape) > 64:
        raise ValueError("maximum supported array dimension is 64")
    unknown = None
    count = 1
    for axis, length in enumerate(shape):
        if not isinstance(length, int) or isinstance(length, bool):
            raise TypeError("dimensions must be integers")
        if length == -1 and size is not None and unknown is None:
            unknown = axis
        elif length < 0:
            raise ValueError("invalid negative dimension")
        else:
            count *= length
    if unknown is not None:
        if count == 0 or size % count:
            raise ValueError("cannot infer the requested dimension")
        shape = shape[:unknown] + (size // count,) + shape[unknown + 1 :]
    elif size is not None and count != size:
        raise ValueError("cannot reshape an array to a different size")
    return shape


def c_strides(shape):
    strides = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * max(1, shape[axis + 1])
    return tuple(strides)


def compact_strides(shape, steps, unit=1):
    """Pack a copy while retaining the relative order of the source strides."""
    order = []
    for axis, step in enumerate(steps):
        i = len(order)
        while i and abs(step) > abs(steps[order[i - 1]]):
            i -= 1
        order.insert(i, axis)
    result = [0] * len(shape)
    for i in reversed(order):
        result[i] = unit
        unit *= max(shape[i], 1)
    return tuple(result)


def reshape_strides(shape, strides, target):
    """Group axes with the same element count. A gap inside a group needs a copy."""
    if target == shape:
        return strides
    if 0 in shape:
        return c_strides(target)
    axes = [(n, s) for n, s in zip(shape, strides, strict=True) if n != 1]
    result = [1] * len(target)
    i = j = 0
    while i < len(axes):
        first = j
        old_size = axes[i][0]
        new_size = target[j]
        while old_size != new_size:
            if new_size < old_size:
                j += 1
                new_size *= target[j]
            else:
                i += 1
                if axes[i - 1][1] != axes[i][0] * axes[i][1]:
                    return None
                old_size *= axes[i][0]
        step = axes[i][1]
        for axis in range(j, first - 1, -1):
            result[axis] = step
            step *= target[axis]
        i += 1
        j += 1
    # Any remaining dimensions have size one.
    if j:
        result[j:] = [result[j - 1]] * (len(target) - j)
    return tuple(result)


def index_layout(shape, strides, offset, key):
    """Resolve a basic index into an offset and the axes retained by the view."""
    if not isinstance(key, tuple):
        key = (key,)
    if sum(part is None for part in key) > 64:
        raise IndexError("too many dimensions in index")
    missing = len(shape)
    ellipsis = False
    for part in key:
        if (
            part is not None
            and part is not Ellipsis
            and not isinstance(part, slice)
            and not hasattr(part, "__index__")
        ):
            raise IndexError("expected an integer, slice, ellipsis or new axis")
        if part is Ellipsis:
            if ellipsis:
                raise IndexError("only one ellipsis is allowed")
            ellipsis = True
        elif part is not None:
            missing -= 1
    if missing < 0:
        raise IndexError(
            f"too many indices for array: array is {len(shape)}-dimensional, but {len(shape) - missing} were indexed"
        )
    lengths = []
    steps = []
    axis = 0
    for part in key:
        if part is None:
            lengths.append(1)
            steps.append(0)
            continue
        if part is Ellipsis:
            lengths.extend(shape[axis : axis + missing])
            steps.extend(strides[axis : axis + missing])
            axis += missing
            continue
        n, step = shape[axis], strides[axis]
        if hasattr(part, "__index__") and not isinstance(part, bool):
            part = part.__index__()
            if part < -n or part >= n:
                raise IndexError(
                    f"index {part} is out of bounds for axis {axis} with size {n}"
                )
            offset += (part % n) * step
        elif isinstance(part, slice):
            start, stop, stride = part.indices(n)
            count = len(range(start, stop, stride))
            lengths.append(count)
            steps.append(step * stride if count else step)
            if count:
                offset += start * step
        else:
            raise IndexError("expected an integer, slice, ellipsis or new axis")
        axis += 1
    lengths.extend(shape[axis:])
    steps.extend(strides[axis:])
    return tuple(lengths), tuple(steps), offset, not lengths and not ellipsis


def broadcast_shape(left, right):
    rank = max(len(left), len(right))
    left = (1,) * (rank - len(left)) + left
    right = (1,) * (rank - len(right)) + right
    shape = []
    for a, b in zip(left, right, strict=True):
        if a != b and a != 1 and b != 1:
            raise ValueError("operands could not be broadcast together")
        shape.append(b if a == 1 else a)
    return tuple(shape)


def broadcast_strides(shape, strides, target):
    """Repeat a singleton axis by reading the same location on each step."""
    if len(shape) > len(target):
        raise ValueError(
            "input operand has more dimensions than allowed by the axis remapping"
        )
    result = [0] * (len(target) - len(shape))
    for n, step in zip(shape, strides, strict=True):
        if n != 1 and n != target[len(result)]:
            raise ValueError("operands could not be broadcast together")
        result.append(0 if n == 1 else step)
    return tuple(result)


def elementwise_strides(shape, layouts):
    """Preserve the common stride order, ignoring broadcast dimensions."""
    if 0 in shape:
        return (0,) * len(shape)
    axes = []
    for axis in reversed(range(len(shape))):
        dest = len(axes)
        for i in range(len(axes) - 1, -1, -1):
            old = axes[i]
            comparable = [
                abs(s[axis]) < abs(s[old]) for s in layouts if s[axis] and s[old]
            ]
            if comparable:
                if not all(comparable):
                    break
                dest = i
        axes.insert(dest, axis)
    steps = [0] * len(shape)
    stride = 1
    for axis in axes:
        steps[axis] = stride
        stride *= shape[axis]
    return tuple(steps)


def offsets(shape, strides, offset):
    """Walk a possibly strided view in logical C order, including rank zero."""
    if 0 in shape:
        return
    if len(shape) == 1 and strides[0]:
        yield from range(offset, offset + strides[0] * shape[0], strides[0])
        return
    position = [0] * len(shape)
    while True:
        yield offset
        for axis in range(len(shape) - 1, -1, -1):
            position[axis] += 1
            offset += strides[axis]
            if position[axis] < shape[axis]:
                break
            position[axis] = 0
            offset -= shape[axis] * strides[axis]
        else:
            return
