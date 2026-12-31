"""Native-endian storage types and conversion rules."""


class dtype:
    """A descriptor for the element layout of an array."""

    __slots__ = ("_name",)
    itemsize = 8

    def __init__(self, spec):
        if isinstance(spec, dtype):
            self._name = spec.name
        elif spec is int or spec == "int64":
            self._name = "int64"
        elif spec is float or spec == "float64":
            self._name = "float64"
        else:
            raise TypeError("expected int64 or float64")

    @property
    def name(self):
        return self._name

    def __repr__(self):
        return f"dtype('{self._name}')"

    def __str__(self):
        return self._name

    def __eq__(self, other):
        if isinstance(other, dtype):
            return self._name == other.name
        if isinstance(other, str):
            return self._name == other
        return NotImplemented

    def __hash__(self):
        return hash(self._name)

    def allocate(self, size):
        code = "q" if self._name == "int64" else "d"
        return memoryview(bytearray(size * self.itemsize)).cast(code)

    def convert(self, value):
        if type(value) not in (int, float):
            raise TypeError("expected an integer or a float")
        if self._name == "float64":
            return float(value)
        value = int(value)
        if not -(1 << 63) <= value < (1 << 63):
            raise OverflowError("integer is outside the int64 range")
        return value


int64 = dtype("int64")
float64 = dtype("float64")


def promote(left, right):
    if left == float64 or right == float64:
        return float64
    return int64


def wrap_int64(value):
    """Arithmetic wraps, while out-of-range Python input raises on conversion."""
    return (value + (1 << 63)) % (1 << 64) - (1 << 63)
