"""Expose Python random callbacks to consumers of the bit-generator interface."""

import ctypes as c
import sys
from collections import namedtuple

interface = InterfaceView = namedtuple(
    "interface", "state_address state next_uint64 next_uint32 next_double bit_generator"
)
U64 = c.CFUNCTYPE(c.c_uint64, c.c_void_p)
U32 = c.CFUNCTYPE(c.c_uint32, c.c_void_p)
Double = c.CFUNCTYPE(c.c_double, c.c_void_p)


class _Functions(c.Structure):
    _fields_ = [
        ("state", c.c_void_p),
        ("next_uint64", U64),
        ("next_uint32", U32),
        ("next_double", Double),
        ("next_raw", U64),
    ]


# A consumer may retain the capsule after the generator has gone out of
# scope. Keep its callbacks alive until the capsule itself is released.
_exports = {}


@c.PYFUNCTYPE(None, c.c_void_p)
def _release(address, exports=_exports):
    exports.pop(address, None)


class Interface:
    """The generator retains the callbacks for the lifetime of its interface."""

    def __init__(self, gen):
        self.owner = c.py_object(gen)
        addr = c.addressof(self.owner)
        self.table = _Functions(
            addr,
            U64(lambda _: gen._next_uint64()),
            U32(lambda _: gen._u32()),
            Double(lambda _: gen._double()),
            U64(lambda _: gen._raw()),
        )
        ptr = c.addressof(self.table)
        self.ctypes = InterfaceView(
            addr,
            c.c_void_p(addr),
            self.table.next_uint64,
            self.table.next_uint32,
            self.table.next_double,
            c.c_void_p(ptr),
        )

    @property
    def capsule(self):
        capsule = c.PYFUNCTYPE(c.py_object, c.c_void_p, c.c_char_p, c.c_void_p)(
            ("PyCapsule_New", c.pythonapi)
        )
        value = capsule(c.addressof(self.table), b"BitGenerator", _release)
        _exports[id(value)] = self
        return value

    @property
    def cffi(self):
        if "cffi" not in sys.modules:
            raise ImportError("import cffi in the consuming application first")
        ffi = sys.modules["cffi"].FFI()
        v = self.ctypes

        def callback(t, f):
            return ffi.cast(t + "(*)(void *)", c.cast(f, c.c_void_p).value)

        return InterfaceView(
            v.state_address,
            ffi.cast("void *", v.state_address),
            callback("uint64_t", v.next_uint64),
            callback("uint32_t", v.next_uint32),
            callback("double", v.next_double),
            ffi.cast("void *", v.bit_generator.value),
        )
