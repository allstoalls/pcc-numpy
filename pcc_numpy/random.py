"""Pure Python generators for sampling on the CPU.

SeedSequence and PCG64 implement the algorithms in NumPy 2.4.4
random/bit_generator.pyx and random/src/pcg64. See licenses/NUMPY-RANDOM.txt.
"""

import builtins
import operator
import threading
from ._distributions import Distributions, _sample as _broadcast_draw, _scale
import os
from ._array import asarray, arange, ndarray
from ._layout import normalize_shape
from ._dtype import dtype as descriptor
from ._elementary import log, sqrt


_MASK32 = (1 << 32) - 1
_MASK64 = (1 << 64) - 1
_MASK128 = (1 << 128) - 1


def _words(values):
    if hasattr(values, "__index__") and not getattr(values, "ndim", 0):
        values = [values]
    result = []
    for value in values:
        value = operator.index(value)
        if value < 0:
            raise ValueError("expected a nonnegative integer seed")
        result.append(value & _MASK32)
        value >>= 32
        while value:
            result.append(value & _MASK32)
            value >>= 32
    return result


class SeedSequence:
    __slots__ = ("entropy", "pool", "pool_size", "spawn_key", "n_children_spawned")

    def __init__(
        self, entropy=None, *, spawn_key=(), pool_size=4, n_children_spawned=0
    ):
        if pool_size < 4:
            raise ValueError("pool must contain at least four words")
        self.pool_size = pool_size
        self.spawn_key = tuple(spawn_key)
        self.n_children_spawned = n_children_spawned
        self.entropy = (
            int.from_bytes(os.urandom(pool_size * 4), "little")
            if entropy is None
            else entropy
        )
        words = _words(self.entropy)
        words.extend([0] * (pool_size - len(words)))
        words += _words(spawn_key)
        factor = 0x43B0D7E5

        def expand(value):
            nonlocal factor
            value ^= factor
            factor = (factor * 0x931E8875) & _MASK32
            value = value * factor & _MASK32
            return value ^ (value >> 16)

        def mix(x, y):
            z = (0xCA01F9DD * x - 0x4973F715 * y) & _MASK32
            return z ^ (z >> 16)

        pool = [expand(v) for v in words[:pool_size]]
        for i in range(pool_size):
            for j in range(pool_size):
                if j != i:
                    pool[j] = mix(pool[j], expand(pool[i]))
        for v in words[pool_size:]:
            for j in range(pool_size):
                pool[j] = mix(pool[j], expand(v))
        self.pool = asarray(pool, "u4")

    @property
    def state(self):
        return dict(
            entropy=self.entropy,
            spawn_key=self.spawn_key,
            pool_size=self.pool_size,
            n_children_spawned=self.n_children_spawned,
        )

    def generate_state(self, n_words, dtype="u4"):
        dt = descriptor(dtype)
        if dt.kind != "u" or dt.itemsize not in (4, 8):
            raise ValueError("expected uint32 or uint64")
        factor = 0x8B51F9DD
        values = []
        for i in range(n_words * (dt.itemsize // 4)):
            v = self.pool.item(i % self.pool_size) ^ factor
            factor = factor * 0x58F38DED & _MASK32
            v = v * factor & _MASK32
            values.append(v ^ (v >> 16))
        if dt.itemsize == 8:
            values = [a + (b << 32) for a, b in zip(values[::2], values[1::2])]
        return asarray(values, dt)

    def spawn(self, n_children):
        start = self.n_children_spawned
        self.n_children_spawned += operator.index(n_children)
        return [
            SeedSequence(
                self.entropy, spawn_key=self.spawn_key + (i,), pool_size=self.pool_size
            )
            for i in range(start, self.n_children_spawned)
        ]


def _sample(draw, size, dtype):
    if size is None:
        return draw()
    result = ndarray(normalize_shape(size), dtype)
    for i in range(result.size):
        result._storage[i] = result.dtype.convert(draw())
    return result


class BitGenerator:
    __slots__ = ("lock", "seed_seq", "_interface", "__dict__")

    def spawn(self, n_children):
        return [type(self)(seed) for seed in self.seed_seq.spawn(n_children)]

    def _next_uint64(self):
        return self._raw()

    def _double(self):
        return (self._next_uint64() >> 11) * 2.0**-53

    @property
    def state(self):
        return {
            "bit_generator": type(self).__name__,
            "state": self._get_state(),
            "has_uint32": int(self._half is not None),
            "uinteger": self._half or 0,
        }

    @state.setter
    def state(self, value):
        if value["bit_generator"] != type(self).__name__:
            raise ValueError("wrong bit generator")
        self._set_state(value["state"])
        self._half = value["uinteger"] if value["has_uint32"] else None

    @property
    def ctypes(self):
        if not hasattr(self, "_interface"):
            from ._random_interface import Interface

            self._interface = Interface(self)
        return self._interface.ctypes

    @property
    def capsule(self):
        self.ctypes
        return self._interface.capsule

    @property
    def cffi(self):
        self.ctypes
        return self._interface.cffi

    def __init__(self, seed=None):
        if type(self) is BitGenerator:
            raise NotImplementedError("instantiate a concrete bit generator")
        self.lock = threading.Lock()
        self._half = None
        self.seed_seq = seed if isinstance(seed, SeedSequence) else SeedSequence(seed)

    def random_raw(self, size=None, output=True):
        x = _sample(self._raw, size, "u8")
        return x if output else None


class PCG64(BitGenerator):
    _multiplier = 47026247687942121848144207491837523525

    def jumped(self, jumps=1):
        jumps = operator.index(jumps)
        if jumps < 0:
            raise ValueError("negative jump count")
        result = type(self)(self.seed_seq)
        result.state = self.state
        return result.advance(210306068529402873165736369884012333109 * jumps)

    def __init__(self, seed=None):
        super().__init__(seed)
        a, b, c, d = self.seed_seq.generate_state(4, "u8").tolist()
        self._inc = (((c << 64) | d) * 2 + 1) & _MASK128
        self._state = ((a << 64) + b + self._inc) & _MASK128
        self._half = None
        PCG64._raw(self)

    @property
    def state(self):
        return {
            "bit_generator": type(self).__name__,
            "state": {"state": self._state, "inc": self._inc},
            "has_uint32": int(self._half is not None),
            "uinteger": self._half or 0,
        }

    @state.setter
    def state(self, data):
        if data["bit_generator"] != type(self).__name__:
            raise ValueError("expected PCG64 state")
        self._state = data["state"]["state"]
        self._inc = data["state"]["inc"]
        self._half = data["uinteger"] if data["has_uint32"] else None

    def _raw(self):
        self._state = (self._state * self._multiplier + self._inc) & _MASK128
        x = (self._state >> 64) ^ (self._state & _MASK64)
        r = self._state >> 122
        return ((x >> r) | (x << (64 - r))) & _MASK64

    def _u32(self):
        if self._half is not None:
            value = self._half
            self._half = None
            return value
        x = self._raw()
        self._half = x >> 32
        return x & _MASK32

    def advance(self, delta):
        n = operator.index(delta) & _MASK128
        a, c = self._multiplier, self._inc
        while n:
            if n & 1:
                self._state = (a * self._state + c) & _MASK128
            c = (a + 1) * c & _MASK128
            a = a * a & _MASK128
            n >>= 1
        self._half = None
        return self


class Generator(Distributions):
    __slots__ = ("bit_generator",)

    def __init__(self, bit_generator):
        self.bit_generator = bit_generator

    def _unit(self):
        return self.bit_generator._double()

    def random(self, size=None, dtype=float, out=None):
        dt = descriptor(dtype)
        if dt.char not in ("d", "f"):
            raise TypeError("expected float32 or float64")
        if out is not None:
            if dt != out.dtype:
                raise TypeError("out dtype mismatch")
            if size is None:
                size = out.shape
        draw = (
            self._unit
            if dt.char == "d"
            else lambda: (self.bit_generator._u32() >> 8) * 2.0**-24
        )
        result = _sample(draw, size, dt)
        if out is not None:
            out[...] = result
            return out
        return result

    def integers(self, low, high=None, size=None, dtype=int, endpoint=False):
        if high is None:
            low, high = 0, low
        low = operator.index(low)
        length = operator.index(high) - low + int(endpoint)
        if length <= 0:
            raise ValueError("low must be less than high")
        dt = descriptor(dtype)
        if dt.kind not in "iub":
            raise TypeError("expected integer dtype")
        dt.convert(low)
        dt.convert(low + length - 1)
        bits = 32 if length <= 1 << 32 else 64
        raw = self.bit_generator._u32 if bits == 32 else self.bit_generator._next_uint64
        threshold = (1 << bits) % length

        def draw():
            if length == 1:
                return low
            while True:
                x = raw() * length
                if x & ((1 << bits) - 1) >= threshold:
                    return low + (x >> bits)

        return _sample(draw, size, dt) if size is not None else dt.scalar(draw())

    def uniform(self, low=0.0, high=1.0, size=None):
        if high < low:
            raise ValueError("negative range")
        return _sample(lambda: low + (high - low) * self._unit(), size, float)

    def _ziggurat(self, normal, single=False):
        from ._sampling import draw

        return draw(self.bit_generator, normal, single)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return _broadcast_draw(
            lambda mu, s: mu + _scale(s) * self._ziggurat(True), size, float, loc, scale
        )

    def standard_normal(self, size=None, dtype=float, out=None):
        dt = descriptor(dtype)
        if dt.char not in "df":
            raise TypeError("expected float32 or float64")
        if out is not None:
            if out.dtype != dt:
                raise TypeError("mismatched output dtype")
            if size is None:
                size = out.shape
        result = _sample(lambda: self._ziggurat(True, dt.char == "f"), size, dt)
        if out is None:
            return result
        out[...] = result
        return out

    def exponential(self, scale=1.0, size=None):
        return _broadcast_draw(
            lambda s: _scale(s) * self._ziggurat(False), size, float, scale
        )

    def shuffle(self, x, axis=0):
        from ._manipulation import moveaxis

        if isinstance(x, ndarray):
            x = moveaxis(x, axis, 0)
        vector = isinstance(x, ndarray) and x.ndim == 1 and type(x) is ndarray
        fixed_strings = (
            vector and x.dtype.kind in "SU" and not isinstance(x._storage.raw, list)
        )
        if vector:
            storage = x._storage
            if storage.readonly:
                raise ValueError("array is read-only")
            start, step = x._offset, x._strides[0]
            if fixed_strings:
                start = storage.offset + start * storage.pitch
                step *= storage.pitch
                raw_strings, width = storage.raw, x.itemsize
        # NumPy draws a bounded integer by masking and rejecting high words.
        # Scalar swaps can work directly on the logical storage positions.
        raw = self.bit_generator._u32
        for i in range(len(x) - 1, 0, -1):
            mask = (1 << i.bit_length()) - 1
            while True:
                j = (raw() if i <= _MASK32 else (raw() << 32) | raw()) & mask
                if j <= i:
                    break
            if vector:
                a, b = start + i * step, start + j * step
                if fixed_strings:
                    first = builtins.bytes(raw_strings[a : a + width])
                    raw_strings[a : a + width] = raw_strings[b : b + width]
                    raw_strings[b : b + width] = first
                else:
                    storage[a], storage[b] = storage[b], storage[a]
            elif isinstance(x, ndarray):
                x[[i, j]] = x[[j, i]]
            else:
                x[i], x[j] = x[j], x[i]

    def permutation(self, x, axis=0):
        a = arange(x) if isinstance(x, int) else asarray(x).copy()
        self.shuffle(a, axis)
        return a

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        from ._selection import take

        a = arange(a) if isinstance(a, int) else asarray(a)
        n = a.shape[axis]
        pool = list(range(n))
        weights = None if p is None else asarray(p, float).tolist()
        if weights is not None and (
            len(weights) != n or min(weights) < 0 or abs(sum(weights) - 1) > 1e-8
        ):
            raise ValueError("invalid probability vector")

        def draw():
            if not pool:
                raise ValueError("sample exceeds population")
            if weights is None:
                i = int(self.integers(len(pool)))
            else:
                r = self._unit() * sum(weights)
                for i, w in enumerate(weights):
                    r -= w
                    if r < 0:
                        break
            if replace:
                return pool[i]
            if weights is not None:
                weights.pop(i)
            return pool.pop(i)

        return take(a, _sample(draw, size, int), axis)

    def spawn(self, n_children):
        return [Generator(bitgen) for bitgen in self.bit_generator.spawn(n_children)]


def default_rng(seed=None):
    if isinstance(seed, Generator):
        return seed
    return Generator(seed if isinstance(seed, BitGenerator) else PCG64(seed))


class RandomState(Generator):
    """Legacy MT19937 stream for single words or sequences of 32-bit words."""

    def __init__(self, seed=None):
        self.seed(seed)

    def seed(self, seed=None):
        words = None
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")
        elif isinstance(seed, (tuple, list, ndarray)) and getattr(seed, "ndim", 1):
            arr = asarray(seed)
            if arr.ndim != 1 or not arr.size:
                raise ValueError("seed must be a nonempty vector")
            if arr.dtype.kind not in "iub":
                raise TypeError("seed must contain integers")
            words = arr.tolist()
            if any(not 0 <= x <= _MASK32 for x in words):
                raise ValueError("seed words must fit in uint32")
            seed = 19650218
        else:
            seed = operator.index(seed)
        if not 0 <= seed <= _MASK32:
            raise ValueError("seed must be a 32-bit unsigned integer")
        self._gauss = None
        self._mt = [seed]
        for i in range(1, 624):
            last = self._mt[-1]
            self._mt.append((1812433253 * (last ^ (last >> 30)) + i) & _MASK32)
        if words is not None:
            # MT19937 init_by_array, with modulo 2**32 updates in each pass.
            i = 1
            for factor, count in ((1664525, max(len(words), 624)), (1566083941, 623)):
                for k in range(count):
                    prev = self._mt[i - 1]
                    j = k % len(words)
                    delta = words[j] + j if factor == 1664525 else -i
                    self._mt[i] = (
                        (self._mt[i] ^ ((prev ^ (prev >> 30)) * factor)) + delta
                    ) & _MASK32
                    i += 1
                    if i == 624:
                        self._mt[0] = self._mt[-1]
                        i = 1
            self._mt[0] = 1 << 31
        self._pos = 624
        self.bit_generator = self

    def _u32(self):
        if self._pos == 624:
            for i in range(624):
                x = (self._mt[i] & 0x80000000) | (self._mt[(i + 1) % 624] & 0x7FFFFFFF)
                self._mt[i] = (
                    self._mt[(i + 397) % 624] ^ (x >> 1) ^ (0x9908B0DF if x & 1 else 0)
                )
            self._pos = 0
        v = self._mt[self._pos]
        self._pos += 1
        v ^= v >> 11
        v ^= (v << 7) & 0x9D2C5680
        v ^= (v << 15) & 0xEFC60000
        return v ^ (v >> 18)

    def _raw(self):
        return (self._u32() << 32) | self._u32()

    def _unit(self):
        return ((self._u32() >> 5) * (1 << 26) + (self._u32() >> 6)) * 2.0**-53

    def rand(self, *shape):
        return self.random(shape or None)

    def randn(self, *shape):
        return self.normal(size=shape or None)

    def randint(self, low, high=None, size=None, dtype=int):
        if high is None:
            low, high = 0, low
        low, high = operator.index(low), operator.index(high)
        dt = descriptor(dtype)
        if dt.kind not in "iub":
            raise TypeError("expected integer dtype")
        if high <= low:
            raise ValueError("low must be less than high")
        dt.convert(low)
        dt.convert(high - 1)
        bound = high - low - 1
        mask = (1 << bound.bit_length()) - 1

        def draw():
            if not bound:
                return low
            while True:
                value = (self._raw() if bound > _MASK32 else self._u32()) & mask
                if value <= bound:
                    return low + value

        return _sample(draw, size, dt) if size is not None else dt.scalar(draw())

    random_sample = Generator.random
    _next_uint64 = _raw

    def get_state(self, legacy=True):
        key = asarray(self._mt, "u4")
        if legacy:
            return (
                "MT19937",
                key,
                self._pos,
                int(self._gauss is not None),
                self._gauss or 0.0,
            )
        return dict(
            bit_generator="MT19937",
            state=dict(key=key, pos=self._pos),
            has_gauss=int(self._gauss is not None),
            gauss=self._gauss or 0.0,
        )

    def set_state(self, state):
        if isinstance(state, dict):
            state = (
                state["bit_generator"],
                state["state"]["key"],
                state["state"]["pos"],
                state.get("has_gauss", 0),
                state.get("gauss", 0.0),
            )
        if state[0] != "MT19937" or len(state[1]) != 624 or not 0 <= state[2] <= 624:
            raise ValueError("invalid MT19937 state")
        self._mt = asarray(state[1], "u4").tolist()
        self._pos = operator.index(state[2])
        self._gauss = state[4] if len(state) > 3 and state[3] else None

    def random_integers(self, low, high=None, size=None):
        if high is None:
            low, high = 1, low
        return self.integers(low, high, size, endpoint=True)

    def tomaxint(self, size=None):
        return self.integers(0, 1 << 63, size)

    def _ziggurat(self, normal, single=False):
        return self.normal() if normal else -log(1 - self._unit())

    def normal(self, loc=0.0, scale=1.0, size=None):
        if scale < 0:
            raise ValueError("negative scale")

        def draw():
            if self._gauss is not None:
                z = self._gauss
                self._gauss = None
            else:
                while True:
                    x, y = 2 * self._unit() - 1, 2 * self._unit() - 1
                    r = x * x + y * y
                    if 0 < r < 1:
                        break
                factor = sqrt(-2 * log(r) / r)
                self._gauss = x * factor
                z = y * factor
            return loc + scale * z

        return _sample(draw, size, float)


_legacy = RandomState()
seed = _legacy.seed
rand = _legacy.rand
randn = _legacy.randn
randint = _legacy.randint
random = random_sample = sample = ranf = _legacy.random
choice = _legacy.choice
normal = _legacy.normal
standard_normal = _legacy.standard_normal
uniform = _legacy.uniform
shuffle = _legacy.shuffle
permutation = _legacy.permutation
exponential = _legacy.exponential


# Algorithms from NumPy 2.4.4 random/src. See licenses/NUMPY-RANDOM.txt.
class PCG64DXSM(PCG64):
    def __init__(self, seed=None):
        super().__init__(seed)
        self._multiplier = 0xDA942042E4DD58B5

    def _raw(self):
        hi, lo = self._state >> 64, self._state & _MASK64
        self._state = (self._state * self._multiplier + self._inc) & _MASK128
        hi = ((hi ^ (hi >> 32)) * self._multiplier) & _MASK64
        return ((hi ^ (hi >> 48)) * (lo | 1)) & _MASK64


class MT19937(BitGenerator):
    def jumped(self, jumps=1):
        jumps = operator.index(jumps)
        if jumps < 0:
            raise ValueError("negative jump count")
        result = type(self)(self.seed_seq)
        result.state = self.state
        from ._mt_jump import jump

        for _ in range(jumps):
            result._mt, result._pos = jump(result._mt, result._pos)
        return result

    def __init__(self, seed=None):
        super().__init__(seed)
        self._mt = self.seed_seq.generate_state(624).tolist()
        self._mt[0] = 1 << 31
        self._pos = 623

    _u32 = RandomState._u32
    _raw = _u32
    _next_uint64 = RandomState._raw
    _double = RandomState._unit

    @property
    def state(self):
        return dict(
            bit_generator="MT19937",
            state=dict(key=asarray(self._mt, "u4"), pos=self._pos),
        )

    @state.setter
    def state(self, value):
        RandomState.set_state(self, value)


class SFC64(BitGenerator):
    _u32 = PCG64._u32

    def __init__(self, seed=None):
        super().__init__(seed)
        self._s = self.seed_seq.generate_state(3, "u8").tolist() + [1]
        for _ in range(12):
            self._raw()

    def _raw(self):
        a, b, c, count = self._s
        value = (a + b + count) & _MASK64
        self._s = [
            b ^ (b >> 11),
            9 * c & _MASK64,
            (((c << 24) | (c >> 40)) + value) & _MASK64,
            (count + 1) & _MASK64,
        ]
        return value

    def _get_state(self):
        return {"state": asarray(self._s, "u8")}

    def _set_state(self, data):
        self._s = asarray(data["state"], "u8").tolist()


def _limbs(x, n):
    if not isinstance(x, int):
        values = asarray(x, "u8").tolist()
        if len(values) != n:
            raise ValueError("invalid word count")
        return values
    if not 0 <= x < 1 << (64 * n):
        raise ValueError("counter or key out of range")
    return [(x >> (64 * i)) & _MASK64 for i in range(n)]


class Philox(BitGenerator):
    _u32 = PCG64._u32

    def jumped(self, jumps=1):
        jumps = operator.index(jumps)
        if jumps < 0:
            raise ValueError("negative jump count")
        result = type(self)(self.seed_seq)
        result.state = self.state
        return result.advance((1 << 128) * jumps)

    def __init__(self, seed=None, counter=None, key=None):
        if seed is not None and key is not None:
            raise ValueError("seed and key are mutually exclusive")
        super().__init__(seed)
        self._key = (
            _limbs(key, 2)
            if key is not None
            else self.seed_seq.generate_state(2, "u8").tolist()
        )
        self._counter = _limbs(counter if counter is not None else 0, 4)
        self._buffer = [0] * 4
        self._pos = 4

    def advance(self, delta):
        n = sum(x << (64 * i) for i, x in enumerate(self._counter))
        self._counter = _limbs((n + operator.index(delta)) % (1 << 256), 4)
        self._pos = 4
        self._half = None
        return self

    def _raw(self):
        if self._pos == 4:
            self.advance(1)
            a, b, c, d = self._counter
            x, y = self._key
            for _ in range(10):
                hi1, lo1 = divmod(a * 0xD2E7470EE14C6C93, 1 << 64)
                hi2, lo2 = divmod(c * 0xCA5A826395121157, 1 << 64)
                a, b, c, d = hi2 ^ b ^ x, lo2, hi1 ^ d ^ y, lo1
                x = (x + 0x9E3779B97F4A7C15) & _MASK64
                y = (y + 0xBB67AE8584CAA73B) & _MASK64
            self._buffer = [a, b, c, d]
            self._pos = 0
        self._pos += 1
        return self._buffer[self._pos - 1]

    def _get_state(self):
        return dict(counter=asarray(self._counter, "u8"), key=asarray(self._key, "u8"))

    def _set_state(self, value):
        self._counter = _limbs(value["counter"], 4)
        self._key = _limbs(value["key"], 2)

    @property
    def state(self):
        return dict(
            super().state, buffer=asarray(self._buffer, "u8"), buffer_pos=self._pos
        )

    @state.setter
    def state(self, value):
        BitGenerator.state.fset(self, value)
        self._buffer = asarray(value["buffer"], "u8").tolist()
        self._pos = value["buffer_pos"]


__all__ = [
    "BitGenerator",
    "Generator",
    "MT19937",
    "PCG64",
    "PCG64DXSM",
    "Philox",
    "RandomState",
    "SFC64",
    "SeedSequence",
    "beta",
    "binomial",
    "bytes",
    "chisquare",
    "choice",
    "default_rng",
    "dirichlet",
    "exponential",
    "f",
    "gamma",
    "geometric",
    "get_state",
    "gumbel",
    "hypergeometric",
    "laplace",
    "logistic",
    "lognormal",
    "logseries",
    "multinomial",
    "multivariate_normal",
    "negative_binomial",
    "noncentral_chisquare",
    "noncentral_f",
    "normal",
    "pareto",
    "permutation",
    "poisson",
    "power",
    "rand",
    "randint",
    "randn",
    "random",
    "random_integers",
    "random_sample",
    "ranf",
    "rayleigh",
    "sample",
    "seed",
    "set_state",
    "shuffle",
    "standard_cauchy",
    "standard_exponential",
    "standard_gamma",
    "standard_normal",
    "standard_t",
    "triangular",
    "uniform",
    "vonmises",
    "wald",
    "weibull",
    "zipf",
]
beta = _legacy.beta
binomial = _legacy.binomial
bytes = _legacy.bytes
chisquare = _legacy.chisquare
dirichlet = _legacy.dirichlet
f = _legacy.f
gamma = _legacy.gamma
geometric = _legacy.geometric
get_state = _legacy.get_state
gumbel = _legacy.gumbel
hypergeometric = _legacy.hypergeometric
laplace = _legacy.laplace
logistic = _legacy.logistic
lognormal = _legacy.lognormal
logseries = _legacy.logseries
multinomial = _legacy.multinomial
multivariate_normal = _legacy.multivariate_normal
negative_binomial = _legacy.negative_binomial
noncentral_chisquare = _legacy.noncentral_chisquare
noncentral_f = _legacy.noncentral_f
pareto = _legacy.pareto
poisson = _legacy.poisson
power = _legacy.power
random_integers = _legacy.random_integers
rayleigh = _legacy.rayleigh
set_state = _legacy.set_state
standard_cauchy = _legacy.standard_cauchy
standard_exponential = _legacy.standard_exponential
standard_gamma = _legacy.standard_gamma
standard_t = _legacy.standard_t
triangular = _legacy.triangular
vonmises = _legacy.vonmises
wald = _legacy.wald
weibull = _legacy.weibull
zipf = _legacy.zipf
