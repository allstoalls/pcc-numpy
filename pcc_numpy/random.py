"""Pure Python generators for sampling on the CPU.

SeedSequence and PCG64 implement the algorithms in NumPy 2.4.4
random/bit_generator.pyx and random/src/pcg64. See licenses/NUMPY-RANDOM.txt.
"""

import operator
import os
from ._array import asarray, arange, ndarray
from ._layout import normalize_shape
from ._dtype import dtype as descriptor
from ._elementary import log, sincos, sqrt, pi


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
        result._data[i] = result.dtype.convert(draw())
    return result


class BitGenerator:
    def __init__(self, seed=None):
        if type(self) is BitGenerator:
            raise NotImplementedError("instantiate a concrete bit generator")
        self.seed_seq = seed if isinstance(seed, SeedSequence) else SeedSequence(seed)

    def random_raw(self, size=None, output=True):
        x = _sample(self._raw, size, "u8")
        return x if output else None


class PCG64(BitGenerator):
    _multiplier = 47026247687942121848144207491837523525

    def __init__(self, seed=None):
        super().__init__(seed)
        a, b, c, d = self.seed_seq.generate_state(4, "u8").tolist()
        self._inc = (((c << 64) | d) * 2 + 1) & _MASK128
        self._state = ((a << 64) + b + self._inc) & _MASK128
        self._half = None
        self._raw()

    @property
    def state(self):
        return {
            "bit_generator": "PCG64",
            "state": {"state": self._state, "inc": self._inc},
            "has_uint32": int(self._half is not None),
            "uinteger": self._half or 0,
        }

    @state.setter
    def state(self, data):
        if data["bit_generator"] != "PCG64":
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


class Generator:
    def __init__(self, bit_generator):
        self.bit_generator = bit_generator

    def _unit(self):
        return (self.bit_generator._raw() >> 11) * 2.0**-53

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
        raw = self.bit_generator._u32 if bits == 32 else self.bit_generator._raw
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

    def normal(self, loc=0.0, scale=1.0, size=None):
        if scale < 0:
            raise ValueError("negative scale")

        def draw():
            radius = sqrt(-2 * log(1 - self._unit()))
            return loc + scale * radius * sincos(2 * pi * self._unit())[1]

        return _sample(draw, size, float)

    def standard_normal(self, size=None, dtype=float, out=None):
        values = self.normal(
            size=out.shape if out is not None and size is None else size
        )
        if out is not None:
            out[...] = values
            return out
        if size is None:
            return values
        return values.astype(dtype, copy=False)

    def exponential(self, scale=1.0, size=None):
        if scale < 0:
            raise ValueError("negative scale")
        return _sample(lambda: -scale * log(1 - self._unit()), size, float)

    def shuffle(self, x, axis=0):
        from ._manipulation import moveaxis

        if isinstance(x, ndarray):
            x = moveaxis(x, axis, 0)
        for i in range(len(x) - 1, 0, -1):
            j = int(self.integers(i + 1))
            if isinstance(x, ndarray):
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
        return [
            default_rng(seq) for seq in self.bit_generator.seed_seq.spawn(n_children)
        ]


def default_rng(seed=None):
    if isinstance(seed, Generator):
        return seed
    return Generator(seed if isinstance(seed, BitGenerator) else PCG64(seed))


class RandomState(Generator):
    """Legacy MT19937 uniform stream for scalar integer seeds."""

    def __init__(self, seed=None):
        self.seed(seed)

    def seed(self, seed=None):
        seed = (
            int.from_bytes(os.urandom(4), "little")
            if seed is None
            else operator.index(seed)
        )
        if not 0 <= seed <= _MASK32:
            raise ValueError("seed must be a 32-bit unsigned integer")
        self._mt = [seed]
        for i in range(1, 624):
            last = self._mt[-1]
            self._mt.append((1812433253 * (last ^ (last >> 30)) + i) & _MASK32)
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
        return self.integers(low, high, size, dtype)

    random_sample = Generator.random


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
