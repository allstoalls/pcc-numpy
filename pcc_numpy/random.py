"""Pure Python generators for sampling on the CPU.

SeedSequence and PCG64 implement the algorithms in NumPy 2.4.4
random/bit_generator.pyx and random/src/pcg64. See licenses/NUMPY-RANDOM.txt.
"""

import builtins
from abc import ABC, abstractmethod
import sys
from types import ModuleType
import operator
import threading
import warnings
from ._distributions import (
    Distributions,
    _sample as _broadcast_draw,
    _scale,
    _check_out,
)
import os
from ._array import asarray, arange, ndarray
from ._layout import normalize_shape
from ._dtype import dtype as descriptor
from ._scalars import int64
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


class ISeedSequence(ABC):
    @abstractmethod
    def generate_state(self, n_words, dtype="u4"):
        """Produce a deterministic vector of words."""


class ISpawnableSeedSequence(ISeedSequence):
    @abstractmethod
    def spawn(self, n_children):
        """Spawn child streams."""


class SeedlessSeedSequence(ISpawnableSeedSequence):
    """Null seed provider for generators with no initial state."""

    def generate_state(self, n_words, dtype="u4"):
        raise NotImplementedError("seedless SeedSequences cannot generate state")

    def spawn(self, n_children):
        return [self] * operator.index(n_children)


class SeedSequence(ISpawnableSeedSequence):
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
        if not hasattr(self.seed_seq, "spawn"):
            raise TypeError("The underlying SeedSequence does not implement spawning")
        return [type(self)(seed) for seed in self.seed_seq.spawn(n_children)]

    def __getstate__(self):
        return self.state, self.seed_seq

    def __setstate__(self, state):
        self.lock = threading.Lock()
        if isinstance(state, dict):
            # NumPy 1.x pickled the state without a seed sequence.
            from ._io import _PickledArray

            self.seed_seq = SeedlessSeedSequence()
            for key, value in state.get("state", {}).items():
                if isinstance(value, _PickledArray):
                    state["state"][key] = value.value
            self.state = state
        else:
            current, self.seed_seq = state
            self.state = current

    def _benchmark(self, cnt, method="uint64"):
        if method not in ("uint64", "double"):
            raise ValueError("expected uint64 or double")
        draw = self._next_uint64 if method == "uint64" else self._double
        with self.lock:
            for _ in range(operator.index(cnt)):
                draw()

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
        self.seed_seq = seed if isinstance(seed, ISeedSequence) else SeedSequence(seed)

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
        # Both variants seed with the original PCG multiplier.
        self._state = (self._state * PCG64._multiplier + self._inc) & _MASK128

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


class _GeneratorMethods(Distributions):
    __slots__ = ("bit_generator",)

    def __init__(self, bit_generator):
        if isinstance(bit_generator, type):
            raise ValueError("a bit generator instance is required")
        self.bit_generator = bit_generator

    def __str__(self):
        return f"Generator({type(self.bit_generator).__name__})"

    def __repr__(self):
        return f"{self} at 0x{id(self):X}"

    def _unit(self):
        return self.bit_generator._double()

    def random(self, size=None, dtype=float, out=None):
        dt = descriptor(dtype)
        size = _check_out(dt, out, size)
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

    def integers(self, low, high=None, size=None, dtype=int64, endpoint=False):
        single = high is None
        if single:
            low, high = 0, low
        dt = descriptor(dtype)
        if dt.kind not in "iub":
            raise TypeError("expected integer dtype")
        if not dt.isnative:
            raise ValueError("non-native byteorder is not supported")
        bits = 1 if dt.kind == "b" else 8 * dt.itemsize
        minimum = -(1 << (bits - 1)) if dt.kind == "i" else 0
        limit = minimum + (1 << bits)
        buffer = available = 0

        def draw(lo, hi):
            nonlocal buffer, available
            lo, hi = int(lo), int(hi) + bool(endpoint)
            if lo < minimum or hi > limit:
                raise ValueError(f"bounds are out of range for {dt}")
            length = hi - lo
            if length <= 0:
                if single:
                    raise ValueError("high < 0" if endpoint else "high <= 0")
                raise ValueError("low > high" if endpoint else "low >= high")
            if length == 1:
                return lo
            width = min(bits, 32) if length <= 1 << 32 else 64
            mask = (1 << width) - 1
            threshold = (mask + 1) % length
            while True:
                if width < 32:
                    if not available:
                        buffer = self.bit_generator._u32()
                        available = 32
                    word = buffer & mask
                    buffer >>= width
                    available -= width
                elif width == 32:
                    word = self.bit_generator._u32()
                else:
                    word = self.bit_generator._next_uint64()
                if self._legacy_stream:
                    # RandomState consumes the same buffered words but uses
                    # the low bits and rejects candidates outside the range.
                    value = word & ((1 << (length - 1).bit_length()) - 1)
                    if value < length:
                        return lo + value
                    continue
                # Lemire's bounded integer algorithm, with rejection of the
                # short low-end interval to keep the result unbiased.
                product = word * length
                if product & mask >= threshold:
                    return lo + (product >> width)

        if isinstance(low, (int, int64)) and isinstance(high, (int, int64)):
            if size is None:
                result = draw(low, high)
            else:
                result = ndarray(size, dt)
                if result._storage.typed is None:
                    result = _broadcast_draw(draw, size, dt, low, high)
                else:
                    target = result._storage.typed
                    for i in range(result.size):
                        target[i] = draw(low, high)
        else:
            result = _broadcast_draw(draw, size, dt, low, high)
        if isinstance(result, ndarray):
            return result
        return dtype(result) if dtype is int or dtype is bool else dt.scalar(result)

    def uniform(self, low=0.0, high=1.0, size=None):
        if isinstance(low, ndarray) and not low.ndim:
            low = float(low)
        if isinstance(high, ndarray) and not high.ndim:
            high = float(high)

        def draw(lo, hi):
            width = hi - lo
            if not 0 <= width < float("inf"):
                if width < 0 and self._legacy_stream and width > -float("inf"):
                    return lo + width * self._unit()
                if width < 0:
                    raise ValueError("negative range")
                raise OverflowError("range exceeds valid bounds")
            return lo + width * self._unit()

        return _broadcast_draw(draw, size, float, low, high)

    def _ziggurat(self, normal, single=False):
        from ._sampling import draw

        return draw(self.bit_generator, normal, single)

    def normal(self, loc=0.0, scale=1.0, size=None):
        return _broadcast_draw(
            lambda mu, s: mu + _scale(s) * self._ziggurat(True), size, float, loc, scale
        )

    def standard_normal(self, size=None, dtype=float, out=None):
        dt = descriptor(dtype)
        size = _check_out(dt, out, size)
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

        from collections.abc import MutableSequence

        if not isinstance(x, ndarray) and axis != 0:
            raise NotImplementedError("axis is only supported for ndarray input")
        if isinstance(x, ndarray) and not x.ndim:
            raise TypeError("cannot shuffle a scalar")
        if isinstance(x, ndarray):
            if (
                self._legacy_stream
                and x.ndim == 1
                and type(x) is not ndarray
                and x.dtype.kind == "O"
            ):
                warnings.warn(
                    "Shuffling a one dimensional array subclass may affect the data",
                    UserWarning,
                    stacklevel=2,
                )
            x = moveaxis(x, axis, 0)
        elif not isinstance(x, MutableSequence):
            warnings.warn(
                f"you are shuffling a '{type(x).__name__}' object which is not a subclass of MutableSequence",
                UserWarning,
                stacklevel=2,
            )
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
        from ._axes import normalize_axis_index
        from ._scalars import integer

        a = arange(x) if isinstance(x, (int, integer)) else asarray(x).copy()
        axis = normalize_axis_index(axis, a.ndim)
        self.shuffle(a, axis)
        return a

    def choice(self, a, size=None, replace=True, p=None, axis=0, shuffle=True):
        """Draw positions with replacement, by partial shuffle or by Floyd sampling."""
        from bisect import bisect_right
        from itertools import accumulate
        from ._axes import normalize_axis_index
        from ._layout import size_of
        from ._selection import take

        values = asarray(a)
        shape = () if size is None else normalize_shape(size)
        count = size_of(shape)
        if not values.ndim:
            try:
                n = operator.index(a)
            except TypeError:
                raise ValueError("a must be a sequence or an integer") from None
        else:
            axis = normalize_axis_index(axis, values.ndim)
            n = values.shape[axis]
        if n <= 0 and count:
            raise ValueError("a must be non-empty unless no samples are taken")
        if not replace and count > n:
            raise ValueError("sample exceeds population")
        if p is not None:
            from ._dtype import finfo

            probs = asarray(p)
            tol = sqrt(
                max(finfo(probs.dtype).eps if probs.dtype.kind == "f" else 0, 2.0**-52)
            )
            if probs.ndim != 1 or probs.size != n:
                raise ValueError("invalid probability vector")
            weights = asarray(probs, float).tolist()
            if any(not w >= 0 for w in weights) or abs(sum(weights) - 1) > tol:
                raise ValueError("invalid probability vector")
            if not replace and sum(w > 0 for w in weights) < count:
                raise ValueError("fewer non-zero entries than samples")
            found = []
            while len(found) < count:
                cdf = list(accumulate(weights))
                scale = cdf[-1]
                cdf = [v / scale for v in cdf]
                # Draw a batch before removing duplicates. Sequential
                # removal would consume a different sequence of uniforms.
                for _ in range(count - len(found)):
                    i = bisect_right(cdf, self._unit())
                    if replace or weights[i]:
                        found.append(i)
                        if not replace:
                            weights[i] = 0.0
            indices = asarray(found, int64).reshape(shape)
        elif replace:
            indices = self.integers(0, n, size=shape, dtype=int64)
        else:
            # NumPy 2.4.4 random/_generator.pyx uses a tail shuffle for
            # dense samples and a set of already drawn indices otherwise.
            if n > 10000 and count > n // (50 if shuffle else 20):
                found = list(range(n))
                for i in range(n - 1, max(n - count, 1) - 1, -1):
                    j = self.integers(i + 1, dtype=int)
                    found[i], found[j] = found[j], found[i]
                found = found[n - count :]
            else:
                seen, found = set(), []
                for i in range(n - count, n):
                    choice = self.integers(i + 1, dtype=int)
                    if choice in seen:
                        choice = i
                    found.append(choice)
                    seen.add(choice)
                if shuffle:
                    for i in range(count - 1, 0, -1):
                        j = self.integers(i + 1, dtype=int)
                        found[i], found[j] = found[j], found[i]
            indices = asarray(found, int64).reshape(shape)
        if not values.ndim:
            return indices.item() if size is None else indices
        if not shape and values.ndim == 1:
            value = values[indices.item()]
            if size is None:
                return value
            result = ndarray((), values.dtype)
            result[()] = value
            return result
        return take(values, indices, axis)

    def spawn(self, n_children):
        return [Generator(bitgen) for bitgen in self.bit_generator.spawn(n_children)]


class Generator(_GeneratorMethods):
    __slots__ = ()

    def __reduce__(self):
        return _restore_generator, (self.bit_generator,), None

    def __setstate__(self, state):
        # Before 2.0 Generator stored the state separately from the engine.
        if state is not None:
            self.bit_generator.__setstate__(state)


def default_rng(seed=None):
    if isinstance(seed, RandomState):
        return Generator(seed.bit_generator)
    if isinstance(seed, Generator):
        return seed
    return Generator(seed if isinstance(seed, BitGenerator) else PCG64(seed))


class RandomState(_GeneratorMethods):
    """Legacy MT19937 stream for single words or sequences of 32-bit words."""

    def __init__(self, seed=None):
        if isinstance(seed, BitGenerator):
            self.bit_generator = seed
            self._gauss = None
        else:
            self.seed(seed)

    @property
    def _bit_generator(self):
        return self.bit_generator

    _legacy_stream = True

    def __str__(self):
        return f"RandomState({type(self.bit_generator).__name__})"

    def __getstate__(self):
        return self.get_state(legacy=False)

    def __setstate__(self, state):
        self.set_state(state)

    def __reduce__(self):
        return _restore_random_state, (self.bit_generator,), self.__getstate__()

    def seed(self, seed=None):
        if not isinstance(getattr(self, "bit_generator", None), (MT19937, type(None))):
            raise TypeError("can only re-seed a MT19937 BitGenerator")
        if isinstance(seed, type) and issubclass(seed, BitGenerator):
            raise ValueError("Pass an instantiated BitGenerator")
        words = None
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")
        elif isinstance(seed, (tuple, list, range, ndarray)) and getattr(
            seed, "ndim", 1
        ):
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
        engine = getattr(self, "bit_generator", None)
        if not isinstance(engine, MT19937):
            engine = object.__new__(MT19937)
            BitGenerator.__init__(engine, words if words is not None else seed)
            self.bit_generator = engine
        else:
            engine.seed_seq = SeedSequence(words if words is not None else seed)
        engine._mt = [seed]
        for i in range(1, 624):
            last = engine._mt[-1]
            engine._mt.append((1812433253 * (last ^ (last >> 30)) + i) & _MASK32)
        if words is not None:
            # MT19937 init_by_array, with modulo 2**32 updates in each pass.
            i = 1
            for factor, count in ((1664525, max(len(words), 624)), (1566083941, 623)):
                for k in range(count):
                    prev = engine._mt[i - 1]
                    j = k % len(words)
                    delta = words[j] + j if factor == 1664525 else -i
                    engine._mt[i] = (
                        (engine._mt[i] ^ ((prev ^ (prev >> 30)) * factor)) + delta
                    ) & _MASK32
                    i += 1
                    if i == 624:
                        engine._mt[0] = engine._mt[-1]
                        i = 1
            engine._mt[0] = 1 << 31
        engine._pos = 624

    def _u32(self):
        return self.bit_generator._u32()

    def _raw(self):
        return self.bit_generator._next_uint64()

    def _unit(self):
        return self.bit_generator._double()

    def rand(self, *shape):
        return self.random(shape or None)

    def randn(self, *shape):
        return self.normal(size=shape or None)

    def randint(self, low, high=None, size=None, dtype=int):
        dt = descriptor(dtype)
        if not dt.isnative:
            warnings.warn(
                "Providing a dtype with a non-native byteorder is not supported",
                DeprecationWarning,
                stacklevel=2,
            )
            dtype = dt.newbyteorder("=")
        return self.integers(low, high, size, dtype)

    def choice(self, a, size=None, replace=True, p=None):
        from bisect import bisect_right
        from itertools import accumulate
        from ._layout import size_of

        values = asarray(a)
        if values.ndim == 0:
            try:
                n = operator.index(a)
            except TypeError:
                raise ValueError("a must be 1-dimensional or an integer") from None
            values = None
        elif values.ndim == 1:
            n = values.size
        else:
            raise ValueError("a must be 1-dimensional")
        shape = () if size is None else normalize_shape(size)
        count = size_of(shape)
        if n <= 0 and count:
            raise ValueError("a must be non-empty unless no samples are taken")
        if not replace and count > n:
            raise ValueError("sample exceeds population")
        if p is None:
            if replace:
                indices = self.randint(n, size=shape)
            else:
                indices = self.permutation(n)[:count].reshape(shape)
        else:
            from ._dtype import finfo

            probs = asarray(p)
            tol = sqrt(
                max(finfo(probs.dtype).eps if probs.dtype.kind == "f" else 0, 2.0**-52)
            )
            if probs.ndim != 1 or probs.size != n:
                raise ValueError("invalid probability vector")
            weights = asarray(probs, float).tolist()
            if any(not w >= 0 for w in weights) or abs(sum(weights) - 1) > tol:
                raise ValueError("invalid probabilities")
            if not replace and count > sum(w > 0 for w in weights):
                raise ValueError("fewer non-zero probabilities than samples")
            selected = []
            while len(selected) < count:
                cumulative = list(accumulate(weights))
                cdf = [v / cumulative[-1] for v in cumulative]
                # Draw an entire batch, then retain the first occurrence
                # of each selected index in the order it was drawn.
                for _ in range(count - len(selected)):
                    i = bisect_right(cdf, self._unit())
                    if replace or weights[i]:
                        selected.append(i)
                        if not replace:
                            weights[i] = 0.0
            indices = asarray(selected, int).reshape(shape)
        if size is None:
            return int(indices.item()) if values is None else values[indices.item()]
        if values is None:
            return indices
        result = ndarray(shape, values.dtype)
        for i, j in enumerate(indices.flat):
            result._storage[i] = values._storage[
                values._offset + int(j) * values._strides[0]
            ]
        return result

    random_sample = Generator.random
    _next_uint64 = _raw

    def get_state(self, legacy=True):
        state = self.bit_generator.state
        has = int(self._gauss is not None)
        gauss = self._gauss if has else 0.0
        if legacy and isinstance(self.bit_generator, MT19937):
            return "MT19937", state["state"]["key"], state["state"]["pos"], has, gauss
        if legacy:
            warnings.warn(
                "legacy can only be used with the MT19937 BitGenerator",
                RuntimeWarning,
                stacklevel=2,
            )
        return dict(state, has_gauss=has, gauss=gauss)

    def set_state(self, state):
        if isinstance(state, tuple):
            engine = state[0]
        elif isinstance(state, dict):
            engine = state.get("bit_generator")
        else:
            raise TypeError("expected state tuple or dictionary")
        if engine != type(self.bit_generator).__name__:
            raise ValueError(
                f"state must be for a {type(self.bit_generator).__name__} generator"
            )
        self.bit_generator.state = state
        if isinstance(state, dict):
            self._gauss = state.get("gauss", 0.0) if state.get("has_gauss") else None
        else:
            self._gauss = state[4] if len(state) > 3 and state[3] else None

    def random_integers(self, low, high=None, size=None):
        if high is None:
            low, high = 1, low
        warnings.warn(
            "Use randint with an exclusive upper bound instead of random_integers",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.integers(low, high, size, endpoint=True)

    def tomaxint(self, size=None):
        return _sample(lambda: self._raw() >> 1, size, int)

    def _ziggurat(self, normal, single=False):
        return self.normal() if normal else -log(1 - self._unit())

    def normal(self, loc=0.0, scale=1.0, size=None):
        def draw(mu, sigma):
            sigma = _scale(sigma)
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
            return mu + sigma * z

        return _broadcast_draw(draw, size, float, loc, scale)


# Algorithms from NumPy 2.4.4 random/src. See licenses/NUMPY-RANDOM.txt.
class PCG64DXSM(PCG64):
    _multiplier = 0xDA942042E4DD58B5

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

    def _next_uint64(self):
        return (self._u32() << 32) | self._u32()

    def _double(self):
        return ((self._u32() >> 5) * (1 << 26) + (self._u32() >> 6)) * 2.0**-53

    _raw = _u32

    @property
    def state(self):
        return dict(
            bit_generator="MT19937",
            state=dict(key=asarray(self._mt, "u4"), pos=self._pos),
        )

    @state.setter
    def state(self, value):
        if isinstance(value, dict):
            if value["bit_generator"] != "MT19937":
                raise ValueError("expected MT19937 state")
            key, pos = value["state"]["key"], value["state"]["pos"]
        elif (
            isinstance(value, tuple) and len(value) in (3, 5) and value[0] == "MT19937"
        ):
            key, pos = value[1:3]
        else:
            raise TypeError("expected MT19937 state tuple or dictionary")
        if len(key) != 624 or not 0 <= pos <= 624:
            raise ValueError("invalid MT19937 state")
        self._mt = asarray(key, "u4").tolist()
        self._pos = operator.index(pos)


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


def _restore_bit_generator(name="MT19937"):
    for engine in (MT19937, PCG64, PCG64DXSM, SFC64, Philox):
        if name == engine.__name__:
            return engine(0)
    raise ValueError("unknown bit generator")


def get_bit_generator():
    return _legacy.bit_generator


def set_bit_generator(bitgen):
    if not isinstance(bitgen, BitGenerator):
        raise TypeError("expected a bit generator")
    _legacy.bit_generator = bitgen
    _legacy._gauss = None


def _restore_generator(engine="MT19937", bit_generator_ctor=_restore_bit_generator):
    if isinstance(engine, str):
        engine = bit_generator_ctor(engine)
    return Generator(engine)


def _restore_random_state(engine):
    if isinstance(engine, str):
        engine = _restore_bit_generator(engine)
    return RandomState(engine)


def seed(seed=None):
    engine = get_bit_generator()
    if isinstance(engine, MT19937):
        _legacy.seed(seed)
    else:
        engine.state = type(engine)(seed).state
        _legacy._gauss = None


def _random_state_method(fn):
    """Give inherited distribution methods a stable public pickle path."""
    from functools import wraps

    @wraps(fn)
    def method(self, *args, **kwargs):
        return fn(self, *args, **kwargs)

    method.__module__ = __name__
    method.__qualname__ = "RandomState." + fn.__name__
    return method


for _key, _fun in vars(Distributions).items():
    if not _key.startswith("_") and callable(_fun) and getattr(RandomState, _key) is _fun:
        setattr(RandomState, _key, _random_state_method(_fun))


_legacy = RandomState()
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


bit_generator = ModuleType(__name__ + ".bit_generator")
bit_generator.BitGenerator = BitGenerator
bit_generator.SeedSequence = SeedSequence
bit_generator.ISeedSequence = ISeedSequence
bit_generator.ISpawnableSeedSequence = ISpawnableSeedSequence
bit_generator.SeedlessSeedSequence = SeedlessSeedSequence
sys.modules[bit_generator.__name__] = bit_generator

# The legacy module and package functions share a single stream.
mtrand = ModuleType(__name__ + ".mtrand")
mtrand._rand = _legacy
mtrand.seed = _legacy.seed
mtrand.RandomState = RandomState
for _name in __all__:
    _method = globals()[_name]
    if getattr(_method, "__self__", None) is _legacy:
        setattr(mtrand, _name, _method)
sys.modules[mtrand.__name__] = mtrand


def __dir__():
    return sorted(set(__all__) | {"mtrand", "bit_generator", "get_bit_generator", "set_bit_generator"} | {key for key in globals() if key.startswith("__")})
