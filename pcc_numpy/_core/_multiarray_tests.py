"""Python equivalents of the sequence and identity table test helpers."""

from operator import index as _index


_UNSET = object()


def array_indexing(mode, array, index, value=_UNSET, /):
    """Exercise the sequence protocol with a single integer index."""
    key = _index(index)
    if mode == 0:
        return array[key]
    if mode != 1:
        raise ValueError("unknown indexing mode")
    if value is _UNSET:
        raise ValueError("cannot delete array elements")
    array[key] = value


def identityhash_tester(key_length, sequence, *, replace=False):
    """Store all but the last pair by identity and look up the final key."""
    if not 1 <= _index(key_length) < 64:
        raise ValueError("invalid identity key length")
    pairs = tuple(sequence)
    table = {}
    # Keep all objects alive while their ids serve as keys.
    for i, pair in enumerate(pairs):
        if type(pair) is not tuple or len(pair) != 2:
            raise TypeError("expected a pair")
        key, value = pair
        if type(key) is not tuple or len(key) != key_length:
            raise TypeError("incorrect key tuple")
        ids = tuple(map(id, key))
        if i == len(pairs) - 1:
            return table.get(ids)
        if not replace and ids in table:
            raise RuntimeError("identity key already present")
        table[ids] = value
