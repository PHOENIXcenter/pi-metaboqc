"""R-compatible uniform and permutation streams for missingness diagnostics."""

from math import prod
from operator import index

import numpy as np
from numba import njit


# Reference behavior: R set.seed(..., kind="Mersenne-Twister",
# sample.kind="Rejection"). NumPy supplies the MT transition and tempering.
_UNIFORM_SCALE = 2.0**-32
_ZERO_UNIFORM = 0.5 / (2**32 - 1)


@njit(cache=True)
def _fill_permutations(words, masks, chunks, output):
    """Use R's rejection draws and swap-with-last sampling order."""
    size = output.shape[1]
    pool = np.empty(size, dtype=np.int64)
    cursor = 0
    for row in range(output.shape[0]):
        start = cursor
        for i in range(size):
            pool[i] = i
        for i in range(size):
            mask = masks[i]
            n_words = chunks[i]
            remaining = size - i
            draw = remaining
            while draw >= remaining:
                if cursor + n_words > len(words):
                    return row, start
                bits = 0
                for _ in range(n_words):
                    bits = (bits << 16) | (words[cursor] >> 16)
                    cursor += 1
                draw = bits & mask
            output[row, i] = pool[draw]
            pool[draw] = pool[remaining - 1]
    return output.shape[0], cursor


class RRandom:
    """An isolated R MT19937 stream with Rejection sampling semantics.

    The public NumPy MT19937 state setter accepts R's 624 initialized words.
    Each R uniform then uses one full 32-bit output word. This class provides
    only the uniform and no-replacement operations used by the diagnostic.
    """

    def __init__(self, seed: int) -> None:
        """Initialize the MT19937 state by reproducing R's seed expansion."""
        value = index(seed) & 0xFFFFFFFF
        for _ in range(51):
            value = (69069 * value + 1) & 0xFFFFFFFF
        key = np.empty(624, dtype=np.uint32)
        for i in range(len(key)):
            value = (69069 * value + 1) & 0xFFFFFFFF
            key[i] = value
        self._generator = np.random.MT19937()
        self._generator.state = {
            "bit_generator": "MT19937",
            "state": {"key": key, "pos": 624},
        }
        self._pending = np.empty(0, dtype=np.uint32)

    def _words(self, count):
        take = min(len(self._pending), count)
        if take == count:
            answer = self._pending[:take]
        else:
            fresh = self._generator.random_raw(count - take).astype(np.uint32)
            answer = np.concatenate((self._pending, fresh)) if take else fresh
        self._pending = self._pending[take:]
        return answer

    def random(self, shape: int | tuple[int, ...]) -> np.ndarray:
        """Draw runif values in call order and reshape in row-major order."""
        if not isinstance(shape, tuple):
            shape = (index(shape),)
        if any(dimension < 0 for dimension in shape):
            raise ValueError("Uniform dimensions must be nonnegative.")
        result = self._words(prod(shape)).astype(float) * _UNIFORM_SCALE
        result[result == 0] = _ZERO_UNIFORM
        return result.reshape(shape)

    def permutations(self, size: int, reps: int) -> np.ndarray:
        """Draw zero-based plans matching replicate(reps, sample.int(size))."""
        size, reps = index(size), index(reps)
        if size < 1 or reps < 0:
            raise ValueError(
                "Permutation size must be positive and reps nonnegative."
            )
        result = np.empty((reps, size), dtype=np.int64)
        bits = [(n - 1).bit_length() for n in range(size, 0, -1)]
        masks = np.asarray([(1 << b) - 1 for b in bits], dtype=np.int64)
        chunks = np.asarray([1 + b // 16 for b in bits], dtype=np.int64)
        per_rep = int(chunks.sum())
        start = 0
        reserve = max(32, (per_rep * reps * 3) // 2)
        while start < reps:
            words = self._words(max(reserve, len(self._pending)))
            filled, cursor = _fill_permutations(
                words, masks, chunks, result[start:]
            )
            self._pending = words[cursor:]
            start += filled
            if filled:
                reserve = max(32, (per_rep * (reps - start) * 3) // 2)
            else:
                reserve = 2 * len(words)
        return result
