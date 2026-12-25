"""Check R MT19937 and rejection sampling without an installed R runtime."""

import numpy as np
import pytest

from pimqc.statistics._r_random import RRandom


def test_r_seed_one_mixed_stream():
    """Match R 4.5.2 uniform words, sample.int plans and buffered
    continuation.
    """
    rng = RRandom(1)
    scale = 2**32
    # set.seed(1); runif(4); t(replicate(3, sample.int(7,7)-1)); runif(5)
    np.testing.assert_array_equal(
        rng.random((2, 2)) * scale,
        [[1140351025, 1598259979], [2460386461, 3900722756]],
    )
    np.testing.assert_array_equal(
        rng.permutations(7, 3),
        [[1, 4, 2, 6, 3, 0, 5], [0, 4, 5, 1, 3, 2, 6], [6, 0, 4, 5, 3, 2, 1]],
    )
    np.testing.assert_array_equal(
        rng.random(5) * scale,
        [1642343770, 3735293740, 1461787810, 2070518330, 2575115612],
    )


@pytest.mark.parametrize(
    ("size", "first", "next_word"),
    [
        (1, [0], 2566263150),
        (16, [13, 6, 10, 15, 14, 1, 9, 0, 8, 3], 2507419280),
        (17, [13, 6, 10, 14, 15, 1, 9, 0, 8, 3], 1837427899),
        (398, [397, 246, 74, 106, 193, 41, 288, 360, 323, 280], 3465902953),
        (784, [397, 246, 586, 106, 705, 41, 323, 137, 341, 373], 3042893960),
        (
            65536,
            [39158, 3178, 43713, 43808, 36163, 46217, 7541, 7136, 56529, 28036],
            3969559457,
        ),
        (
            65537,
            [3178, 43713, 43808, 36163, 46217, 7541, 7136, 56529, 28036, 16128],
            3969559457,
        ),
    ],
)
def test_r_rejection_permutation_sizes(size, first, next_word):
    """Match benchmark sizes, including R's extra word at the 16-bit
    boundary.
    """
    rng = RRandom(1107)
    with_empty = rng.permutations(size, 0)
    assert with_empty.shape == (0, size)
    plan = rng.permutations(size, 1)[0]
    np.testing.assert_array_equal(plan[: len(first)], first)
    np.testing.assert_array_equal(np.sort(plan), np.arange(size))
    assert rng.random(1)[0] * 2**32 == next_word


def test_r_stream_permutation_call_boundaries():
    """Whole and split plans consume identical RNG words."""
    split = RRandom(5023)
    merged = RRandom(5023)
    segments = np.concatenate(
        [split.permutations(493, 13), split.permutations(493, 18)]
    )
    np.testing.assert_array_equal(segments, merged.permutations(493, 31))
    np.testing.assert_array_equal(split.random(2), merged.random(2))
