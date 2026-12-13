# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify native broadcasting, reductions and byte histograms against NumPy."""

import argparse
from pathlib import Path
import random
import subprocess

import numpy as np


def execute(driver, *args):
    result = subprocess.check_output(
        [str(driver), *map(str, args)],
        text=True,
        timeout=20,
    )
    return np.fromstring(result, dtype=np.int64, sep=" ")


def values(shape, seed):
    elements = int(np.prod(shape, dtype=np.int64))
    return ((np.arange(elements, dtype=np.int64) * 17 + seed) % 29 - 14).reshape(shape)


def check_broadcast(driver, left, right):
    args = (len(left), *left, len(right), *right)
    output = execute(driver, *args, len(args))
    expected = values(left, 3) + values(right, 9)
    rank = output[0]
    assert tuple(output[1 : rank + 1]) == expected.shape, (left, right)
    assert output[rank + 1] == expected.sum(), (left, right)
    np.testing.assert_array_equal(output[rank + 2 :].reshape(expected.shape), expected)


def check_histogram(driver, stride, width, height, repeated):
    output = execute(driver, stride, width, height, repeated, "histogram")
    y, x = np.ogrid[:height, :width]
    samples = ((x // repeated * 11 + y * 19) % 251).ravel()
    np.testing.assert_array_equal(output[:256], np.bincount(samples, minlength=256))
    if samples.size:
        assert output[256] == np.sort(samples)[samples.size // 2]
    else:
        assert output.size == 256


def broadcast_cases():
    yield from (
        ((), ()),
        ((), (2, 7)),
        ((0,), (1,)),
        ((0, 4), (1, 4)),
        ((2, 1, 3, 1), (1, 4, 1, 5)),
        ((3, 4), (3, 4)),
        ((1, 3, 1), (3, 1)),
        ((1,) * 64, ()),
        ((3, 5, 9), (5, 9)),
        ((5, 9), (3, 5, 9)),
        ((2, 3, 9), (2, 1, 9)),
        ((2, 1, 9), (2, 3, 9)),
        ((2, 1, 9), (1, 3, 9)),
        ((4, 2, 1, 9), (1, 2, 1, 9)),
        ((8, 0, 9), (1, 9)),
        ((16, 17), (1, 17)),
    )
    rng = random.Random(412)
    for _ in range(64):
        shape = tuple(rng.randrange(5) for _ in range(rng.randrange(1, 6)))
        left = tuple(rng.choice((1, dim)) for dim in shape)
        right = tuple(rng.choice((1, dim)) for dim in shape)
        trim = rng.randrange(len(shape) + 1)
        yield (left[trim:], right) if rng.randrange(2) else (left, right[trim:])


def verify(driver):
    execute(driver, "check")
    for left, right in broadcast_cases():
        check_broadcast(driver, left, right)
    for stride, width, height, repeated in (
        (0, 0, 0, 1), (0, 0, 8, 1), (9, 7, 0, 1),
        (17, 11, 8, 1), (317, 298, 31, 1), (317, 298, 31, 100),
    ):
        check_histogram(driver, stride, width, height, repeated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    options = parser.parse_args()
    verify(options.driver.resolve())
    print("PASS 80 broadcasts and reductions, 6 histograms and ownership/error checks")
