"""Verify DArray's float64 view contracts against NumPy's basic indexing."""

import argparse
from pathlib import Path
import random
import subprocess

import numpy as np


def call(driver, *arguments):
    return subprocess.check_output([driver, *map(str, arguments)], text=True, timeout=10).strip()


def encode(bounds):
    start, stop, step = bounds
    return (start or 0, stop or 0, step, int(start is None), int(stop is None))


def verify(driver):
    assert call(driver, "checks") == "view checks"
    assert call(driver, 2000, "lifetime") == "2000"
    cases = [
        (3, 5, (None, None, -1), (None, None, -1), 0),
        (3, 5, (None, -1, -1), (None, None, 1), 0),
        (3, 5, (0, 5, 2), (1, 3, 1), 1),
        (0, 5, (8, -8, -2), (None, None, 1), 1),
        (5, 0, (None, None, 1), (8, -8, -2), 0),
        (6, 7, (None, None, 2), (None, None, 2), 0),
    ]
    rng = random.Random(583)
    for _ in range(300):
        rows, cols = rng.randrange(9), rng.randrange(9)
        choices = [None, *range(-12, 13)]
        bounds = [
            (rng.choice(choices), rng.choice(choices), rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]))
            for _ in range(2)
        ]
        cases.append((rows, cols, *bounds, rng.randrange(2)))
    for rows, cols, x, y, transpose in cases:
        owner = (np.arange(rows * cols, dtype=np.float64) * 3 - 5).reshape(rows, cols)
        result = owner[slice(*y), slice(*x)]
        if transpose:
            result = result.T
        parsed = list(map(int, call(driver, rows, cols, *encode(x), *encode(y), transpose, "oracle").split()))
        assert tuple(parsed[:2]) == result.shape
        if result.size:
            for extent, stride, recorded in zip(result.shape, result.strides, parsed[2:4], strict=True):
                if extent > 1:
                    assert recorded == stride // result.itemsize
        assert parsed[4:] == result.ravel().astype(int).tolist()
    print(f"PASS {len(cases)} NumPy slice cases, writable aliases, detached views, empty ranks and bounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    verify(args.driver.resolve())
