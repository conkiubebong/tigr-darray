# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare dense DArray matrix products, broadcasting and errors to NumPy."""
import argparse
import re
from pathlib import Path
import subprocess

import numpy as np


def input_values(shape, seed, divisor=128.0):
    return (((np.arange(np.prod(shape, dtype=np.int64), dtype=np.int64) * 71 + seed)
             % 101 - 50) / divisor).reshape(shape)


def dims_arg(shape):
    return ",".join(map(str, shape)) or "scalar"


def verify(driver, memory=False):
    for mode in ("check", "owned", "reject"):
        if memory:
            counts = []
            for rounds in (0, 10, 1000):
                result = subprocess.run([driver, mode, str(rounds), "unused"], timeout=60,
                                        capture_output=True, check=True, text=True)
                summary = re.search(r"mem: alloc=(\d+) free=\d+ live=(\d+)", result.stderr)
                assert summary, result.stderr
                allocated, live = map(int, summary.groups())
                counts.append((allocated, live))
                print(f"{mode} {rounds} repeats: {result.stderr.strip()}")
            assert len({live for _, live in counts}) == 1, counts
            if mode == "check":
                assert len({allocated for allocated, _ in counts}) == 1, counts
        else:
            subprocess.run([driver, mode, "1000", "unused"], timeout=45, check=True)
    cases = [
        ((0,), (0,)), ((5,), (5,)), ((5,), (5, 2)), ((2, 5), (5,)),
        ((8, 5), (5, 1)), ((5,), (3, 5, 2)), ((3, 5, 2), (2,)),
        ((3, 2, 5), (5,)), ((4, 3, 2), (2, 7)), ((3, 2), (5, 2, 7)),
        ((2, 1, 3, 4), (1, 3, 4, 2)), ((4, 1, 2, 7), (3, 7, 1)),
        ((3, 0), (0, 2)), ((0, 5), (5, 7)), ((0, 2, 3), (1, 3, 4)),
        ((1, 3, 7), (0, 7, 4)), ((2, 0, 3, 7), (1, 7, 4)),
        ((2, 1, 3, 0), (1, 4, 0, 5)), ((1, 3, 4), (0, 4, 2)),
        ((1,) * 62 + (2, 3), (3,)), ((2, 3), (1,) * 62 + (3, 4)),
        ((3, 129, 257), (257, 35)), ((5, 129), (129, 35)),
    ]
    rng = np.random.default_rng(189018)
    for _ in range(70):
        common = tuple(map(int, rng.integers(1, 5, 3)))
        prefix_a = tuple(x if rng.integers(2) else 1 for x in common)
        prefix_b = tuple(x if rng.integers(2) else 1 for x in common)
        m, k, n = map(int, rng.integers(0, 9, 3))
        cases.append((prefix_a[int(rng.integers(4)):] + (m, k),
                      prefix_b[int(rng.integers(4)):] + (k, n)))
    for left, right in cases:
        expected = input_values(left, 19) @ input_values(right, 31)
        words = subprocess.check_output([driver, "product", dims_arg(left), dims_arg(right)],
                                        timeout=30).split()
        rank = int(words[0])
        shape = tuple(map(int, words[1:rank + 1]))
        assert shape == expected.shape, (left, right, shape, expected.shape)
        actual = np.array(words[rank + 1:], dtype=np.int64).reshape(shape) / 16384.0
        np.testing.assert_array_equal(actual, expected, err_msg=f"{left} @ {right}")
    inexact = [((2, 5), (5,)), ((64, 64), (64, 64)), ((2, 1, 3, 129), (3, 129, 5))]
    for left, right in inexact:
        a, b = input_values(left, 19, 129.0), input_values(right, 31, 129.0)
        expected = a @ b
        words = subprocess.check_output([driver, "bits", dims_arg(left), dims_arg(right)],
                                        timeout=30).split()
        rank = int(words[0])
        shape = tuple(map(int, words[1:rank + 1]))
        assert shape == expected.shape
        actual = np.array(words[rank + 1:], dtype=np.int64).view(np.float64).reshape(shape)
        scale = np.abs(a) @ np.abs(b)
        bound = 4 * left[-1] * np.finfo(np.float64).eps * scale
        assert np.all(np.abs(actual - expected) <= bound), (left, right)
    rejected = [((), (1,)), ((1,), ()), ((2,), (3,)), ((2, 3, 4), (3, 4, 5)),
                ((0, 3, 4), (2, 4, 5)), ((2, 3, 4), (2, 5, 7))]
    for left, right in rejected:
        with np.testing.assert_raises(ValueError):
            input_values(left, 19) @ input_values(right, 31)
        actual = subprocess.check_output([driver, "product", dims_arg(left), dims_arg(right)],
                                         timeout=15).strip()
        assert actual == b"rejected", (left, right, actual)
    print(f"PASS {len(cases)} exact and {len(inexact)} rounded products and {len(rejected)} rejected shapes against NumPy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    verify(args.driver.resolve(), args.memory)
