# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check dense float64 joins against NumPy with exact shape and bits."""

import argparse
from pathlib import Path
import random
import re
import subprocess

import numpy as np


BITS = np.array([
    0, 1 << 63, 4607182418800017408, 9218868437227405312,
    18442240474082181120, 9221120237041090561, 1,
], dtype=np.uint64).view(np.float64)


def values(shape, part):
    length = np.prod(shape, dtype=np.int64).item()
    data = (part * 29 + np.arange(length) * 17 - 40) / 8.0
    data[:min(length, len(BITS))] = np.roll(BITS, -part)[:min(length, len(BITS))]
    return data.reshape(shape)


def execute(driver, *args):
    return subprocess.run([str(driver), *map(str, args)], check=True, text=True,
                          capture_output=True, timeout=30)


def verify_case(driver, mode, axis, shapes):
    data = [values(shape, i) for i, shape in enumerate(shapes)]
    entry = np.stack if mode == "stack" else np.concatenate
    args = [axis, len(shapes)]
    for shape in shapes:
        args.extend((len(shape), *shape))
    output = execute(driver, *args, len(args), mode).stdout.strip()
    try:
        expected = entry(data, axis=None if mode == "flat" else axis)
    except (ValueError, IndexError):
        assert output == "ValueError", (mode, axis, shapes, output)
        return
    actual = np.fromstring(output, dtype=np.int64, sep=" ")
    rank = actual[0]
    assert tuple(actual[1:rank + 1]) == expected.shape, (mode, axis, shapes)
    np.testing.assert_array_equal(actual[rank + 1:], expected.view(np.int64).ravel())


def cases():
    for mode in ("concat", "stack", "flat"):
        yield mode, 0, ()
        yield mode, 0, ((), ())
        yield mode, 0, ((2, 3), (2, 3, 1))
        yield mode, 1, ((2, 0, 3), (2, 0, 4))
        yield mode, -20, ((1,), (1,))
    yield "stack", -1, ((), (), ())
    yield "stack", 0, ((0, 1), (0, 1))
    yield "concat", 1, ((2, 0), (2, 0), (2, 0))
    yield "concat", -1, ((2, 0), (2, 3), (2, 1))
    yield "concat", 0, ((2, 1),)
    yield "stack", 3, ((2, 3, 1),)
    yield "flat", 0, ((), (0,), (2, 3), (1, 2, 2, 3))
    yield "concat", 63, ((1,) * 64, (1,) * 63 + (2,))
    yield "stack", 0, ((1,) * 63, (1,) * 63)
    yield "stack", 0, ((1,) * 64,)
    rng = random.Random(1703)
    for _ in range(126):
        rank = rng.randrange(1, 5)
        shape = tuple(rng.randrange(4) for _ in range(rank))
        n = rng.randrange(1, 5)
        mode = rng.choice(("concat", "stack", "flat"))
        axis = rng.randrange(rank + (mode == "stack"))
        if mode == "concat":
            shapes = tuple(shape[:axis] + (rng.randrange(4),) + shape[axis + 1:]
                           for _ in range(n))
        else:
            shapes = (shape,) * n
        if rng.randrange(2):
            axis -= rank + (mode == "stack")
        yield mode, axis, shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    driver = args.driver.resolve()
    assert execute(driver, "check").stdout.strip() == "1"
    suite = list(cases())
    for mode, axis, shapes in suite:
        verify_case(driver, mode, axis, shapes)
    print(f"DArray float64 joins match NumPy {np.__version__} in {len(suite)} cases")
    if args.memory:
        counts = []
        for rounds in (0, 10, 1000):
            report = execute(driver, rounds, "memory")
            assert report.stdout.strip() == str(rounds), report
            match = re.search(r"mem: alloc=(\d+) free=(\d+) live=(\d+)", report.stderr)
            assert match is not None, report.stderr
            counts.append(int(match[3]))
            print(report.stderr.strip())
        assert len(set(counts)) == 1, counts


if __name__ == "__main__":
    main()
