# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare DArray float64 reductions with NumPy."""
import argparse
from pathlib import Path
import re
import subprocess
import warnings

import numpy as np


OPERATIONS = ("sum", "prod", "mean", "min", "max")
NUMPY_IEEE_ZERO = bool(np.signbit(np.min(np.array([-0.0, 0.0]))))


def execute(driver, *argv):
    return subprocess.run([str(driver), *map(str, argv)], capture_output=True, text=True, timeout=30)


def compare(driver, source, op, axes, keep, where=None, initial=None):
    mask = [-1] if where is None else [where.ndim, *where.shape, where.size, *where.ravel().astype(int)]
    selection = [-1] if axes is None else [len(axes), *axes]
    seed = np.float64(0.0 if initial is None else initial).view(np.int64)
    args = [op, int(keep), int(initial is not None), seed, int(NUMPY_IEEE_ZERO), source.ndim, *source.shape,
            *selection, *mask, *source.ravel().view(np.int64)]
    result = execute(driver, *args, len(args))
    options = {"axis": axes, "keepdims": keep}
    if where is not None:
        options["where"] = where
    if initial is not None:
        options["initial"] = initial
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = getattr(np, op)(source, **options)
    except (ValueError, np.exceptions.AxisError, TypeError):
        assert result.returncode == 1 and "ValueError" in result.stderr, (args[:16], result)
        return
    assert result.returncode == 0, (op, source.shape, axes, result.stderr)
    words = np.array([int(x) for x in result.stdout.split()], dtype=np.int64)
    rank = int(words[0])
    shape = tuple(words[1:rank + 1])
    assert shape == expected.shape, (shape, expected.shape, op, axes)
    observed = words[rank + 1:].view(np.float64).reshape(shape)
    np.testing.assert_allclose(observed, expected, atol=2e-13, rtol=2e-13, equal_nan=True)
    if op in ("min", "max", "prod"):
        np.testing.assert_array_equal(np.signbit(observed[observed == 0]),
                                      np.signbit(expected[expected == 0]),
                                      err_msg=f"{op} shape={source.shape} axes={axes} masked={where is not None}")


def verify(driver, mem_driver):
    zero_modes = execute(driver, "zero-modes")
    assert zero_modes.returncode == 0 and zero_modes.stdout.strip() == "PASS signed zero policies", zero_modes
    columns = execute(driver, 3, "columns")
    assert columns.returncode == 0 and columns.stdout.strip() == "3", columns
    rows = execute(driver, 3, "rows")
    assert rows.returncode == 0 and rows.stdout.strip() == "3", rows
    rng = np.random.default_rng(9892)
    cases = 0
    for shape, selections in (
        ((), ((), None, (0,))),
        ((0,), (None, (), (0,))),
        ((0, 2), ((0,), (1,), None)),
        ((2, 0, 3), ((0, 2), (-2,), None)),
        ((3, 4), (None, (0,), (-1,), (0, -2), (2,), ())),
        ((3, 4, 5), ((0, 2), (2, 0), (0, 1), (1, 2), (-3,), (-2,), None)),
        ((1,) * 64, ((63, 0, -3), (), None)),
        ((4, 2, 1, 5, 6), ((0, 2, -1), (1, 3), None)),
        ((2, 511), ((0,), (1,), None)),
    ):
        source = (rng.integers(-10, 11, size=shape) / 8.0).astype(np.float64)
        for axes in selections:
            for op in OPERATIONS:
                compare(driver, source, op, axes, keep=(cases % 2 == 0))
                cases += 1
    source = rng.uniform(0.7, 1.3, size=(3, 4, 5))
    source[0, 2, 3] = np.nan
    source[2, 3, 1] = np.inf
    for mask in (np.array(False), np.array(True), np.array([False, True, False, True, False]),
                 rng.integers(0, 2, size=(3, 1, 5)).astype(bool), np.array([True, False])):
        for axes in (None, (0, -1), (1,), ()):
            for op in OPERATIONS:
                compare(driver, source, op, axes, keep=True, where=mask,
                        initial=None if op == "mean" else -2.0)
                cases += 1
    for payload in (
        np.array([np.nan, 3.0, -8.0, np.inf, -np.inf]),
        np.array([-0.0, 0.0]), np.array([0.0, -0.0]),
        np.array([np.nextafter(0.0, 1.0), 1e-310, -1e-311]),
        rng.normal(size=797),
    ):
        for op in OPERATIONS:
            compare(driver, payload, op, (0,), False)
            cases += 1
    for op in ("min", "max"):
        compare(driver, np.zeros((4, 0)), op, (1,), False, initial=-7.0)
        compare(driver, np.ones((3,)), op, (0,), False, where=np.array(True))
        for axes in ((0,), (1,)):
            zeros = np.array([[-0.0, 0.0], [0.0, -0.0]])
            compare(driver, zeros, op, axes, True)
            compare(driver, zeros, op, axes, True, where=np.ones((2, 1), dtype=bool), initial=-0.0)
        cases += 6
    print(f"PASS {cases} NumPy {np.__version__} reduction and rejection cases")
    if mem_driver is not None:
        for mode in ("repeat", "invalid", "columns", "rows"):
            stats = []
            for rounds in (0, 10, 1000):
                result = execute(mem_driver, rounds, mode)
                assert result.returncode == 0 and result.stdout.strip() == str(rounds), result
                match = re.search(r"mem: alloc=(\d+) free=\d+ live=(\d+) peak=(\d+)", result.stderr)
                assert match, result
                stats.append(tuple(map(int, match.groups())))
            assert stats[0][1] == stats[1][1] == stats[2][1], stats
            if mode in ("repeat", "columns", "rows"):
                assert stats[0][0] == stats[1][0] == stats[2][0], stats
            print(f"PASS {mode} allocation and live counts {stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=lambda p: Path(p).resolve())
    parser.add_argument("--mem-driver", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    verify(args.driver, args.mem_driver)
