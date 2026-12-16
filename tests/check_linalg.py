# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare binary64 LU, solve, inverse and determinant with NumPy."""
import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def invoke(driver, mode, *tail):
    return subprocess.run([driver, mode, *map(str, tail)], capture_output=True,
                          timeout=60, text=True)


def make_matrix(rng, shape):
    n = shape[-1]
    data = rng.uniform(-1, 1, shape)
    if n == 0 or not data.size:
        return data
    data += np.eye(n) * (n + 1)
    permutation = rng.permutation(n)
    return data[..., permutation, :]


def dims_arg(shape):
    return ",".join(map(str, shape)) if shape else "scalar"


def read_output(stdout, count):
    values = iter(stdout.split())
    arrays = []
    for _ in range(count):
        rank = int(next(values))
        shape = tuple(int(next(values)) for _ in range(rank))
        size = int(np.prod(shape, dtype=np.int64))
        raw = np.array([int(next(values)) for _ in range(size)], dtype=np.int64)
        arrays.append(raw.view(np.float64).reshape(shape))
    assert next(values, None) is None
    return arrays


def compare(driver, root, mode, a, b=None, expected_override=None):
    first = root / "matrix.f64"
    second = root / "rhs.f64"
    np.asarray(a, dtype="<f8").tofile(first)
    if b is not None:
        np.asarray(b, dtype="<f8").tofile(second)
    with np.errstate(all="ignore"):
        try:
            if expected_override is not None:
                expected = expected_override
            elif mode == "solve" or mode == "factored":
                if mode == "factored" and b.ndim > 2:
                    expected = np.linalg.solve(a[np.newaxis, ...], b)
                else:
                    expected = np.linalg.solve(a, b)
            else:
                expected = getattr(np.linalg, mode)(a)
        except (np.linalg.LinAlgError, ValueError):
            failed = invoke(driver, mode, first, dims_arg(a.shape), second, dims_arg(b.shape) if b is not None else "scalar")
            assert failed.returncode == 1 and "ValueError:" in failed.stderr, (mode, a.shape, failed.stderr)
            return False
    result = invoke(driver, mode, first, dims_arg(a.shape), second, dims_arg(b.shape) if b is not None else "scalar")
    assert result.returncode == 0, (mode, a.shape, result.stderr)
    wanted = expected if mode == "slogdet" else (expected,)
    got = read_output(result.stdout, len(wanted))
    for i, (value, reference) in enumerate(zip(got, wanted)):
        assert value.shape == reference.shape
        if mode == "slogdet" and i == 0:
            np.testing.assert_array_equal(value, reference, err_msg=str(a.shape))
        else:
            atol = 1e-12 if mode in ("solve", "factored", "inv") else 4 * np.nextafter(0., 1.)
            np.testing.assert_allclose(value, reference, rtol=2e-11, atol=atol, equal_nan=True,
                                       err_msg=f"{mode} {a.shape} {None if b is None else b.shape}")
    if b is not None and mode == "solve" and a.size and b.size and np.all(np.isfinite(got[0])):
        vector = b.ndim == 1
        sol = got[0][..., :, np.newaxis] if vector else got[0]
        target = b[:, np.newaxis] if vector else b
        residual = a @ sol - target
        assert np.max(np.abs(residual)) <= 2e-11 * max(1.0, np.linalg.norm(b.ravel(), ord=np.inf))
    return True


def verify(driver, memory=False):
    rng = np.random.default_rng(637420)
    solved = rejected = determinants = 0
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        explicit = [
            ((0, 0), (0,)), ((0, 0), (0, 5)), ((2, 0, 0), (0,)), ((0, 2, 2), (2, 0)),
            ((0, 2, 2), (1, 2, 3)), ((2, 2), (0, 2, 1)), ((2, 2), (2, 0)),
            ((1, 2, 3, 3), (4, 1, 3, 5)), ((3, 3), (4, 3, 2)), ((2, 1, 5, 5), (3, 5, 2)),
            ((4, 5, 5), (5,)), ((7, 7), (7,)), ((33, 33), (33, 9)), ((1, 1), (1, 2)),
            ((1,) * 62 + (3, 3), (3,)), ((2, 2), (1,) * 62 + (2, 3)), ((2, 3), (2,)),
            ((2, 2), (3,)), ((2, 2), (2, 3, 2)), ((3, 2, 2), (4, 2, 1)), ((33, 33), (2, 33, 4)), ((64, 64), (64, 3)), ((128, 128), (128, 2)),
            ((2, 2), ()), ((2,), (2,)),
        ]
        for _ in range(90):
            common = tuple(map(int, rng.integers(0, 4, 3)))
            batch_a = tuple(x if rng.integers(2) else 1 for x in common)
            batch_b = tuple(x if rng.integers(2) else 1 for x in common)
            size = int(rng.integers(1, 11))
            cols = int(rng.integers(0, 10))
            explicit.append((batch_a[int(rng.integers(4)):] + (size, size),
                             batch_b[int(rng.integers(4)):] + (size, cols)))
        for ashape, bshape in explicit:
            a = make_matrix(rng, ashape) if len(ashape) >= 2 and ashape[-1] == ashape[-2] else rng.random(ashape)
            b = rng.normal(size=bshape)
            if compare(driver, root, "solve", a, b):
                solved += 1
            else:
                rejected += 1
        tiny = np.nextafter(0.0, 1.0)
        special = [np.empty((0, 0)), np.empty((2, 0, 0)), np.empty((0, 5, 5)),
                   np.array([[0., 2.], [1., 0.]]), np.array([[0., 0.], [1., 0.]]),
                   np.zeros((2, 2)), np.array([[np.nan]]), np.array([[np.inf]]),
                   np.array([[-np.inf]]), np.array([[0., 0.], [np.nan, 0.]]),
                   np.diag([1e308, 1e308]), np.diag([-1e-308, 1e-308]),
                   np.diag([1e-320, 2.]), np.array([[tiny, 0.], [tiny, 1.]])]
        special.extend(make_matrix(rng, shape) for shape in [(3, 4, 4), (2, 3, 5, 5),
                       (9, 9), (12, 12), (4, 3, 1, 1), (33, 33), (1,) * 62 + (2, 2)])
        for a in special:
            for operation in ("det", "slogdet", "inv"):
                if operation == "inv" and np.any((0 < np.abs(a)) & (np.abs(a) < np.finfo(float).tiny)):
                    continue
                if compare(driver, root, operation, a):
                    determinants += 1
                else:
                    rejected += 1
        a = np.array([[[2.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]])
        assert not compare(driver, root, "solve", a, np.zeros((2, 0)))
        rejected += 1
        singular = np.eye(25)
        singular[14] = 0
        assert not compare(driver, root, "solve", singular, np.zeros((25, 0)))
        rejected += 1
        # Both products are exactly representable after opposing exponents cancel.
        balanced = np.diag(np.ldexp(np.ones(4), [700, 700, -700, -700]))
        assert compare(driver, root, "det", balanced, expected_override=np.array(1.))
        determinants += 1
        # Check the limiting math directly when a reciprocal is unrepresentable.
        # OpenBLAS may propagate NaNs or skip scaling the subnormal column.
        for extreme, inverse in ((np.diag([1e-320, 2.]), np.diag([np.inf, 0.5])),
                                 (np.diag([2., 1e-320]), np.diag([0.5, np.inf])),
                                 (np.array([[tiny, 0.], [tiny, 1.]]), np.array([[np.inf, 0.], [-1., 1.]]))):
            assert compare(driver, root, "inv", extreme, expected_override=inverse)
            assert compare(driver, root, "solve", extreme, np.eye(2), expected_override=inverse)
            solved += 1
            determinants += 1
        extreme = np.diag([1e-320, 2.])
        assert compare(driver, root, "solve", extreme, np.array([1e-320, 1.]),
                       expected_override=np.array([1., 0.5]))
        solved += 1
        for shape in ((2,), (2, 2), (3, 2, 4), (0, 2, 3), (2, 0)):
            assert compare(driver, root, "factored", a[0], rng.random(shape))
            solved += 1
    errors = invoke(driver, "errors", "-", "-", "-", "-")
    assert errors.returncode == 0 and errors.stdout.strip() == "9", errors.stderr
    print(f"PASS {solved} solves, {determinants} determinant or inverse cases, {rejected} errors and 9 pre-write checks")
    if memory:
        for mode in ("repeat", "repeat-packed"):
            stats = []
            for rounds in (0, 10, 1000):
                result = invoke(driver, mode, rounds, "-", "-", "-")
                assert result.returncode == 0 and result.stdout.strip() == str(rounds), result.stderr
                counters = re.search(r"alloc=(\d+) free=\d+ live=(\d+)", result.stderr)
                assert counters is not None, result.stderr
                stats.append(tuple(map(int, counters.groups())))
            assert len(set(stats)) == 1, stats
            print(f"PASS stable {mode} allocations with reusable LU and solve workspace: {stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=Path)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    verify(args.driver.resolve(), args.memory)
