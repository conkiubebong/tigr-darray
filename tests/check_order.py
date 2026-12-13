"""Check dense DArray float64 ordering with NumPy and raw IEEE data."""

import argparse
import re
import subprocess
from itertools import product
from pathlib import Path

import numpy as np


def execute(exe, *args):
    return subprocess.run(
        [str(exe), *map(str, args)], check=True, capture_output=True, text=True
    )


def run(exe, *args):
    return execute(exe, *args, len(args))


def argument(array):
    return (array.ndim, *array.shape, *array.ravel().view(np.int64))


def read_array(result):
    fields = list(map(int, result.stdout.split()))
    assert fields
    rank = fields[0]
    return np.array(fields[1 + rank :], dtype=np.int64).reshape(fields[1 : 1 + rank])


def cases():
    rng = np.random.default_rng(2819)
    exceptional = np.array(
        [
            0xFFF0000000000000,
            0,
            0x8000000000000000,
            0x7FF0000000000000,
            0x7FF80000000000AA,
            0xFFF8000000000011,
            0x7FF0000000000005,
            1,
            0x8000000000000001,
            0x0010000000000000,
            0x8010000000000000,
            0x3FF0000000000000,
            0xBFF0000000000000,
            0x7FEFFFFFFFFFFFFF,
        ],
        dtype=np.uint64,
    ).view(np.float64)
    yield exceptional
    yield np.concatenate((exceptional[::-1], exceptional, exceptional[::-1]))
    for shape in (
        (0,),
        (0, 3),
        (3, 0),
        (1,),
        (4, 1, 3),
        (5, 3, 4),
        (2, 33, 4),
        (2, 3, 59),
        (95,),
        (129,),
    ):
        yield rng.choice(exceptional, size=shape)
    for width in (2, 16, 31, 32, 33, 129, 255, 256, 257, 983):
        yield rng.bit_generator.random_raw(width).view(np.float64)
    # A single digit can be the sign bit alone. Stable ties still carry their
    # input indices even when all remaining key bits are shared.
    yield np.tile([2.0, -2.0, 2.0], 23)
    for width in (33, 64, 65, 257):
        # Pack indices into a constant nonzero suffix and vary digit parity.
        mantissa = rng.integers(0, 4096, width, dtype=np.uint64) << 12
        bits = 0x3FF0000000000005 | mantissa
        yield bits.view(np.float64)
        # A strided axis alternates a packable lane and a full-entropy lane
        # while reusing both permutation buffers in the same operation.
        yield np.stack((bits, rng.bit_generator.random_raw(width)), axis=1).view(
            np.float64
        )
    yield np.arange(200, dtype=np.float64)
    yield np.arange(200, 0, -1, dtype=np.float64)
    yield np.repeat(np.arange(23, 0, -1, dtype=np.float64), 3)
    yield np.full(149, np.nan)
    yield np.array(-0.0)


def check_sort(exe):
    count = 0
    native_descending = np.lib.NumpyVersion(np.__version__) >= "2.5.0"
    for array in cases():
        axes = [None, *range(-array.ndim, array.ndim)] if array.ndim else [None]
        for axis, descending in product(axes, (False, True)):
            flatten = axis is None
            args = (
                *argument(array),
                axis if axis is not None else -1,
                int(flatten),
                int(descending),
            )
            if native_descending:
                indices = np.argsort(array, axis=axis, stable=True, descending=descending)
            else:
                # NumPy before 2.5 has ascending order only.
                indices = np.argsort(-array if descending else array, axis=axis, stable=True)
            ordered_bits = (
                array.ravel()[indices]
                if flatten
                else np.take_along_axis(array, indices, axis)
            ).view(np.int64)
            actual_values = read_array(run(exe, "sort", *args))
            np.testing.assert_array_equal(actual_values, ordered_bits)
            np.testing.assert_array_equal(
                read_array(run(exe, "argsort", *args)), indices
            )
            count += 2
            if not flatten:
                np.testing.assert_array_equal(
                    read_array(run(exe, "inplace", *args)), ordered_bits
                )
                count += 1
    for axis, descending in product((-1, 0), (False, True)):
        scalar = np.array(4.0)
        args = (*argument(scalar), axis, 0, int(descending))
        np.testing.assert_array_equal(
            read_array(run(exe, "argsort", *args)),
            np.argsort(scalar, axis, stable=True),
        )
        count += 1
    return count


def check_search(exe):
    query = np.array(
        [[float("-inf"), -3, -0.0, 0.0], [1, 4, float("inf"), float("nan")]]
    )
    inputs = (
        np.array([], dtype=np.float64),
        np.array([2.0]),
        np.array([np.nan, -0.0, -np.inf, np.inf, -3.0, 0, np.nan, 2, 2, 2, 2, 1]),
        np.full(201, np.nan),
        np.repeat(np.arange(-125, 112, dtype=np.float64), 4),
    )
    count = 0
    for source, side in product(inputs, ("left", "right")):
        sorter = np.argsort(source, stable=True)
        sorted_source = source[sorter]
        for probes in (query, np.array(-0.0), np.empty((2, 0, 3), dtype=np.float64)):
            for mode, values in (("search", sorted_source), ("indirect", source)):
                expected = np.searchsorted(
                    values, probes, side, sorter=sorter if mode == "indirect" else None
                )
                actual = read_array(
                    run(exe, mode, *argument(values), side, *argument(probes))
                )
                np.testing.assert_array_equal(actual, expected)
                count += 1
        for value in (-0.0, np.nan):
            actual = int(
                run(
                    exe,
                    "scalar",
                    *argument(sorted_source),
                    side,
                    *argument(np.array(value)),
                ).stdout
            )
            assert actual == np.searchsorted(sorted_source, value, side)
            count += 1
    # Exercise both sides of the dense fixed-step search, including the
    # last slot of odd-sized intervals and a trailing NaN.
    for width, side in product((2, 3, 7, 8, 31, 32, 33, 127, 128, 129, 257), ("left", "right")):
        positions = np.arange(width)
        source = (positions // 2).astype(np.float64)
        source[-1] = np.nan
        probes = np.concatenate(([-np.inf], source[:-1] - 0.5, source[:-1], [np.inf, np.nan]))
        actual = read_array(run(exe, "search", *argument(source), side, *argument(probes)))
        np.testing.assert_array_equal(actual, np.searchsorted(source, probes, side))
        count += 1
    return count


def check_search_batches(exe):
    sizes = (
        (0, 17, "ordered"),
        (31, 7, "random"),
        (32, 7, "random"),
        (32, 129, "ordered"),
        (33, 11, "mixed"),
        (127, 16, "ordered"),
        (129, 16, "ordered"),
        (257, 53, "mixed"),
        (8191, 65, "random"),
        (8192, 65, "random"),
        (8193, 79, "random"),
        (8193, 67, "mixed"),
        (32781, 129, "ordered"),
    )
    passed = 0
    for (width, count, pattern), side in product(sizes, ("left", "right")):
        source = (np.arange(width) // 3).astype(np.float64)
        if width > 2:
            source[-2:] = [np.inf, np.nan]
        positions = np.arange(count)
        ranks = (
            positions * (width + 9) // max(1, count - 1) - 4
            if pattern == "ordered"
            else (17 + 137 * positions) % (width + 9) - 4
        )
        probes = (ranks // 3).astype(np.float64)
        if pattern == "mixed":
            probes[positions % 13 == 3] = np.nan
        actual = read_array(run(exe, "search-stress", width, count, pattern, side))
        np.testing.assert_array_equal(actual, np.searchsorted(source, probes, side))
        passed += 1
    return passed


def verify(exe, mem_driver=None):
    sorts = check_sort(exe)
    searches = check_search(exe) + check_search_batches(exe)
    assert run(exe, "errors").stdout.strip() == "7"
    assert run(exe, "search-errors").stdout.strip() == "3"
    print(
        f"PASS {sorts} sort/argsort cases, {searches} searchsorted cases and ten rejections"
    )
    if mem_driver is not None:
        pattern = re.compile(r"mem: alloc=(\d+) free=\d+ live=(\d+) peak=(\d+)")
        for mode, label in (("repeat", "sorting workspace"), ("search-repeat", "search output")):
            counts = []
            for runs in (0, 10, 1000):
                match = pattern.search(run(mem_driver, mode, runs).stderr)
                assert match
                counts.append(tuple(map(int, match.groups())))
            assert counts[0][:2] == counts[1][:2] == counts[2][:2], counts
            assert counts[2][2] <= counts[1][2] + 64, counts
            print(f"PASS steady {label}", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=lambda value: Path(value).resolve())
    parser.add_argument("--mem-driver", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    verify(args.driver, args.mem_driver)
