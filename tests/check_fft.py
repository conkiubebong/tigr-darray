"""Compare DArray complex and real transforms with pinned NumPy."""

import argparse
from pathlib import Path
import re
import subprocess

import numpy as np


def execute(driver, *args):
    result = subprocess.run([driver, *map(str, args)], text=True, capture_output=True, timeout=30)
    if result.returncode:
        raise AssertionError((args, result.returncode, result.stderr))
    return result


def signal(size, seed, real=False):
    k = np.arange(size, dtype=np.int64)
    values = ((k * 73 + seed * 61) % 509 - 254) / 256
    if real:
        return values
    return values + 1j * (((k * 41 + seed * 43) % 503 - 251) / 256)


def compare(driver, mode, size, n, norm, seed):
    actual = np.fromstring(execute(driver, mode, size, n, norm, seed).stdout, sep=" ")
    if size == 0:
        # An explicit length pads the empty input with zeros.
        bins = n // 2 + 1 if mode == "rfft" else n
        slots = bins if mode == "irfft" else 2 * bins
        np.testing.assert_array_equal(actual, np.zeros(slots))
        return
    data = signal(size, seed, mode == "rfft")
    if mode == "alias":
        expected = np.fft.fft(data, norm=norm)
    else:
        expected = getattr(np.fft, mode)(data, n=None if n == -1 else n, norm=norm)
    if np.iscomplexobj(expected):
        actual = actual[::2] + 1j * actual[1::2]
    np.testing.assert_allclose(actual, expected, atol=4e-11, rtol=4e-12,
                               err_msg=str((mode, size, n, norm, seed)))


def verify(driver, mem_driver=None):
    cases = []
    for n in (1, 2, 3, 4, 5, 7, 8, 9, 16, 24, 31, 32, 127, 256, 257, 1009, 2048, 4093):
        cases.append(("fft", n, -1, "backward", n))
        cases.append(("ifft", n, -1, "forward", n))
    for n in (12, 14, 15, 21, 25, 27, 35, 49, 63, 175, 243, 625, 768, 1008, 1536, 4095, 4096, 6561):
        for mode in ("fft", "ifft"):
            cases.append((mode, n, -1, "backward", n))
    for norm in ("backward", "forward", "ortho"):
        for mode in ("fft", "ifft", "rfft", "irfft"):
            for size, n in ((0, 7), (0, 35), (3, 6), (9, 4), (8, 7), (19, 19), (33, 35), (49, 45)):
                cases.append((mode, size, n, norm, 107))
        cases.extend((("rfft", 23, -1, norm, 41), ("irfft", 11, -1, norm, 41)))
        cases.extend(("alias", n, -1, norm, 98) for n in (1, 32, 35, 37, 1008))
    for case in cases:
        compare(driver, *case)
    assert execute(driver, "errors", 0, 0, "backward", 0).stdout.strip() == "6"
    empty_cases = sum(case[1] == 0 for case in cases)
    print(f"PASS {len(cases) - empty_cases} NumPy FFT cases, {empty_cases} exact zero-padding cases, "
          "alias reuse and six pre-write rejection checks")
    if mem_driver is not None:
        for n in (64, 67, 1008):
            stats = []
            for rounds in (0, 10, 1000):
                run = execute(mem_driver, "repeat", n, rounds, "backward", 0)
                assert int(run.stdout) == rounds
                match = re.search(r"mem: alloc=(\d+) free=\d+ live=(\d+) peak=(\d+)", run.stderr)
                assert match, run.stderr
                stats.append(tuple(map(int, match.groups())))
            assert stats[0][:2] == stats[1][:2] == stats[2][:2], stats
            assert stats[2][2] <= stats[1][2] + 64, stats
            print(f"PASS n={n} reused buffers and allocation counters {stats}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=lambda value: Path(value).resolve())
    parser.add_argument("--mem-driver", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    verify(args.driver, args.mem_driver)
