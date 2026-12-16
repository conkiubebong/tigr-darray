# SPDX-License-Identifier: MIT OR Apache-2.0
"""NPY roundtrips and malformed input checks against pinned NumPy."""
import argparse
import ast
import hashlib
import io
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import numpy as np


def run(exe, *args, valid=True):
    result = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=90)
    if valid:
        assert result.returncode == 0, (args, result.stdout, result.stderr)
    else:
        assert result.returncode == 1 and "NPY:" in result.stderr, (args, result.stdout, result.stderr)
    return result


def npy_bytes(array, version):
    result = io.BytesIO()
    np.lib.format.write_array(result, array, version=(version, 0), allow_pickle=False)
    return result.getvalue()


def payload_offset(blob, start=0):
    width = 2 if blob[start + 6] == 1 else 4
    return start + 8 + width + int.from_bytes(blob[start + 8:start + 8 + width], "little")


def float_input(shape, dtype, fortran):
    count = int(np.prod(shape)) if shape else 1
    bits = np.arange(count, dtype=np.uint64) * 131
    bits |= np.uint64(0x3ff0000000000000)
    special = [1, 0, 0x8000000000000000, 0x7ff0000000000000, 0xfff0000000000000,
               0x7ff80000000000e1, 0xfff8000000000037, 0x7ff0000000000001]
    bits[:min(count, len(special))] = special[:count]
    array = bits.view(np.float64).reshape(shape)
    return np.array(array, dtype=dtype, order="F" if fortran else "C")


def same_dtype(actual, expected):
    assert actual == expected, (actual, expected)
    assert actual.names == expected.names


def check_raw(exe, root, name, array, version, offset=0, max_header=10000, preceding=b""):
    blob = npy_bytes(array, version)
    src = root / (name + ".npy")
    out = root / (name + "-new.npy")
    assert offset == len(preceding)
    src.write_bytes(preceding + blob)
    info = run(exe, "inspect", src, offset, max_header).stdout.strip().split(" ", 6)
    order = array.flags.f_contiguous and not array.flags.c_contiguous
    position = payload_offset(blob)
    expected = [str(version), str(order), str(array.itemsize), str(array.size),
                str(offset + position), str(array.nbytes)]
    assert info[:6] == expected and tuple(ast.literal_eval(info[6])) == array.shape, (info, expected)

    run(exe, "raw", src, out, offset, max_header)
    result = np.load(out, allow_pickle=False, max_header_size=max_header)
    same_dtype(result.dtype, array.dtype)
    assert result.shape == array.shape
    rebuilt = out.read_bytes()
    a = hashlib.sha256(blob[position:]).hexdigest()
    b = hashlib.sha256(rebuilt[payload_offset(rebuilt):]).hexdigest()
    assert a == b, (name, a, b)
    assert rebuilt[6:8] == blob[6:8]
    return src


def check_f64(exe, root):
    tested = 0
    for shape in ((), (0,), (12,), (3, 5), (41, 35), (2, 1, 3, 4), (2, 0, 3), (1, 1, 5)):
        for big_in in (False, True):
            for columns in (False, True):
                name = f"f64-{tested}"
                array = float_input(shape, ">f8" if big_in else "<f8", columns)
                pre = b"odd" if tested % 2 else b""
                src = check_raw(exe, root, name, array, tested % 3 + 1, len(pre), preceding=pre)
                dst = root / (name + "-converted.npy")
                output_order = "C" if columns else "F"
                run(exe, "f64", src, dst, len(pre), output_order, "little" if big_in else "big", 0)
                expected = np.array(array, dtype="<f8" if big_in else ">f8", order=output_order)
                restored = np.load(dst, allow_pickle=False)
                assert restored.shape == expected.shape
                assert restored.dtype == expected.dtype
                assert restored.tobytes() == expected.tobytes(), (name, shape, "float payload")
                if array.ndim > 1 and all(x > 1 for x in array.shape):
                    assert restored.flags.f_contiguous == (output_order == "F")
                tested += 1
    src = root / "file-source.npy"
    dst = root / "file-destination"
    original = float_input((2, 3, 4), ">f8", True)
    src.write_bytes(npy_bytes(original, 1))
    run(exe, "file", src, dst)
    actual = np.load(str(dst) + ".npy", allow_pickle=False)
    assert actual.dtype.str == "<f8" and actual.flags.c_contiguous
    assert actual.tobytes() == original.astype("<f8").tobytes()
    return tested + 1


def check_dtypes(exe, root):
    descriptors = [
        "|b1", "|u1", "|i1", "<i2", ">u2", "<u4", ">i4", "<u8", ">i8", "<f2", ">f4",
        ">c8", "<c16", "S9", "U3", "V0", "V13", "M8[2D]", ">m8[ns]",
        [("x", ">i2"), ("_pad", "V3"), ("basis", "<f8", (2, 3)), ("state", [("time", "M8[ns]"), ("name", "U5")])],
        np.dtype({"names": ["x", "y"], "formats": ["<i2", ">f4"], "offsets": [0, 8], "itemsize": 16}),
        [(("signal", "caf\u00e9 \\"), "<f4"), ("a'b", "<u4", (1,)), ("empty", "S0")],
        [("bi\u1ec3u \u0111\u1ed3", "<i8"), ("\u0394\U0001f4c8", "U7"), ("name", "S2")],
    ]
    if np.dtype(np.longdouble).itemsize > 8:
        descriptors += [np.dtype(np.longdouble), np.dtype(np.clongdouble)]
    for index, dtype in enumerate(descriptors):
        dtype = np.dtype(dtype)
        shape = (2, 3, 1)
        count = 6
        storage = bytes((i * 19) & 255 for i in range(count * dtype.itemsize))
        array = np.ndarray(shape, dtype=dtype, buffer=storage, order="F")
        version = 3 if dtype.names and any(not char.isascii() for name in dtype.names for char in name if ord(char) > 255) else 1
        check_raw(exe, root, f"dtype-{index}", array, version)
    wide_dtype = np.dtype([(f"wide_field_{i:05d}_block", "u1") for i in range(3500)])
    wide = np.zeros((1,), dtype=wide_dtype)
    assert payload_offset(npy_bytes(wide, 2)) > 65535
    long_path = check_raw(exe, root, "long-v2", wide, 2, max_header=200000)
    run(exe, "inspect", long_path, 0, 10000, valid=False)
    return len(descriptors) + 1


def literal_blob(body, *, version=1, data=b""):
    prefix = b"\x93NUMPY" + bytes([version, 0])
    return prefix + struct.pack("<H" if version == 1 else "<I", len(body)) + body + data


def check_errors(exe, root):
    complete = npy_bytes(np.ones(2), 1)
    object_field = "{'descr': [('safe','<f8'),('obj','|O')], 'fortran_order': False, 'shape': (2,), }\n"
    prefix = b"{'descr': '<f8', 'fortran_order': False, 'shape': "
    malformed = [
        b"",
        complete[:9],
        complete[:-1],
        complete[:6] + b"\x09" + complete[7:],
        literal_blob(object_field.encode()),
        literal_blob(prefix + b"(-1,), }\n"),
        literal_blob(prefix + b"(134217729,), }\n"),
        literal_blob(prefix + b"(2), }\n"),
        literal_blob(prefix + b"(2,), 'shape': (2,), }\n"),
        literal_blob(prefix + b"(2,), }"),
        literal_blob(prefix + b"(2,), } none\n"),
        literal_blob(b"{'descr': '<f8', 'fortran_order': 1, 'shape': (2,), }\n"),
        literal_blob(b"{'descr': [('bad\xc0\x80','|u1')], 'fortran_order': False, 'shape': (0,), }\n", version=3),
        literal_blob(b"{'descr': '" + b"<f" + b"9" * 40 + b"', 'fortran_order': False, 'shape': (0,), }\n"),
        literal_blob(b"{'descr': '>m8[0ns]', 'fortran_order': False, 'shape': (0,), }\n"),
    ]
    target = root / "forbidden.npy"
    for i, blob in enumerate(malformed):
        path = root / f"invalid-{i}.npy"
        path.write_bytes(blob)
        run(exe, "raw", path, target, 0, 10000, valid=False)
        assert not target.exists()
    path = root / "plain-int.npy"
    path.write_bytes(npy_bytes(np.array([1, 3], dtype="<i8"), 1))
    run(exe, "f64", path, target, 0, "C", "little", 1, valid=False)
    assert not target.exists()
    return len(malformed) + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", type=lambda p: Path(p).resolve())
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--view-driver", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    assert np.__version__ == "2.5.5", np.__version__
    with tempfile.TemporaryDirectory(prefix="darray-npy-") as directory:
        root = Path(directory)
        f64 = check_f64(args.driver, root)
        dtypes = check_dtypes(args.driver, root)
        malformed = check_errors(args.driver, root)
    print(f"NPY verified with NumPy {np.__version__}, {f64} float64, {dtypes} dtype and {malformed} invalid cases")
    short = run(args.driver, "memory", 0)
    long = run(args.driver, "memory", 1000)
    if args.view_driver:
        read_plan_short = run(args.view_driver, 0)
        read_plan_long = run(args.view_driver, 1000)
        assert "PASS direct NPY indexing" in read_plan_long.stdout
    if args.memory:
        def live(result):
            match = re.search(r"mem: alloc=\d+ free=\d+ live=(\d+)", result.stderr)
            assert match, result.stderr
            return int(match[1])
        assert live(short) == live(long), (short.stderr, long.stderr)
        print(f"Stable live allocations at {live(long)} after 1001 rounds")
        if args.view_driver:
            assert live(read_plan_short) == live(read_plan_long), (read_plan_short.stderr, read_plan_long.stderr)
            print(f"Stable read-plan allocations at {live(read_plan_long)} after 1001 rounds")


if __name__ == "__main__":
    main()
