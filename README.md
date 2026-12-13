# Tigr DArray

`tigr-darray` provides native Tigr numerical arrays, matrix operations and byte
statistics. Its public import is `darray`. The package uses the DaoMai
runtime and has no dependency on Vision, DMIV, NumPy or Rust.

Place the `darray/` directory under your project's `modules/` directory or
pass the checkout to DaoMai with `--path`. Save this as `main.tg`.

```python
from darray import ArrayF64, add_f64, array_f64, sum_f64

column: ArrayF64 = array_f64([2, 1], [10.0, 20.0])
row: ArrayF64 = array_f64([3], [1.0, 2.0, 3.0])
grid: ArrayF64 = add_f64(column, row)
print(int(sum_f64(grid)))
```

Run `daomai build main.tg --strict --release -o main` and launch the binary. On
Windows use `-o main.exe`. The output is `102`.

## Public API

- `ArrayF64(shape)` owns a zero-filled contiguous float64 buffer. The public
  `shape` contains the extents, and `values` contains row-major values.
  Dimensions range from zero to 134217728. The rank limit is 64, and a
  nonempty array may hold at most 134217728 elements. The shape `[]` is scalar
  storage with one element. A shape containing zero has empty storage.
- `array_f64(shape, values)` copies both input lists. Put new numeric values
  into `values` without changing the shape or element count.
- `add_f64(left, right)` validates both inputs and produces an independently
  owned array. Dimensions are compared from the trailing axis. Extents match
  when they are equal or one is 1. Missing leading dimensions act as 1.
  Invalid shapes and mismatched storage raise `ValueError`.
- `add_f64_into(left, right, result)` writes into a preallocated array with
  the exact broadcast result shape. The output may be an input when its
  shape already matches the result. Shape and storage errors are checked
  before writing any values.
- `sum_f64(source)` returns a float64 sum over all axes. An empty array sums
  to zero. Floating-point rounding follows the reduction order.
- `MatrixF64(rows, cols)` owns a contiguous row-major float64 matrix.
  `matrix_f64(rows, cols, values)` copies an existing row-major buffer.
  `at(row, col)` reads one element using zero-based coordinates.
- `matmul_f64(left, right)` returns an independently owned matrix product.
  `transpose_f64(source)` returns an independently owned transpose.
  `dot_f64(left, right)` accepts two float64 lists of equal length.
- `histogram_u8(data, width, height, stride)` returns 256 integer counts for
  a strided two-dimensional byte array. The input must contain every padded
  row. Counts exclude padding. `histogram_rank_u8(counts, rank)` selects the
  value at the zero-based rank of the histogram's sorted samples.

## Tests

Compile the consumer drivers using `daomai build tests/array_driver.tg --path .
--strict --release -o array-driver` and the same flags for
`tests/matrix_driver.tg`. Add the executable suffix for the host. Run
`python tests/check_array.py ./array-driver` and
`python tests/check_matrix.py ./matrix-driver` with NumPy installed.
These tests use NumPy as an independent oracle.

This source is available under [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option.
