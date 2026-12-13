# Tigr DArray

`tigr-darray` provides native Tigr numerical arrays, matrix operations, byte
statistics, sorting and Fourier transforms. Its public import is `darray`. The package uses the DaoMai
runtime and has no dependency on Vision, DMIV, NumPy or Rust.

On Windows x64 and Linux x64, install from a project directory with
`daomai install tigr-darray`. To install a particular version, use
`daomai install tigr-darray-0.1.0`. For manual installation, extract the
source ZIP into the project's `modules/` directory so it contains
`modules/darray/__init__.tg`. You can also pass a source checkout to DaoMai
with `--path`.

Save this example as `main.tg`.

```python
from darray import ArrayF64, add_f64, array_f64, sum_f64

column: ArrayF64 = array_f64([2, 1], [10.0, 20.0])
row: ArrayF64 = array_f64([3], [1.0, 2.0, 3.0])
grid: ArrayF64 = add_f64(column, row)
print(int(sum_f64(grid)))
```

Run `daomai build main.tg --strict --release -o main` and launch the binary. On
Windows use `-o main.exe`. For a portable DaoMai, add `--path` with the
directory containing the executable and its bundled `rt/`. The output is
`102`.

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
- `matmul_array_f64(left, right)` multiplies dense float64 vectors, matrices
  and stacks using row-major storage. The final two axes are matrix axes and
  leading axes broadcast from the right. A left vector acts as a row, and a
  right vector acts as a column. The introduced axes are removed from the
  result. Two vectors produce a scalar array with shape `[]`. A zero inner
  extent produces positive zeros. Scalar input, incompatible dimensions and
  invalid input storage raise `ValueError`.
- `matmul_array_f64_into(left, right, result, work)` requires the exact output
  shape and supports input aliases. `MatmulWorkspaceF64()` retains the output
  staging buffer, batch indices and a right panel of up to 32 KiB. Reuse a
  workspace sequentially and give overlapping calls separate workspaces.
  Output values retain the matrix kernel's increasing inner-axis order.
- `histogram_u8(data, width, height, stride)` returns 256 integer counts for
  a strided two-dimensional byte array. The input must contain every padded
  row. Counts exclude padding. `histogram_rank_u8(counts, rank)` selects the
  value at the zero-based rank of the histogram's sorted samples.

## Stable float64 sorting and insertion indices

```python
from darray import ArrayF64, array_f64
from darray.order import ArrayI64, argsort_f64, searchsorted_scalar_f64

shape: list[int] = [4]
values: list[float] = [4.0, 1.0, 1.0, 9.0]
source: ArrayF64 = array_f64(shape, values)
sorter: ArrayI64 = argsort_f64(source)
print(searchsorted_scalar_f64(source, 1.0, "right", sorter))
```

The example prints `2`. Sorting defaults to ascending float64 order. Set
`descending=True` to reverse numeric order. NaNs come last in both
directions. NaNs compare equally to one another and the two zero signs
compare equally. Stable sort preserves their relative order and original bits.

- `sort_f64(source, axis=-1, flatten=False, descending=False)` returns an owned array.
  A negative axis counts from the end. Set `flatten=True` to return a
  one-dimensional row-major sort with no axis selection.
- `ArrayI64(shape)` owns row-major signed 64-bit values and a copied shape.
  `argsort_f64(source, axis=-1, flatten=False, descending=False)` returns axis-relative
  indices in an `ArrayI64`. For scalar input, axis `0` or `-1` produces
  a length-one index array. Scalar value sorting requires `flatten=True`.
- `SortWorkspaceF64()` retains scratch buffers for calls on the same worker.
  `sort_f64_into(source, destination, work, axis=-1, flatten=False, descending=False)` requires
  an exact output shape and permits aliasing.
  `sort_f64_inplace(source, work, axis=-1, descending=False)` sorts within
  the array's existing shape.
  `argsort_f64_into(source, destination, work, axis=-1, flatten=False, descending=False)`
  accepts an exact-shape `ArrayI64` destination. A workspace supports sequential use.
- `searchsorted_f64(source, query, side="left", sorter=None)` returns
  insertion points with the same shape as the float64 query. Use `"left"` for
  insertion before equal keys or `"right"` for insertion after them.
  The one-dimensional source must be ascending or have an `ArrayI64`
  permutation that sorts it. Output indices refer to the sorted order.
  `searchsorted_f64_into(source, query, destination, side="left", sorter=None)`
  writes into an `ArrayI64` with the exact query shape. Direct search reuses the
  output without allocating scratch storage. Indirect search stages the
  indices so the destination may share the sorter's storage and an invalid
  sorter index leaves the destination intact.
  `searchsorted_scalar_f64(source, value, side="left", sorter=None)`
  accepts a scalar and returns an integer. Search checks sorter shape and
  the bounds of indices it reads. Sortedness and permutation validity
  are caller preconditions.

## Strided float64 views

The `darray.view` submodule provides views that retain their backing lists.
Changes to an element are visible through every writable view that selects it.
A view retains the original list when its owner replaces the `values` field
or leaves scope. Resizing that list makes view access raise `ValueError` while
its length differs from the length at construction.

```python
from darray import ArrayF64, array_f64
from darray.view import ArrayViewF64, view_f64, slice_axis_f64

shape: list[int] = [2, 3]
values: list[float] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
owner: ArrayF64 = array_f64(shape, values)
source: ArrayViewF64 = view_f64(owner)
reverse: ArrayViewF64 = slice_axis_f64(source, 1, step=-1, omit_start=True, omit_stop=True)
index: list[int] = [0, 0]
reverse.set(index, 9.0)
print(int(owner.values[2]))
```

Build this example with `daomai build main.tg --release -o main`. Its output
is `9`. View consumers use DaoMai's shared ownership mode. The independent
`darray` entry can be compiled in strict ownership mode.

- `ArrayViewF64(values, shape, strides, offset=0, writable=True)` builds a
  view from an explicit signed layout. Offsets and strides count float64
  elements. Construction copies the metadata and checks every reachable
  address. Empty views use offset zero. Negative strides are supported.
- `at(indices)` and `set(indices, value)` access a single element. Use
  one coordinate per axis and negative indices to count from the end.
  `shape()` and `strides()` return independent metadata copies.
  `size()` and `writable()` report the view's logical size and write access.
- `slice_axis_f64(source, axis, start=0, stop=134217728, step=1, omit_start=False,
  omit_stop=False)` selects a half-open range. Explicit bounds use Python's
  clipping and negative-index rules. The omit flags select the defaults
  for the sign of the step. A zero step raises `ValueError`. Sliced axes of
  length zero or one use stride zero.
- `index_axis_f64(source, axis, index)` selects one coordinate and removes
  its axis. `expand_dims_view_f64(source, axis)` inserts a singleton axis.
  `transpose_view_f64(source, axes)` accepts a full axis permutation.
  All three accept negative axes.
- `broadcast_view_f64(source, shape)` expands compatible singleton and
  missing leading axes using zero strides. It returns a read-only view.
- `copy_view_f64(source)` returns a dense, independent row-major array.
  `copy_view_f64_into(source, destination)` checks the destination shape
  and writes to existing storage. Contiguous copies use an overlap-safe
  bulk move. Strided copies take a snapshot when equal backing lengths
  permit source and destination aliasing.

## Fourier transforms

Import the optional one-dimensional FFT from `darray.fft`. Complex values
are interleaved float64 pairs in `[real, imag, ...]` order. Plans work for
lengths 1–1,048,576. Powers of two use radix-2 stages with a fused radix-4
butterfly. Other lengths use Bluestein convolution with cached chirps and
a radix-2 transform of a zero-padded power of two.

```python
from darray.fft import FftPlanF64, FftWorkspaceF64

samples: list[float] = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]
plan: FftPlanF64 = FftPlanF64(4)
work: FftWorkspaceF64 = FftWorkspaceF64(plan.length())
out: list[float] = []
out.resize(8)
plan.execute_into(samples, out, work)
print(int(out[0]))
```

- `fft_f64(samples, n=-1, norm="backward")` returns the complex spectrum in
  NumPy frequency order. `ifft_f64` returns ordered time-domain pairs.
  `n=-1` infers the input length. An explicit length takes the first samples
  and zero-pads as needed.
- `rfft_f64(samples, n=-1, norm="backward")` takes plain real samples and
  returns `n // 2 + 1` nonnegative-frequency pairs. `irfft_f64` accepts
  those pairs and returns real samples. Its inferred length is even and
  equals twice the input bin count minus two. Pass the original length
  explicitly to invert an odd-length transform.
- `FftPlanF64(n)` caches coefficients. `length()` reports the configured
  length. `FftWorkspaceF64(n)` owns scratch storage. Reuse both with
  `plan.execute_into(samples, out, work, inverse=False, norm="backward")`.
  The output must hold exactly `2 * n` floats. The same list can be both
  input and output. Use distinct scratch buffers for concurrent calls.
- `"backward"` scales the inverse by `1/n`. `"forward"` scales the
  forward transform by `1/n`. `"ortho"` scales both by `1/sqrt(n)`.
  Invalid lengths, unpaired complex input, unknown normalization and
  mismatched buffer sizes raise `ValueError`.

The entry points operate on lists along one axis. Lengths of at least 12
with factors drawn from 2, 3, 5 and 7 use a mixed-radix transform when
the length is not a power of two. Powers of two use the radix-2/radix-4
kernel. The remaining lengths use Bluestein convolution. Real transforms
use the complex kernel with Hermitian symmetry.
[NumPy DFT definitions](https://numpy.org/doc/2.3/reference/routines.fft.html)

## Tests

Compile the consumer drivers using `daomai build tests/array_driver.tg --path .
--strict --release -o array-driver` and the same flags for
`tests/matrix_driver.tg`. Add the executable suffix for the host. Run
`python tests/check_array.py ./array-driver` and
`python tests/check_matrix.py ./matrix-driver` with NumPy installed.
These tests use NumPy as an independent oracle. To check views, build
`tests/view_driver.tg` with `--path . --release -o view-driver` and run
`python tests/check_view.py ./view-driver`.

Build `tests/fft_driver.tg` with `--path . --release --strict` and run
`python tests/check_fft.py ./fft-driver` with NumPy 2.3.5. On Windows,
build a second FFT driver with `--mem-stats --mem-debug` and pass it via
`--mem-driver` to verify workspace reuse.

This source is available under [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE), at your option.
