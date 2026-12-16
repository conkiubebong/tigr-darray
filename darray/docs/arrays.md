# Arrays

```tigr
from darray import ArrayF64, add_f64, add_f64_into, array_f64, sum_f64

column: ArrayF64 = array_f64([2, 1], [10.0, 20.0])
row: ArrayF64 = array_f64([3], [1.0, 2.0, 3.0])
grid: ArrayF64 = add_f64(column, row)
print(int(sum_f64(grid)))    # 102

shape: list[int] = [2, 3]
out: ArrayF64 = ArrayF64(shape)
add_f64_into(column, row, out)
print(int(out.values[5]))    # 23
```

## Storage

`ArrayF64(shape)` owns a zero-filled contiguous float64 buffer. The public `shape` contains the extents, and `values` contains row-major values.

- Each dimension ranges from 0 to 134217728.
- The rank limit is 64.
- A nonempty array may hold at most 134217728 elements.
- The shape `[]` is scalar storage with one element.
- A shape containing zero has empty storage.

`array_f64(shape, values)` copies both input lists. Put new numeric values into `values` without changing the shape or element count.

## Addition

`add_f64(left, right)` validates both inputs and produces an independently owned array. Dimensions are compared from the trailing axis. Extents match when they are equal or one of them is 1. Missing leading dimensions act as 1. Invalid shapes and mismatched storage raise `ValueError`.

`add_f64_into(left, right, result)` writes into a preallocated array with the exact broadcast result shape. The output may be an input when its shape already matches the result. Shape and storage errors are checked before any value is written.

## Joining and stacking

```tigr
from darray import ArrayF64, array_f64, concatenate_f64, stack_f64_into

shape: list[int] = [2]
a_values: list[float] = [1.0, 2.0]
b_values: list[float] = [3.0, 4.0]
a: ArrayF64 = array_f64(shape, a_values)
b: ArrayF64 = array_f64(shape, b_values)
parts: list[ArrayF64] = [a, b]
joined: ArrayF64 = concatenate_f64(parts)  # [1, 2, 3, 4]
matrix_shape: list[int] = [2, 2]
matrix: ArrayF64 = ArrayF64(matrix_shape)
stack_f64_into(parts, matrix, -1)  # [[1, 3], [2, 4]]
```

`concatenate_f64(sources, axis=0)` joins dense float64 arrays of equal rank along an existing axis. All other extents must match. `stack_f64(sources, axis=0)` takes equal shapes and inserts an axis of length `len(sources)`. Both functions accept negative axes. Stacking also accepts scalar inputs.

`concatenate_flat_f64(sources)` joins the inputs' row-major elements into a vector, corresponding to NumPy's `axis=None`. The inputs can have different ranks, including scalars. Each function accepts zero-length dimensions and requires at least one source.

The `_into` variants use an existing destination with the exact result shape. They validate every source and the destination before writing. Newly allocated results own their shape and values. The joins copy float64 bit patterns and accept dense `ArrayF64` inputs.

## Sum

`sum_f64(source)` returns a float64 sum over all axes. An empty array sums to zero. Floating-point rounding follows the reduction order (four interleaved accumulators).
