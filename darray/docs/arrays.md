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

## Sum

`sum_f64(source)` returns a float64 sum over all axes. An empty array sums to zero. Floating-point rounding follows the reduction order (four interleaved accumulators).
