# Strided float64 views

The `darray.view` submodule provides views that retain their backing lists. A change to an element is visible through every writable view that selects it. A view retains the original list when its owner replaces the `values` field or leaves scope. Resizing that list makes view access raise `ValueError` while its length differs from the length at construction.

```tigr
from darray import ArrayF64, array_f64
from darray.view import ArrayViewF64, view_f64, slice_axis_f64

shape: list[int] = [2, 3]
values: list[float] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
owner: ArrayF64 = array_f64(shape, values)
source: ArrayViewF64 = view_f64(owner)
reverse: ArrayViewF64 = slice_axis_f64(source, 1, step=-1, omit_start=True, omit_stop=True)
index: list[int] = [0, 0]
reverse.set(index, 9.0)
print(int(owner.values[2]))    # 9
```

Build without `--strict`: view consumers use DaoMai's shared ownership mode.

```
daomai build main.tg --release -o main
```

## Creating and reading

- `view_f64(source)` creates a writable view of a dense `ArrayF64`.
- `ArrayViewF64(values, shape, strides, offset=0, writable=True)` builds a view from an explicit signed layout. Offsets and strides count float64 elements. Construction copies the metadata and checks every reachable address. Empty views use offset zero. Negative strides are supported.
- `at(indices)` and `set(indices, value)` access a single element. Use one coordinate per axis; negative indices count from the end.
- `shape()` and `strides()` return independent metadata copies.
- `size()` and `writable()` report the logical size and write access.

## Deriving views

- `slice_axis_f64(source, axis, start=0, stop=134217728, step=1, omit_start=False, omit_stop=False)` selects a half-open range. Explicit bounds use Python's clipping and negative-index rules. The omit flags select the defaults for the sign of the step. A zero step raises `ValueError`. Sliced axes of length zero or one use stride zero.
- `index_axis_f64(source, axis, index)` selects one coordinate and removes its axis.
- `expand_dims_view_f64(source, axis)` inserts a singleton axis.
- `transpose_view_f64(source, axes)` takes a full axis permutation.
- `broadcast_view_f64(source, shape)` expands compatible singleton and missing leading axes using zero strides. It returns a read-only view.

`index_axis_f64`, `expand_dims_view_f64` and `transpose_view_f64` accept negative axes.

## Copying

- `copy_view_f64(source)` returns a dense, independent row-major [array](arrays.md).
- `copy_view_f64_into(source, destination)` checks the destination shape and writes to existing storage. Contiguous copies use an overlap-safe bulk move. Strided copies take a snapshot when equal backing lengths permit source and destination aliasing.
