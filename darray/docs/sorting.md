# Stable float64 sorting and insertion indices

```tigr
from darray import ArrayF64, array_f64
from darray.order import ArrayI64, argsort_f64, searchsorted_scalar_f64

shape: list[int] = [4]
values: list[float] = [4.0, 1.0, 1.0, 9.0]
source: ArrayF64 = array_f64(shape, values)
sorter: ArrayI64 = argsort_f64(source)
print(searchsorted_scalar_f64(source, 1.0, "right", sorter))    # 2
```

## Order

Sorting defaults to ascending float64 order. Set `descending=True` to reverse numeric order. NaNs come last in both directions. NaNs compare equal to one another, and the two zero signs compare equal. The sort is stable, so equal values keep their relative order and original bits.

## Sorting

- `sort_f64(source, axis=-1, flatten=False, descending=False)` returns an owned array. A negative axis counts from the end. `flatten=True` returns a one-dimensional row-major sort with no axis selection.
- `ArrayI64(shape)` owns row-major signed 64-bit values and a copied shape.
- `argsort_f64(source, axis=-1, flatten=False, descending=False)` returns axis-relative indices in an `ArrayI64`. For scalar input, axis `0` or `-1` produces a length-one index array. Sorting the value of a scalar requires `flatten=True`.

## Reusing storage

- `SortWorkspaceF64()` retains scratch buffers for calls on the same worker. A workspace supports sequential use.
- `sort_f64_into(source, destination, work, axis=-1, flatten=False, descending=False)` requires an exact output shape and permits aliasing.
- `sort_f64_inplace(source, work, axis=-1, descending=False)` sorts within the array's existing shape.
- `argsort_f64_into(source, destination, work, axis=-1, flatten=False, descending=False)` takes an exact-shape `ArrayI64` destination.

`SortWorkspaceF64` is imported from `darray.order`, like the functions.

## Insertion indices

- `searchsorted_f64(source, query, side="left", sorter=None)` returns insertion points with the same shape as the float64 query. `"left"` inserts before equal keys and `"right"` after them. The one-dimensional source must be ascending, or come with an `ArrayI64` permutation that sorts it. Output indices refer to the sorted order.
- `searchsorted_f64_into(source, query, destination, side="left", sorter=None)` writes into an `ArrayI64` with the exact query shape. Direct search reuses the output without allocating scratch storage. Indirect search stages the indices, so the destination may share the sorter's storage and an invalid sorter index leaves the destination intact.
- `searchsorted_scalar_f64(source, value, side="left", sorter=None)` takes a scalar and returns an integer.

Search checks the sorter shape and the bounds of the indices it reads. Sortedness and permutation validity are preconditions that the caller must meet.
