# Float64 reductions

Use `darray.reduce` for dense arrays. Pass `"sum"`, `"prod"`, `"mean"`, `"min"` or `"max"` as the operation. `reduce_f64` takes a list of axes and uses the same axis selection rules as a NumPy tuple. Negative axes count from the end. Repeated and out-of-range axes raise `ValueError`. An empty list selects no axes. `reduce_all_f64` selects every axis and produces a scalar unless `keepdims` is true.

```tigr
from darray import ArrayF64, array_f64
from darray.reduce import reduce_f64

shape: list[int] = [2, 3]
values: list[float] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
grid: ArrayF64 = array_f64(shape, values)
row_axis: list[int] = [-1]
means: ArrayF64 = reduce_f64(grid, "mean", row_axis, keepdims=True)
print(means.shape[0], means.shape[1])  # 2 1
print(means.values[0], means.values[1])  # 2.0 5.0
```

When `keepdims` is true, every reduced extent is replaced by one. Otherwise those axes are removed. `ReductionMask(shape, values)` takes a row-major `bytearray` with one byte per element. Zero excludes an element and a nonzero byte includes it. The mask broadcasts against the input by trailing axes. The constructor copies the shape and retains the mask values. Pass it with `where=mask`.

Empty or fully masked sums and products return their identities, zero and one respectively. A masked mean divides by the number of included samples and returns NaN if that number is zero. Min and max take an explicit initial value for a masked reduction or an empty reduced axis. Set `use_initial=True` to include `initial` in a sum, product, minimum or maximum. Mean takes no initial value. Included NaNs propagate. Floating-point sums can round differently from NumPy because contiguous lanes use a balanced reduction with four partial sums per block.

When both signs of zero share an extremum, the default keeps the sign of the last tied element in the logical traversal. Pass `ieee_zero=True` to a reduction plan or a direct reduction to choose negative zero for `min` and positive zero for `max`, matching NumPy's AArch64 extrema. The option has no effect on other operations.

Dense unmasked column sums and means accumulate several adjacent columns through DaoMai's binary64 span operation. The operation retains the order of additions within each column, including any initial value.

Unmasked sums and means over contiguous float64 spans use DaoMai's four-lane summation within each leaf of the pairwise tree. The leaf cutoff, pairwise split points and trailing additions retain their existing rounding order.

## Reuse a plan and workspace

`ReductionPlanF64(shape, axes, keepdims=False, ieee_zero=False)` snapshots the input and output shapes. Call `plan.output_shape()` to allocate a compatible `ArrayF64`, then pass it and a `ReductionWorkspaceF64` to `plan.apply_into(source, output, work, operation)`. Keep a separate workspace per concurrent call. Once warmed up for the shape, a sequential call reuses its coordinates, mask strides and result staging. Staging keeps reads intact when the output overlaps the input. `plan.apply(source, operation)` allocates a result when reuse is unnecessary.

## Reduce a strided view

Import `reduce_view_f64`, `reduce_all_view_f64` or `reduce_view_f64_into` from `darray.reduce_view`. The view's logical values are read in place, including negative strides and broadcast axes. For repeated calls, use `reduce_view_f64_into(source, plan, output, work, operation)`. Compile these consumers in shared ownership mode as described in [Views](views.md). The dense `darray.reduce` import also supports strict ownership builds.
