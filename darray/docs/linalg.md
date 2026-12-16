# Dense linear algebra

Import these functions from `darray.linalg`. They use the row-major binary64
`ArrayF64` type from `darray`.

```tigr
from darray import ArrayF64, array_f64
from darray.linalg import solve_f64

a: ArrayF64 = array_f64([2, 2], [0.0, 3.0, 2.0, 1.0])
b: ArrayF64 = array_f64([2], [9.0, 13.0])
x: ArrayF64 = solve_f64(a, b)
print(x.values[0], x.values[1])  # 5.0 3.0
```

## Solve

`solve_f64(a, b)` solves `a @ x = b`. The last two axes of `a` must have
the same length `n`. A one-dimensional `b` of shape `[n]` gives one
solution vector for each matrix in `a`. For every other RHS, its last two
axes have shape `[n, columns]`. The earlier axes of `a` and `b`
broadcast by their trailing dimensions. The result has the broadcast batch
shape followed by the vector or matrix core dimensions.

`solve_f64_into(a, b, result, work)` takes a `LinalgWorkspaceF64` and a
destination with the exact result shape. It reuses LU, pivot, index and
staging buffers. It accepts the same array as an input and destination. A
validation failure or a zero pivot in any matrix raises `ValueError` before
changing the destination. Empty batches return empty results. A matrix still
factors if the RHS has zero columns.

`lu_factor_f64(a)` returns an owned `LuFactorF64` for one two-dimensional
square matrix. The result records `size` and `singular`. Use
`lu_solve_f64(factor, b)` or `lu_solve_f64_into(factor, b, result)` when the
same coefficient matrix serves many RHS batches. Changes to the original
matrix cannot change the factorization. One workspace is needed per
concurrent call that uses `solve_f64_into`.

## Inverse and determinant

| Function | Result |
| --- | --- |
| `inv_f64(a)` | An independently owned inverse for each input matrix with the same shape |
| `det_f64(a)` | One determinant per matrix with the final two axes removed |
| `slogdet_f64(a)` | A `SlogdetF64` with batch-shaped `sign` and `logabsdet` arrays |

For one matrix the determinant is an array with scalar shape `[]`. A zero
pivot raises `ValueError` during inversion. The determinant of a singular
matrix is zero, with sign zero and log magnitude negative infinity. The
determinant of an empty square matrix is one, with sign one and log magnitude
zero. The direct determinant scales the product by powers of two to avoid
intermediate overflow and underflow.

The solver uses partial row pivoting. Small matrices use contiguous row
updates. Larger matrices pack the strict lower triangle by rows and the
upper triangle by columns for contiguous dot products. The numerical tests
compare the float64 results to NumPy, with explicit limiting tests for
subnormal pivots whose reciprocals overflow. In those cases the solver uses
division. Near-singular matrices can lose accuracy, and extreme IEEE
values can differ from a BLAS implementation's rounding or overflow behavior.

[NumPy 2.5 solve reference](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.solve.html) ·
[NumPy 2.5 determinant reference](https://numpy.org/doc/2.5/reference/generated/numpy.linalg.slogdet.html)
