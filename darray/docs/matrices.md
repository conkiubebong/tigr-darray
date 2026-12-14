# Matrices

## Two-dimensional matrices

```tigr
from darray import MatrixF64, dot_f64, matmul_f64, matrix_f64, transpose_f64

a: MatrixF64 = matrix_f64(2, 3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
b: MatrixF64 = transpose_f64(a)
c: MatrixF64 = matmul_f64(a, b)
print(int(c.at(1, 1)))    # 77
x: list[float] = [1.0, 2.0]
y: list[float] = [3.0, 4.0]
print(int(dot_f64(x, y)))    # 11
```

- `MatrixF64(rows, cols)` owns a contiguous row-major float64 matrix.
- `matrix_f64(rows, cols, values)` copies an existing row-major buffer.
- `at(row, col)` reads one element using zero-based coordinates.
- `matmul_f64(left, right)` returns an independently owned matrix product.
- `transpose_f64(source)` returns an independently owned transpose.
- `dot_f64(left, right)` accepts two float64 lists of equal length.

## Vectors, matrices and stacks

These functions take [`ArrayF64`](arrays.md) inputs.

```tigr
from darray import ArrayF64, MatmulWorkspaceF64, array_f64, matmul_array_f64, matmul_array_f64_into

matrix: ArrayF64 = array_f64([2, 2], [1.0, 2.0, 3.0, 4.0])
vector: ArrayF64 = array_f64([2], [1.0, 1.0])
product: ArrayF64 = matmul_array_f64(matrix, vector)
print(int(product.values[1]))    # 7

work: MatmulWorkspaceF64 = MatmulWorkspaceF64()
matmul_array_f64_into(matrix, matrix, matrix, work)
print(int(matrix.values[0]))    # 7
```

`matmul_array_f64(left, right)` multiplies dense float64 vectors, matrices and stacks using row-major storage.

- The final two axes are matrix axes, and leading axes broadcast from the right.
- A left vector acts as a row and a right vector acts as a column. The introduced axes are removed from the result.
- Two vectors produce a scalar array with shape `[]`.
- A zero inner extent produces positive zeros.
- Scalar input, incompatible dimensions and invalid input storage raise `ValueError`.

`matmul_array_f64_into(left, right, result, work)` requires the exact output shape and supports input aliases. `MatmulWorkspaceF64()` retains the output staging buffer, batch indices and a right panel of up to 32 KiB. Reuse a workspace sequentially, and give overlapping calls separate workspaces. Output values retain the matrix kernel's increasing inner-axis order.
