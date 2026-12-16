# tigr_darray

Native float64 arrays for Tigr: broadcasting, linear solves, matrix products, byte histograms, strided views, stable sorting, insertion search, one-dimensional Fourier transforms and NumPy NPY interchange. It runs on the DaoMai runtime and has no dependency on Vision, DMIV, NumPy or Rust.

## Install

```
daomai install tigr_darray
```

Manual installation and version selection are described in [Install and build](darray/docs/install.md).

## Quick start

```tigr
from darray import ArrayF64, add_f64, array_f64, sum_f64

column: ArrayF64 = array_f64([2, 1], [10.0, 20.0])
row: ArrayF64 = array_f64([3], [1.0, 2.0, 3.0])
grid: ArrayF64 = add_f64(column, row)
print(int(sum_f64(grid)))    # 102
```

## Imports

| Import | Gives | Page |
|---|---|---|
| `darray` | dense arrays, broadcasting addition, sum | [Arrays](darray/docs/arrays.md) |
| `darray` | matrices, stacked matrix products | [Matrices](darray/docs/matrices.md) |
| `darray` | byte histograms | [Histograms](darray/docs/histograms.md) |
| `darray.reduce`, `darray.reduce_view` | axis reductions, masks, reusable plan and output | [Reductions](darray/docs/reductions.md) |
| `darray.view` | strided views over float64 storage | [Views](darray/docs/views.md) |
| `darray.order` | stable sort, argsort, searchsorted | [Sorting and search](darray/docs/sorting.md) |
| `darray.fft` | complex and real Fourier transforms | [Fourier transforms](darray/docs/fft.md) |
| `darray.npy`, `darray.npy_view` | packed NPY interchange, float64 I/O and direct indexing | [NumPy NPY files](darray/docs/npy.md) |
| `darray.linalg` | square solves, inverses, determinants, reusable LU factors | [Linear algebra](darray/docs/linalg.md) |

Full index: [darray/docs/README.md](darray/docs/README.md). Licence: [MIT](darray/LICENSE-MIT) or [Apache-2.0](darray/LICENSE-APACHE), at your option.
