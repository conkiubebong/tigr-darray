# Tigr DArray module map

Paths are relative to this folder.

| Source | Responsibility |
| --- | --- |
| `__init__.tg` | Public entry point |
| `view.tg` | Public shared float64 views, indexing, broadcasting and dense copies |
| `reduce.tg` | Public dense float64 axis reductions, masks, plans and workspaces |
| `reduce_view.tg` | Public reductions directly on strided float64 views |
| `_reduce_kernel.tg` | Contiguous, column-tiled and general strided reduction loops |
| `fft.tg` | Public one-dimensional complex and real transforms, plans and workspaces |
| `_fft_kernel.tg` | Twiddle and chirp generation, radix-2/radix-4 butterflies and convolution passes |
| `_fft_mixed.tg` | Mixed-base indexing and radix-2, radix-3, radix-5 and radix-7 transforms |
| `order.tg` | Public dense float64 sort, integer permutations, and insertion indices |
| `_order_kernel.tg` | Float64 key order, stable radix and short-lane permutations, scratch reuse |
| `_search_kernel.tg` | Direct float64 insertion search, interleaved probes and ordered traversals |
| `npy.tg`, `npy_view.tg` | Public NPY interchange and reusable float64 indexing metadata |
| `_npy_buffer.tg`, `_npy_parse.tg`, `_npy_format.tg`, `_npy_f64.tg` | Packed storage, bounded NPY literals, header and payload handling, and native float64 conversion |
| `_dense.tg` | Owned float64 dense arrays, shape validation, broadcasting and sum |
| `_join.tg` | Dense concatenation, flattening and stacking with reusable output |
| `_matrix.tg` | Packed float64 matrices, shared multiplication, transpose and dot product |
| `_matmul.tg` | Vector promotion, stacked matrix broadcasting, exact-shape output and reusable workspace |
| `linalg.tg` | Public batched solve, inverse, determinants and reusable LU factors |
| `_lu.tg`, `_lu_packed.tg` | Partial pivoting and triangular solves for dense or packed factors |
| `_det.tg` | Scaled diagonal products and portable logarithms |
| `_histogram.tg` | Exact strided byte histograms and rank queries |
| `docs/` | User documentation |
| `../tests/` | Independent consumers and numerical conformance (not in the release ZIP) |

The library uses the Tigr runtime. Its package has no external Tigr dependencies.
The matrix and histogram implementations originated in
[Tigr-DaoMaiVison](https://github.com/conkiubebong/tigr_dvision/tree/b43bb0b63b7ac779ea09e4339a19f3b4e84a2ff7a/vision/array).
