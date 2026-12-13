# Tigr DArray module map

| Source | Responsibility |
| --- | --- |
| `darray/__init__.tg` | Public entry point |
| `darray/view.tg` | Public shared float64 views, indexing, broadcasting and dense copies |
| `darray/fft.tg` | Public one-dimensional complex and real transforms, plans and workspaces |
| `darray/_fft_kernel.tg` | Twiddle and chirp generation, radix-2/radix-4 butterflies and convolution passes |
| `darray/_fft_mixed.tg` | Mixed-base indexing and radix-2, radix-3, radix-5 and radix-7 transforms |
| `darray/order.tg` | Public dense float64 sort, integer permutations, and insertion indices |
| `darray/_order_kernel.tg` | Float64 key order, stable radix and short-lane permutations, scratch reuse |
| `darray/_search_kernel.tg` | Direct float64 insertion search, interleaved probes and ordered traversals |
| `darray/_dense.tg` | Owned float64 dense arrays, shape validation, broadcasting and sum |
| `darray/_matrix.tg` | Packed float64 matrices, shared multiplication, transpose and dot product |
| `darray/_matmul.tg` | Vector promotion, stacked matrix broadcasting, exact-shape output and reusable workspace |
| `darray/_histogram.tg` | Exact strided byte histograms and rank queries |
| `tests/` | Independent consumers and numerical conformance |

The library uses the Tigr runtime. Its package has no external Tigr dependencies.
The matrix and histogram implementations originated in
[Tigr-DaoMaiVison](https://github.com/conkiubebong/tigr-dvision/tree/b43bb0b63b7ac779ea09e4339a19f3b4e84a2ff7a/vision/array).
