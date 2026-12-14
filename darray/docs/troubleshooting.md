# Troubleshooting

## `ValueError`

| Where | Cause |
|---|---|
| [Arrays](arrays.md) | dimension or element limit exceeded, rank above 64, `values` length not matching the shape, shapes that do not broadcast, wrong output shape |
| [Matrices](matrices.md) | dimensions that do not multiply, scalar input, incompatible batch axes, wrong output shape, `at` outside the matrix |
| [Views](views.md) | layout reaching outside storage, backing list resized, write to a read-only view, zero slice step, bad axis |
| [Sorting and search](sorting.md) | axis out of range, wrong output shape, source not one-dimensional in a search, `side` other than `left` or `right`, sorter index out of range |
| [Fourier transforms](fft.md) | length outside 1 to 1048576, odd-sized complex input, unknown `norm`, wrong output or workspace size |
| [Histograms](histograms.md) | `stride` below `width`, data shorter than the padded rows, bad rank |

## `IndexError`

Views raise `IndexError` when an element index is out of range or has the wrong number of coordinates.

## A program using views does not build with `--strict`

View consumers use shared ownership mode. Build them without `--strict`. See [Install and build](install.md).
