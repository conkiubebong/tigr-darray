# Testing

The checks live in `tests/` in the source repository (not in the release ZIP). They use NumPy as an independent oracle. The CI workflow installs NumPy 2.5.5.

Each check has a consumer driver to compile first, then a Python script that runs it. Add the executable suffix for the host.

| Driver | Build flags | Run |
|---|---|---|
| `tests/npy_driver.tg`, `tests/npy_view_driver.tg` | `--path . --strict --release` | `python tests/check_npy.py ./npy-driver --view-driver ./npy-view-driver` |
| `tests/array_driver.tg` | `--path . --strict --release` | `python tests/check_array.py ./array-driver` |
| `tests/matrix_driver.tg` | `--path . --strict --release` | `python tests/check_matrix.py ./matrix-driver` |
| `tests/matmul_driver.tg` | `--path . --strict --release` | `python tests/check_matmul.py ./matmul-driver` |
| `tests/order_driver.tg` | `--path . --strict --release` | `python tests/check_order.py ./order-driver` |
| `tests/fft_driver.tg` | `--path . --strict --release` | `python tests/check_fft.py ./fft-driver` |
| `tests/view_driver.tg` | `--path . --release` | `python tests/check_view.py ./view-driver` |
| `tests/reduce_driver.tg` | `--path . --strict --release` | `python tests/check_reduce.py ./reduce-driver` |
| `tests/reduce_view_driver.tg` | `--path . --release` | `./reduce-view-driver` |

For example:

```
daomai build tests/array_driver.tg --path . --strict --release -o array-driver
```

## Memory checks

These verify that buffers and workspaces are reused. The CI workflow runs the matrix-product one on Windows.

- Matrix product: build the driver with `--mem-stats` and pass `--memory` to `check_matmul.py`.
- FFT and sorting: build a second driver with `--mem-stats --mem-debug` and pass it with `--mem-driver`.
- Reductions: build with `--mem-stats` and pass the same binary with `--mem-driver` to check repeated valid and rejected calls.
