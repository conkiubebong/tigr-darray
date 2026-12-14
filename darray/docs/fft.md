# Fourier transforms

Import the one-dimensional FFT from `darray.fft`. Complex values are interleaved float64 pairs in `[real, imag, ...]` order.

```tigr
from darray.fft import FftPlanF64, FftWorkspaceF64

samples: list[float] = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0]
plan: FftPlanF64 = FftPlanF64(4)
work: FftWorkspaceF64 = FftWorkspaceF64(plan.length())
out: list[float] = []
out.resize(8)
plan.execute_into(samples, out, work)
print(int(out[0]))    # 10
```

## Functions

- `fft_f64(samples, n=-1, norm="backward")` returns the complex spectrum in NumPy frequency order. `ifft_f64` returns ordered time-domain pairs. `n=-1` infers the input length. An explicit length takes the first samples and zero-pads as needed.
- `rfft_f64(samples, n=-1, norm="backward")` takes plain real samples and returns `n // 2 + 1` nonnegative-frequency pairs.
- `irfft_f64(spectrum, n=-1, norm="backward")` takes those pairs and returns real samples. Its inferred length is even and equals twice the input bin count minus two. Pass the original length explicitly to invert an odd-length transform.

## Plans and workspaces

`FftPlanF64(n)` caches coefficients, and `length()` reports the configured length. `FftWorkspaceF64(n)` owns scratch storage. Reuse both with `plan.execute_into(samples, out, work, inverse=False, norm="backward")`. The output must hold exactly `2 * n` floats. The same list can be both input and output. Use distinct workspaces for concurrent calls.

## Lengths and algorithms

Plans accept lengths 1 to 1048576.

| Length | Method |
|---|---|
| Power of two | radix-2 stages with a fused radix-4 butterfly |
| At least 12, not a power of two, factors only 2, 3, 5 and 7 | mixed-radix transform |
| Anything else | Bluestein convolution with cached chirps over a zero-padded power of two |

Real transforms use the complex transform with Hermitian symmetry.

## Normalization

`"backward"` scales the inverse by `1/n`, `"forward"` scales the forward transform by `1/n`, and `"ortho"` scales both by `1/sqrt(n)`. The definitions follow the [NumPy DFT](https://numpy.org/doc/2.3/reference/routines.fft.html).

Invalid lengths, unpaired complex input, unknown normalization and mismatched buffer sizes raise `ValueError`.
