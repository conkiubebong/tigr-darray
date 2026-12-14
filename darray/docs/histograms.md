# Byte histograms

```tigr
from darray import histogram_rank_u8, histogram_u8

data: bytearray = bytearray(8)
data[0] = 5
data[1] = 9
data[4] = 9
data[5] = 9
counts: list[int] = histogram_u8(data, 2, 2, 4)
print(counts[9])    # 3
print(histogram_rank_u8(counts, 0))    # 5
```

`histogram_u8(data, width, height, stride)` returns 256 integer counts for a strided two-dimensional byte array. `stride` is the distance in bytes between row starts and must be at least `width`. The input must contain every padded row. Counts exclude the padding.

`histogram_rank_u8(counts, rank)` returns the byte value at the zero-based rank of the histogram's sorted samples. It raises `ValueError` when `counts` does not have 256 entries, a count is negative, or the rank is outside the samples.
