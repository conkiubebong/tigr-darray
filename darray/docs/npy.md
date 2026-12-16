# NumPy NPY files

Use `darray.npy` to exchange native arrays with NumPy. The file helpers
load plain binary64 into a row-major `ArrayF64` and write a new NPY file.
Use `save_npy_f64` with `fortran_order=True` for column-major output or
`big_endian=True` for big-endian payload.

```tigr
from darray import ArrayF64
from darray.npy import load_npy_f64, save_npy_f64

grid: ArrayF64 = load_npy_f64("input.npy")
save_npy_f64("column-major.npy", grid, True)
```

## Packed input and reusable output

`npy_buffer(octets)` validates an integer list and copies it into an
owned `NpyBuffer`. `size()` counts logical bytes and `to_bytes()`
returns an integer octet list for portable file I/O.

`inspect_npy(data, offset=0, max_header_size=10000)` validates a header and
its payload span. The returned `NpyHeader` reports `version`, `shape`,
`fortran_order`, `item_size`, `count`, `data_offset`, `data_size()` and
`end_offset()`. Offset and size are measured in bytes. You can pass
`end_offset()` to read the next array in a concatenated buffer.

`decode_npy_f64(data, offset=0, max_header_size=10000)` returns a
row-major float64 array. `decode_npy_f64_into(data, target, offset=0,
max_header_size=10000)` reuses an equally shaped target and validates
the input and destination before writing. `encode_npy_f64(source,
fortran_order=False, big_endian=False, version=0)` returns a packed NPY
buffer. A write version of zero selects 1.0 or 2.0 based on header size.

For repeated element reads with an aligned little-endian float64 payload,
`darray.npy_view.plan_npy_read_f64(data, offset=0, max_header_size=10000)`
builds a `NpyReadPlanF64` with `shape()`, `size()` and
`at(data, indices)`. Pass the original buffer or another buffer with
the same layout and offset. The plan supports negative indices and
uses the on-disk order to compute element addresses.

## Other dtypes

`npy_descriptor(data, offset=0, max_header_size=10000)` returns the
original dtype literal as an octet list. `npy_payload(data, offset=0,
max_header_size=10000)` copies the raw data into a packed buffer.
`encode_npy(payload, shape, descriptor, fortran_order=False, version=0)`
writes the supplied bytes with a matching header.

The raw APIs preserve binary integer, float, complex, Unicode, byte
string, datetime and timedelta data. They handle structured records,
padding and fixed-size subarrays. The typed array conversion takes plain
binary64. Shape and payload limits are 64 axes, 134,217,728 logical
elements and 1 GiB of packed bytes. The descriptor nesting limit is 32.
Use explicit version 3 for UTF-8 field names and increase
`max_header_size` when loading wider record descriptions. Invalid
headers and truncated payloads raise `ValueError`.

The format paths cover NPY 1.0, 2.0 and 3.0. Object arrays using pickle,
NPZ archives, file memory mapping, and text formats remain outside this
API. Portable file helpers stage an octet list. Use the packed-buffer
operations directly when your application already holds the payload in
memory. [NumPy NPY format](https://numpy.org/doc/2.5/reference/generated/numpy.lib.format.html)
