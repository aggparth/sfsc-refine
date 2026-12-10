"""Read and write MRC volumes in the 1024-byte header layout used by the particle files of the simulated and real data sets.

`READ_mrc(filename)` returns the volume as a numpy array of shape (nz, ny, nx), where (nx, ny, nz) are the first three header
integers; the array is the one `mrcfile` returns. `WRITE_mrc(filename, im)` writes a float32 volume (mode 2) with a header that
stores only the dimensions and the mode.

The header is 56 native-endian 4-byte integers (dimensions in the first three, the mode in the fourth) followed by 10 text lines
of 80 characters, then the extended header (NSYMBT bytes, skipped). Supported modes: 0 (8-bit signed), 1 (16-bit signed),
2 (32-bit float), 6 (16-bit unsigned).

Was: read_write_mrc.py.
"""
import numpy as np
import struct

def WRITE_mrc(filename, im, num_ints=56, sizeof_int=4, num_chars=800):
    """Write `im` as a float32 volume of shape (nz, ny, nx); the header holds (nx, ny, nz) and the mode."""
    # im = np.swapaxes(im, 0, 2)
    im = np.asarray(im, dtype=np.float32)
    filename = str(filename)
    type_modes = {
        'b': 0,
        'h': 1,
        'f': 2,
        'H': 6
    }
    
    mode = type_modes[im.dtype.char]
    dims = im.shape[::-1]
    header1 = struct.pack('=' + 'l'*num_ints, *(dims + (mode,) + (0,)*(num_ints - len(dims) - 1)))
    header2 = struct.pack('=' + 'c'*num_chars, *(b" ",)*num_chars)
    with open(filename, 'wb') as f:
        f.write(header1)
        f.write(header2)
        f.write(im.tobytes())
    print("Saved")
    
MODES = {0: "b", 1: "h", 2: "f4", 6: "H"}     # header mode -> numpy dtype (native byte order)


def READ_mrc(filename):
    """Return the volume stored in `filename` as an array of shape (nz, ny, nx); dtype follows the header mode.

    The data start after the 1024-byte header and the extended header, whose length in bytes is header word 24 (NSYMBT;
    0 in the data sets' own files, non-zero in some IMOD and RELION outputs). An unsupported mode raises ValueError."""
    filename = str(filename)
    with open(filename, "rb") as f:
        words = struct.unpack("=" + "l" * 56, f.read(56 * 4))    # '=': standard 4-byte integers on every platform
        dim, mode, nsymbt = words[:3][::-1], words[3], words[23]
        if mode not in MODES:
            raise ValueError(f"{filename}: MRC mode {mode} is not supported (supported: {sorted(MODES)})")
        f.seek(1024 + nsymbt)
        return np.fromfile(f, dtype=MODES[mode], count=dim[0] * dim[1] * dim[2]).reshape(dim)