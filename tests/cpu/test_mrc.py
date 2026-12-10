"""io.mrc: round trip, the extended header, unsupported modes."""
import struct

import numpy as np
import pytest

from sfsc_refine.io.mrc import READ_mrc, WRITE_mrc


def test_round_trip(tmp_path):
    v = np.random.default_rng(0).standard_normal((5, 6, 7)).astype(np.float32)
    WRITE_mrc(tmp_path / "v.mrc", v)
    w = READ_mrc(tmp_path / "v.mrc")
    assert w.dtype == np.float32 and w.shape == (5, 6, 7) and np.array_equal(w, v)


def _raw(path, v, mode, nsymbt):
    words = [v.shape[2], v.shape[1], v.shape[0], mode] + [0] * 52
    words[23] = nsymbt
    with open(path, "wb") as f:
        f.write(struct.pack("=" + "l" * 56, *words) + b" " * 800 + b"x" * nsymbt + v.tobytes())


def test_extended_header_is_skipped(tmp_path):
    v = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    _raw(tmp_path / "e.mrc", v, 2, 96)
    assert np.array_equal(READ_mrc(tmp_path / "e.mrc"), v)


def test_unsupported_mode(tmp_path):
    _raw(tmp_path / "m.mrc", np.zeros((2, 2, 2), np.float32), 4, 0)
    with pytest.raises(ValueError, match="mode 4"):
        READ_mrc(tmp_path / "m.mrc")
