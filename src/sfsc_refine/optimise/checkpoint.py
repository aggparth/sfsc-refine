#!/usr/bin/env python3
"""Checkpoints for long optimiser runs.

  save(path, fingerprint, **state)   numpy arrays and scalars into an .npz, written to a temporary file, flushed and renamed
                                     over `path` (atomic: a crash leaves the old or the new checkpoint)
  load(path, fingerprint)            the saved state as a dict, or None if there is none or its fingerprint differs (a
                                     checkpoint of another run in a reused folder is never resumed)
The fingerprint is a short string built by the caller from what identifies the run (particle count, shells, settings).
Lists of floats (J histories) are stored as arrays and returned as lists.

Was: ckpt.py.
"""
import os

import numpy as np


def save(path, fingerprint, **state):
    path = str(path)
    tmp = f"{path}.tmp{os.getpid()}.npz"
    arrays = {k: (np.asarray(v, dtype=np.float64) if isinstance(v, list) else np.asarray(v)) for k, v in state.items() if v is not None}
    arrays["_none"] = np.array([k for k, v in state.items() if v is None], dtype=str)
    arrays["_lists"] = np.array([k for k, v in state.items() if isinstance(v, list)], dtype=str)
    arrays["_fingerprint"] = np.array(fingerprint)
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load(path, fingerprint):
    path = str(path)
    if not os.path.exists(path):
        return None
    try:
        z = np.load(path, allow_pickle=False)
    except Exception:                                         # noqa: BLE001  (unreadable: start afresh)
        return None
    if str(z["_fingerprint"]) != fingerprint:
        return None
    lists = set(z["_lists"].tolist())
    out = {k: (z[k].tolist() if k in lists else (z[k].item() if z[k].ndim == 0 else z[k])) for k in z.files if not k.startswith("_")}
    for k in z["_none"].tolist():
        out[k] = None
    return out
