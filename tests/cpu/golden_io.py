"""Storage and comparison of golden values: nested outputs are flattened to paths; arrays go to an .npz file, everything
else to a .json file."""
import json

import numpy as np


def flatten(obj, prefix="", arrays=None, scalars=None):
    arrays = {} if arrays is None else arrays
    scalars = {} if scalars is None else scalars
    if isinstance(obj, dict):
        for k in sorted(obj, key=str):
            flatten(obj[k], f"{prefix}/{k}", arrays, scalars)
    elif isinstance(obj, (list, tuple)):
        scalars[prefix + "#len"] = len(obj)
        for i, x in enumerate(obj):
            flatten(x, f"{prefix}/{i}", arrays, scalars)
    elif isinstance(obj, np.ndarray):
        arrays[prefix] = obj
    elif isinstance(obj, (np.floating, float)):
        scalars[prefix] = ["float", float(obj)]
    elif isinstance(obj, (np.integer, int, np.bool_, bool)):
        scalars[prefix] = ["int", int(obj)]
    elif isinstance(obj, str) or obj is None:
        scalars[prefix] = ["str", obj]
    else:
        raise TypeError(f"{prefix}: cannot store {type(obj)}")
    return arrays, scalars


def save(path_stem, outputs, meta):
    arrays, scalars = {}, {}
    for name, out in outputs.items():
        flatten(out, name, arrays, scalars)
    np.savez_compressed(path_stem + ".npz", **{k.replace("/", "|"): v for k, v in arrays.items()})
    json.dump(dict(meta=meta, scalars=scalars), open(path_stem + ".json", "w"), indent=0, sort_keys=True)


def load(path_stem):
    z = np.load(path_stem + ".npz")
    arrays = {k.replace("|", "/"): z[k] for k in z.files}
    j = json.load(open(path_stem + ".json"))
    return arrays, j["scalars"], j["meta"]


def compare(name, out, arrays, scalars, exact):
    """List of differences between `out` (case `name`) and the stored values; empty when equal. exact=True: arrays and
    floats bit for bit; otherwise relative 1e-12 (a different machine's BLAS / FFT may differ in the last digits)."""
    a, s = flatten(out, name)
    ea = {k: v for k, v in arrays.items() if k == name or k.startswith(name + "/")}
    es = {k: v for k, v in scalars.items() if k == name or k.startswith(name + "/") or k == name + "#len"}
    bad = []
    if set(a) != set(ea):
        bad.append(f"array keys differ: {sorted(set(a) ^ set(ea))}")
    if set(s) != set(es):
        bad.append(f"scalar keys differ: {sorted(set(s) ^ set(es))}")
    for k in sorted(set(a) & set(ea)):
        x, y = a[k], ea[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            bad.append(f"{k}: shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
        elif exact:
            if not np.array_equal(x, y, equal_nan=True):
                bad.append(f"{k}: not bit-equal (max abs diff {np.max(np.abs(x.astype(complex) - y.astype(complex))):.3g})")
        elif x.dtype.kind in "fc":
            if not np.allclose(x, y, rtol=1e-12, atol=1e-12 * max(1.0, float(np.max(np.abs(y))) if y.size else 1.0), equal_nan=True):
                bad.append(f"{k}: differs beyond 1e-12 relative")
        elif not np.array_equal(x, y):
            bad.append(f"{k}: differs")
    for k in sorted(set(s) & set(es)):
        x, y = s[k], es[k]
        x = list(x) if isinstance(x, (list, tuple)) else x
        if x == y:
            continue
        if not exact and isinstance(x, list) and x[0] == "float" == y[0] and abs(x[1] - y[1]) <= 1e-12 * max(1.0, abs(y[1])):
            continue
        bad.append(f"{k}: {x} vs {y}")
    return bad
