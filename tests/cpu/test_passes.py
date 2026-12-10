"""optimise.passes on the CPU: the checkpoint fingerprint keeps the text of the earlier versions for every run the current code
can make (so their checkpoints still resume), and the float32 whole-voxel re-centring is exact."""
import numpy as np
import pytest

from sfsc_refine.optimise import passes as tp


class Ratchet:
    fingerprint = "|kr-gold-5-3-converged"


def earlier(n, K, cap, max_passes, recenter, R, variant, code, k_update, rb, hostf32):
    """The fingerprint as the code before 10 Dec 2026 built it, with the arguments the pipelines passed (no crop, symmetry,
    prior, shift controls, soft poses or shell weights; Dynamic K rule gold, 3 checks before a freeze, stop converged)."""
    crop_margin, sym, prior, shift_ctl, soft, shell_w = None, None, None, None, None, None
    pfp = (f"passes_fast|n{n}|K{K}|cap{cap}|mp{max_passes}|rc{recenter}|R0 {round(float(R.sum()), 9)}|{sorted((variant or {}).items(), key=str)}"
           f"|crop{crop_margin}" + ("" if sym is None or sym.order == 1 else "|sym")
           + ("" if prior is None else "|prior") + ("" if not shift_ctl else "|shiftctl") + ("" if soft is None else "|soft")
           + ("" if code == "fast" else f"|code-{code}")
           + ("" if shell_w is None else "|shellw")
           + ("" if k_update is None else f"|kr-gold-{k_update.every}-3" + "-converged"))
    return pfp + ("|restart-best" if rb else "") + ("|hostf32" if hostf32 else "")


@pytest.mark.parametrize("code", ["gpu", "stream"])
@pytest.mark.parametrize("with_k", [False, True])
@pytest.mark.parametrize("rb,hostf32", [(False, False), (True, False), (False, True)])
def test_fingerprint_matches_the_earlier_text(code, with_k, rb, hostf32):
    rng = np.random.default_rng(3)
    R = np.linalg.qr(rng.standard_normal((7, 3, 3)))[0]
    variant = dict(grad_fields="rotated", step_rule="grow", stop_rel=1e-6)
    kr = None
    if with_k:
        kr = Ratchet()
        kr.every = 5
    got = tp.fingerprint(7, 12, 3000, 3, True, R, variant, code, kr, rb and with_k, hostf32)
    assert got == earlier(7, 12, 3000, 3, True, R, variant, code, kr, rb and with_k, hostf32)


def test_roll_volumes_f32_is_exact():
    rng = np.random.default_rng(4)
    P = rng.standard_normal((3, 9, 9, 9)).astype(np.float32)
    d = np.array([[1, 0, -2], [0, 0, 0], [3, -1, 4]], dtype=np.float64)
    out = tp.roll_volumes_f32(P, d)
    for i in range(3):
        assert np.array_equal(out[i], np.roll(P[i], tuple(int(x) for x in d[i]), axis=(0, 1, 2)))
    with pytest.raises(AssertionError):
        tp.roll_volumes_f32(P, d + 0.5)
