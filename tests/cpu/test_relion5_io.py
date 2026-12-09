"""RELION 5 STAR files, poses and pseudo-subtomogram weights (sfsc_refine.io.relion5). CPU only, synthetic files.

T1 STAR round trip: a RELION 5-shaped particles.star read, written, read again: every block, column and value identical.
T2 poses: random (R, tau) -> Rel5Particles.write -> Rel5Particles.poses: R and tau within 1e-5 (six decimals in the file);
   columns other than the six pose columns unchanged.
T3 weights layout: a symmetric centred volume -> FFTW half -> full volume is the identity; a file in RELION's combined layout
   (weights then multiplicity, float16) read back exactly; the data volume padded to the odd box with the centre index kept.
T4 optimisation set: rlnTomoParticlesFile replaced, other entries kept."""
import os

import mrcfile
import numpy as np
from scipy.spatial.transform import Rotation

from sfsc_refine.io import relion5 as rio
from golden_cases import _star_blocks


def _particles(tmp_path, rng):
    p0 = str(tmp_path / "particles.star")
    b0 = _star_blocks(rng)
    rio.write_star(p0, b0)
    return p0, b0


def test_star_round_trip(tmp_path):
    p0, b0 = _particles(tmp_path, np.random.default_rng(11))
    p1 = str(tmp_path / "particles_rt.star")
    rio.write_star(p1, rio.read_star(p0))
    b2 = rio.read_star(p1)
    assert len(b0) == len(b2)
    for a, b in zip(b0, b2):
        assert (a["name"], a["kind"], a.get("cols"), a.get("rows"), a.get("items")) == \
               (b["name"], b["kind"], b.get("cols"), b.get("rows"), b.get("items"))


def test_poses_round_trip(tmp_path):
    rng = np.random.default_rng(11)
    p0, _ = _particles(tmp_path, rng)
    ps = rio.Rel5Particles(p0, project_dir=str(tmp_path))
    R = Rotation.random(ps.n, random_state=5).as_matrix()
    tau = rng.uniform(-3, 3, (ps.n, 3))
    p2 = str(tmp_path / "particles_ours.star")
    ps.write(p2, R, tau)
    ps2 = rio.Rel5Particles(p2, project_dir=str(tmp_path))
    R2, tau2 = ps2.poses()
    assert np.abs(R2 - R).max() < 1e-5 and np.abs(tau2 - tau).max() < 1e-5
    keep = [c for c in ps.parts["cols"] if c not in rio.POSE_COLS]
    assert all(rio.column(ps.parts, c) == rio.column(ps2.parts, c) for c in keep)
    assert list(ps2.halves()) == [1 + i % 2 for i in range(ps.n)] and ps2.box() == 48
    assert abs(ps2.pixel_size() - 7.64) < 1e-9 and ps2.is_3d_premultiplied() == (True, True)


def test_weights_layout(tmp_path):
    rng = np.random.default_rng(12)
    s = 16
    k = np.arange(s) - s // 2
    Z, Y, X = np.meshgrid(k, k, k, indexing="ij")
    W = (1.0 + np.cos(0.3 * np.sqrt(Z ** 2 + Y ** 2 + X ** 2))) * np.exp(-0.01 * (Z ** 2 + 2 * Y ** 2 + 3 * X ** 2)) + 0.1 * np.abs(Z * X)
    Wf = np.fft.ifftshift(W)                      # exactly symmetric on the even grid: W(-k) = W(k)
    neg = (-np.arange(s)) % s
    Wf = 0.5 * (Wf + Wf[neg][:, neg][:, :, neg])
    W = np.fft.fftshift(Wf)
    assert np.array_equal(rio.full_from_half(rio.half_from_full(W)), W)
    mult = np.abs(W) * 2.0 + 1.0
    comb = np.concatenate([rio.half_from_full(W), rio.half_from_full(mult)], axis=0).astype(np.float32)
    data = rng.standard_normal((s, s, s)).astype(np.float32)
    dp, wp = str(tmp_path / "1_data.mrc"), str(tmp_path / "1_weights.mrc")
    with mrcfile.new(dp, overwrite=True) as m:
        m.set_data(data)
    with mrcfile.new(wp, overwrite=True) as m:
        m.set_data(comb.astype(np.float16))       # RELION's --float16 (mode 12)
    d2, W2, M2 = rio.load_pseudo_subtomo(dp, wp)
    assert np.array_equal(W2, W.astype(np.float16).astype(np.float32))
    assert np.array_equal(M2, mult.astype(np.float16).astype(np.float32))
    assert d2.shape == (s + 1,) * 3 and np.array_equal(d2[:s, :s, :s], data)
    assert not d2[s].any() and not d2[:, s].any() and not d2[:, :, s].any()


def test_optimisation_set(tmp_path):
    op, oo = str(tmp_path / "optimisation_set.star"), str(tmp_path / "opt_out.star")
    rio.write_star(op, [dict(name="", kind="kv", items=[("rlnTomoParticlesFile", "Extract/job010/particles.star"),
                                                         ("rlnTomoTomogramsFile", "Tomograms/job007/tomograms.star")])])
    rio.write_optimisation_set(op, "External/job020/particles.star", oo)
    assert dict(rio.read_star(oo)[0]["items"]) == {"rlnTomoParticlesFile": "External/job020/particles.star",
                                                   "rlnTomoTomogramsFile": "Tomograms/job007/tomograms.star"}
