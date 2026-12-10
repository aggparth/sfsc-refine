"""Regression cases with stored expected values ("golden" values), CPU only.

Each case builds its inputs from fixed seeds, calls package functions, and returns their outputs (nested dicts, lists,
arrays, numbers, strings). `M(name)` returns the module `name` (e.g. "sfsc_refine.relion.score"); the stored values were
produced by running the same cases on the research repository's code that this package was moved from (see
tests/data/golden_cpu.json for the commit), so a pass means the moved and cleaned code computes what the original did.

The GPU objective is not covered here (tests/gpu)."""
import os
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


def rots(n, seed):
    return Rotation.random(n, random_state=seed).as_matrix()


def vol(D, seed, sigma=1.5):
    return gaussian_filter(np.random.default_rng(seed).standard_normal((D, D, D)), sigma)


def wedge_mask(D, half_angle=60.0):
    """A Fourier-space missing-wedge mask (zero frequency at D//2): measured where atan2(|k_z|, |k_x|) <= half_angle."""
    g = np.arange(D) - D // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    return (np.degrees(np.arctan2(np.abs(Z), np.abs(X))) <= half_angle + 1e-9).astype(np.float64)


@case
def relion_pose_conversions(M):
    rs = M("sfsc_refine.relion.score")
    ral = M("sfsc_refine.relion.baseline")
    R, t, px = rots(12, 1), np.random.default_rng(2).normal(0, 2, (12, 3)), 5.24
    rows = rs.to_relion(R, t, px)
    Rb, tb = rs.from_relion(rows, px)
    H, s = rots(1, 3)[0], np.array([0.4, -1.2, 0.7])
    Rc, tc = rs.compose(R, t, H, s)
    angles = [ral.relion_angles(ral.P_REV @ r @ ral.P_REV) for r in R]
    return dict(rows=rows, R_back=Rb, t_back=tb, R_comp=Rc, t_comp=tc, angles=np.array(angles))


def _star_blocks(rng, n=9, px=7.64, box=48):
    rows = []
    for i in range(n):
        rows.append([f"tomo{24 + i % 3}", f"tomo{24 + i % 3}/{i + 1}", "1",
                     f"{rng.uniform(-900, 900):.3f}", f"{rng.uniform(-900, 900):.3f}", f"{rng.uniform(-300, 300):.3f}",
                     f"{rng.uniform(-180, 180):.6f}", f"{rng.uniform(0, 180):.6f}", f"{rng.uniform(-180, 180):.6f}",
                     f"{rng.uniform(-180, 180):.6f}", f"{rng.uniform(0, 180):.6f}", f"{rng.uniform(-180, 180):.6f}",
                     f"{rng.uniform(-5, 5):.6f}", f"{rng.uniform(-5, 5):.6f}", f"{rng.uniform(-5, 5):.6f}",
                     str(1 + i % 2), f"Extract/job010/Subtomograms/tomo{24 + i % 3}/{i + 1}_data.mrc",
                     f"Extract/job010/Subtomograms/tomo{24 + i % 3}/{i + 1}_weights.mrc"])
    return [dict(name="general", kind="kv", items=[("rlnTomoSubTomosAre2DStacks", "0")]),
            dict(name="optics", kind="table",
                 cols=["rlnOpticsGroup", "rlnOpticsGroupName", "rlnSphericalAberration", "rlnVoltage", "rlnTomoTiltSeriesPixelSize",
                       "rlnCtfDataAreCtfPremultiplied", "rlnImageDimensionality", "rlnTomoSubtomogramBinning",
                       "rlnImagePixelSize", "rlnImageSize", "rlnAmplitudeContrast"],
                 rows=[["1", "optics1", "2.700000", "300.000000", "1.910000", "1", "3", "4.000000", f"{px:.6f}", str(box), "0.070000"]]),
            dict(name="particles", kind="table",
                 cols=["rlnTomoName", "rlnTomoParticleName", "rlnOpticsGroup", "rlnCenteredCoordinateXAngst",
                       "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst", "rlnTomoSubtomogramRot", "rlnTomoSubtomogramTilt",
                       "rlnTomoSubtomogramPsi", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst",
                       "rlnOriginZAngst", "rlnRandomSubset", "rlnImageName", "rlnCtfImage"],
                 rows=rows)]


@case
def relion5_star_io(M):
    rio = M("sfsc_refine.io.relion5")
    tmp = tempfile.mkdtemp(prefix="golden_rel5_")
    p0 = os.path.join(tmp, "particles.star")
    rio.write_star(p0, _star_blocks(np.random.default_rng(11)))
    text0 = open(p0).read()
    b = rio.read_star(p0)
    ps = rio.Rel5Particles(p0, project_dir="/project")
    R, tau = ps.poses()
    R2, tau2 = rots(ps.n, 5), np.random.default_rng(6).normal(0, 1.5, (ps.n, 3))
    p1 = os.path.join(tmp, "particles_out.star")
    ps.write(p1, R2, tau2)
    o0 = os.path.join(tmp, "optimisation_set.star")
    rio.write_star(o0, [dict(name="", kind="kv", items=[("rlnTomoTomogramsFile", "Tomograms/job011/tomograms.star"),
                                                         ("rlnTomoParticlesFile", "Extract/job010/particles.star")])])
    o1 = os.path.join(tmp, "optimisation_set_out.star")
    rio.write_optimisation_set(o0, "External/job905/particles.star", o1)
    return dict(text0=text0, blocks=[{k: v for k, v in x.items()} for x in b], R=R, tau=tau, rows6=ps.rows6(), halves=ps.halves(),
                box=ps.box(), px=ps.pixel_size(), premult=list(ps.is_3d_premultiplied()), files=list(ps.files(3)),
                text1=open(p1).read(), opt=open(o1).read())


@case
def star_block_io_and_k_from_fsc(M):
    ral = M("sfsc_refine.relion.baseline")
    kr = M("sfsc_refine.k_selection.kratchet")
    tmp = tempfile.mkdtemp(prefix="golden_star_")
    f = os.path.join(tmp, "particles.star")
    rows = [[f"p{i}.mrc", f"{10 * i:.6f}", f"{90 - i:.6f}", f"{-30 + 5 * i:.6f}"] for i in range(6)]
    ral.write_star(f, rows, ["rlnImageName", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"])
    pp = os.path.join(tmp, "postprocess.star")
    j = np.arange(31)
    fsc = np.clip(1.0 - (j / 22.0) ** 3, -0.05, 1.0)
    with open(pp, "w") as fh:
        fh.write("\ndata_general\n\n_rlnFinalResolution 8.0\n\ndata_fsc\n\nloop_\n_rlnSpectralIndex #1\n"
                 "_rlnFourierShellCorrelationCorrected #2\n" + "".join(f"{a} {b:.6f}\n" for a, b in zip(j, fsc)))
    jj, ff = kr.read_fsc(pp)
    return dict(text=open(f).read(), parts=ral.read_star_block(f, "particles"), j=jj, f=ff,
                k61=list(kr.k_from_fsc(jj, ff, 61, 60)), k37=list(kr.k_from_fsc(jj, ff, 37, 64)))


@case
def fsc_masks_and_angles(M):
    hs = M("sfsc_refine.fsc.halfmap")
    oc = M("sfsc_refine.objective.shell_sfsc")
    A, B = vol(17, 7), vol(17, 7) + 0.3 * vol(17, 8)
    sph = hs.soft_sphere(17)
    return dict(sph=sph, fsc=list(hs.fsc_curve(A, B, sph)), oc_sph=oc.soft_sphere(17, 0.4),
                angles=[oc.angle_deg(r) for r in rots(5, 9)])


@case
def shifts(M):
    ta = M("sfsc_refine.optimise.trans_align")
    hs = M("sfsc_refine.fsc.halfmap")
    P = np.stack([vol(15, 20 + i) for i in range(4)])
    d = np.random.default_rng(21).normal(0, 1.2, (4, 3))
    ref = vol(15, 22)
    moved = hs.shift_volume(ref, np.array([1.0, -2.0, 0.5]))
    tau, conv = ta.eman2_shifts(rots(4, 23), np.random.default_rng(24).normal(0, 2, (4, 3)))
    return dict(shifted=ta.shift_volumes(P, d), moved=moved, best=list(hs.best_shift(ref, moved, hs.soft_sphere(15))),
                tau=tau, conv=conv)


@case
def rotations(M):
    oc = M("sfsc_refine.objective.shell_sfsc")
    fm = M("sfsc_refine.fsc.volume")
    fr = M("sfsc_refine.geometry.fast_rotate")
    R = rots(3, 30)
    v15, v16 = vol(15, 31), vol(16, 32)
    m15, m16 = wedge_mask(15), wedge_mask(16)
    P = np.stack([vol(15, 33 + i) for i in range(3)])
    Prot, Mrot = oc.rotate_set(P, m15, R, njobs=2)
    return dict(rv=oc.rotate_volume(v15, R[0]), rm15=oc.rotate_mask(m15, R[1]), rm16=oc.rotate_mask(m16, R[2]), Prot=Prot, Mrot=Mrot,
                fm_rot=fm.rotate_volume(v15, R[0]), fr_rot=fr.rotate_volume(v15, R[0]), fr_rot1=fr.rotate_volume(v16, R[1], order=1),
                lowpass=fm.lowpass(v15, 4.0))


@case
def registration_and_averages(M):
    rsc = M("sfsc_refine.fsc.averages")
    rs = M("sfsc_refine.relion.score")
    mt = M("sfsc_refine.fsc.register")
    mt.SPHERES.clear()
    A = vol(17, 50, sigma=1.3)
    H = rots(1, 51)[0]
    fm = M("sfsc_refine.fsc.volume")
    B = fm.rotate_volume(A, H.T)
    reg = rsc.register(A, B, 6)
    rng = np.random.default_rng(52)
    S = (rng.standard_normal((9, 9, 9)) + 1j * rng.standard_normal((9, 9, 9)), rng.integers(0, 4, (9, 9, 9)).astype(float), 5)
    return dict(reg=reg, moved=rsc.move(B, reg), kpair=rs.k_of_pair(A, B), odd=rs.to_odd(vol(16, 53)),
                avg_divide=rsc.average(S, "divide"), avg_sum=rsc.average(S, "sum"))


@case
def data_preparation(M):
    rp = M("sfsc_refine.data_prep.ribosome")
    v = vol(24, 60)
    return dict(crop=rp.fourier_crop(v, 11), norm=rp.normalise(v), grid=rp.grid(5), wedge=rp.wedge(rots(1, 61)[0], rp.grid(7)),
                turn3=rp.turn(vol(13, 62), rots(1, 63)[0], 3), turn1=rp.turn(vol(13, 62), rots(1, 63)[0], 1))


@case
def eman2_poses(M):
    eb = M("sfsc_refine.eman2.commands")
    import json
    tmp = tempfile.mkdtemp(prefix="golden_eman2_")
    p = os.path.join(tmp, "xf.json")
    R, t = rots(5, 70), np.random.default_rng(71).normal(0, 3, (5, 3))
    json.dump({str(i): dict(R=R[i].tolist(), t=t[i].tolist()) for i in range(5)}, open(p, "w"))
    Ro, to = eb.poses_from(p, 5)
    return dict(R=Ro, t=to)
