#!/usr/bin/env python3
"""Apoferritin EMPIAR-10171, series0015: own CTF-corrected bin-2 tomogram and the free (non-adsorbed) particles.

Inputs (<data>/raw_empiar10171, where <data> is config.get("data")): tomo3d.st (= series0015, 33 tilt angles), series0015.tlt
(Appion-Protomo alignment, iteration 24), tomo3d.st.mdoc, the deposited bin-4 SIRT (simultaneous iterative reconstruction
technique) tomogram, and the Dynamo picks non_adsorbed.tbl (bin-4 coordinates, 1-based). IMOD programs (newstack, tilt,
ctfplotter, ctfphaseflip) must be on PATH.

Geometry (checked against the deposited tomogram): aligned image u (pixels from the centre of a 4120 x 5280 field) <- raw
x = R(theta_i) u + o_i, theta_i = azimuth + 90 + ROTATION_i (azimuth -94.618 deg), o_i = ORIGIN_i - raw centre (1856, 2492).
IMOD .xf maps raw -> aligned: A = R^T, D = -R^T o. The deposited tomogram's frame is reproduced with the tilt angles NEGATED
(the mdoc's sign mirrors z relative to it).
CTF (contrast transfer function; IMOD 4.11.25): ctfplotter on the aligned bin-1 stack (axis vertical), 200 kV (Tecnai F20), Cs
2.0 mm (assumed, not in the metadata; it matters little at >= 9 A), amplitude contrast 0.07, expected defocus from the zero-tilt
strips (the mdoc's Defocus is the microscope's lens reading, not the specimen defocus). The sign of the angles for the CTF steps
is chosen from the data: ctfphaseflip's rule is that at positive tilt angles the right side of the aligned image is more
underfocused; the defocus of the left and right strips of the high-tilt views is measured from their Thon rings (strip_defocus),
and the angles are inverted for ctfplotter / ctfphaseflip if the data say so.
Reconstruction: ctfphaseflip on the aligned bin-1 stack, binned by 2 (4.68 A/pixel), IMOD tilt (weighted back-projection,
RADIAL 0.35,0.035), thickness 600 (2808 A, as the deposited 300 at bin 4), the deposited frame's angles.
Particles: non_adsorbed picks, bin-4 1-based (x, y, z) -> bin-2 0-based 2 (v - 1) + 0.5, rounded; box 49 (229 A); picks whose
box leaves the volume are dropped; each particle z-scored (as data_prep.ribosome.normalise); array order (z = beam, y = tilt
axis, x), the order geometry.wedge_masks' wedge assumes (measured where atan2(|xi_0|, |xi_2|) <= half angle); half angle 43.5 deg.

Checks (gates stop the run): G1 the bin-4 reconstruction from this alignment against the deposited tomogram: median local
correlation of 48 patches >= 0.8; G2 at least half of ctfplotter's 20-deg range fits within 0.5 um of the zero-tilt strips'
defocus; one defocus (their median) is then used for every view. Reported: the strip test, the wedge fit on the particles' mean
power spectrum, the centring of the plain average, the protein sign, the start half-map Fourier shell correlation (FSC).

    python -m sfsc_refine.data_prep.apoferritin
Output: <data>/apoferritin_free_bin2/ (particle_<tag>.mrc, start_R.npy, manifest.json), <data>/apoferritin_bin2_wedge_mask_49.mrc,
a working folder <data>/apoferritin_work, and a run folder apoferritin-prep (commands.log, apoferritin_prep.json,
fig-apoferritin-prep).
"""
import json
import math
import os
import re
import subprocess
import time

import numpy as np
from sfsc_refine import config
from sfsc_refine.utils.errors import UserError, program

RAW = os.path.join(config.get("data"), "raw_empiar10171")
WORK = os.path.join(config.get("data"), "apoferritin_work")
OUTSET = os.path.join(config.get("data"), "apoferritin_free_bin2")
MASKFILE = os.path.join(config.get("data"), "apoferritin_bin2_wedge_mask_49.mrc")
DEP = os.path.join(RAW, "17sep08r_series0015_ite024_ang-43.3to43.7_thick2800_pxlsz2.34.dose_comp_a0.245_b-1.665_c2.81."
                        "bin4_tomo3dSIRT_30_iters.mrc")
NX, NY, OX, OY = 3712, 4984, 4120, 5280
APIX1 = 2.34
BIN = 2
APIX = APIX1 * BIN
D = 49
HALF_ANGLE = 43.5
THICK1 = 1200                      # unbinned pixels (2808 A)
KV, CS, AC = 200, 2.0, 0.07
THREADS = 16
ENV = dict(os.environ, OMP_NUM_THREADS=str(THREADS), IMOD_PROCESSORS=str(THREADS))


def sh(cmd, log):
    t = time.time()
    p = subprocess.run(cmd, shell=True, env=ENV, capture_output=True, text=True)
    open(log, "a").write(f"$ {cmd}\n{p.stdout}\n{p.stderr}\n[exit {p.returncode}, {time.time() - t:.0f} s]\n")
    if p.returncode != 0:
        raise SystemExit(f"failed: {cmd}\n{p.stderr[-2000:]}")
    return p.stdout


def read(p, mmap=False):
    import mrcfile
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if mmap:
            return mrcfile.mmap(p, mode="r", permissive=True)
        with mrcfile.open(p, permissive=True) as m:
            return np.asarray(m.data, dtype=np.float32)


def write(p, v, apix):
    import mrcfile
    with mrcfile.new(p, overwrite=True) as m:
        m.set_data(np.asarray(v, dtype=np.float32))
        m.voxel_size = apix


def protomo():
    txt = open(os.path.join(RAW, "series0015.tlt")).read()
    azim = float(re.search(r"TILT AZIMUTH\s+([-\d.]+)", txt).group(1))
    org = {int(i): (float(x), float(y)) for i, x, y in re.findall(r"IMAGE (\d+)\s+ORIGIN\s+\[\s*([-\d.]+)\s+([-\d.]+)\s*\]", txt)}
    ang = {int(i): (float(t), float(r)) for i, t, r in re.findall(r"IMAGE (\d+)\s+TILT ANGLE\s+([-\d.]+)\s+ROTATION\s+([-\d.]+)", txt)}
    n = len(ang)
    assert sorted(org) == sorted(ang) == list(range(1, n + 1))
    return azim, [org[i] for i in range(1, n + 1)], [ang[i][0] for i in range(1, n + 1)], [ang[i][1] for i in range(1, n + 1)]


def mdoc():
    t = open(os.path.join(RAW, "tomo3d.st.mdoc")).read()
    tilts = [float(x) for x in re.findall(r"^TiltAngle = ([-\d.]+)", t, re.M)]
    defs = [-float(x) for x in re.findall(r"^Defocus = ([-\d.]+)", t, re.M)]
    return tilts, defs


def write_geometry(w, azim, org, rot, tilt):
    with open(os.path.join(w, "ali.xf"), "w") as f:
        for (ox, oy), r in zip(org, rot):
            th = math.radians(azim + 90 + r)
            R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            o = np.array([ox - NX / 2, oy - NY / 2])
            A = R.T
            Dv = -A @ o
            f.write(f"{A[0, 0]:.7f} {A[0, 1]:.7f} {A[1, 0]:.7f} {A[1, 1]:.7f} {Dv[0]:.3f} {Dv[1]:.3f}\n")
    open(os.path.join(w, "mdoc_sign.tlt"), "w").write("\n".join(f"{a:.3f}" for a in tilt) + "\n")
    open(os.path.join(w, "recon.tlt"), "w").write("\n".join(f"{-a:.3f}" for a in tilt) + "\n")


def lp(v, s):
    from scipy import ndimage
    v = ndimage.gaussian_filter(v, s)
    v = v - v.mean()
    return v / v.std()


def gate_g1(w, log, res):
    """The bin-4 reconstruction of this alignment against the deposited tomogram: 48 patches (3 z x 4 y x 4 x, 64 x 128 x 128),
    local shift search +-4 voxels in steps of 2, Gaussian low-pass sigma 2 voxels (bin 4)."""
    sh(f"newstack -bin 4 -mode 2 {w}/ali_bin1.st {w}/ali_bin4.st", log)
    sh(f"tilt -InputProjections {w}/ali_bin4.st -OutputFile {w}/rec_bin4.mrc -TILTFILE {w}/recon.tlt -THICKNESS {THICK1 // 4} "
       f"-RADIAL 0.35,0.035 -MODE 2", log)
    r = np.ascontiguousarray(read(f"{w}/rec_bin4.mrc").transpose(1, 0, 2))        # IMOD (y, z, x) -> (z, y, x)
    dep = read(DEP)
    assert r.shape == dep.shape, (r.shape, dep.shape)
    a, b = lp(dep, 2.0), lp(r, 2.0)
    P = []
    for z in (75, 150, 225):
        for y in np.linspace(200, 1120, 4).astype(int):
            for x in np.linspace(170, 860, 4).astype(int):
                pa = a[z - 32:z + 32, y - 64:y + 64, x - 64:x + 64]
                best = (-2.0, None)
                for dz in range(-4, 5, 2):
                    for dy in range(-4, 5, 2):
                        for dx in range(-4, 5, 2):
                            pb = b[z - 32 + dz:z + 32 + dz, y - 64 + dy:y + 64 + dy, x - 64 + dx:x + 64 + dx]
                            c = float(((pa - pa.mean()) * (pb - pb.mean())).mean() / (pa.std() * pb.std()))
                            if c > best[0]:
                                best = (c, [dz, dy, dx])
                P.append(dict(zyx=[int(z), int(y), int(x)], cc=best[0], shift_zyx=best[1]))
    med = float(np.median([p["cc"] for p in P]))
    res["G1"] = dict(patch_cc_median=med, patch_cc_min=float(min(p["cc"] for p in P)),
                     patches_with_shift=sum(1 for p in P if any(p["shift_zyx"])), cc_global_sigma2=float((a * b).mean()),
                     passed=med >= 0.8, patches=P)
    mid = (a.shape[0] // 2)
    res["_g1_slices"] = (a[mid], b[mid])
    if med < 0.8:
        raise SystemExit(f"G1 failed: median patch correlation {med:.3f} < 0.8")


def strip_defocus(w, tilt, res):
    """Defocus of the left (x < -400) and right (x > 400) strips of the aligned bin-1 views, from their Thon rings: 512^2 tiles,
    mean periodogram, radial average, background removed (a quartic in k fitted to the log power), correlated with -cos(2 (chi - phi_a)) for
    defocus 1.0-5.0 um (0.02 um steps) over 1/60-1/14 A^-1 (b: weak-phase CTF^2 = sin^2(chi - phi_a), phi_a = asin(AC))."""
    st = read(f"{w}/ali_bin1.st", mmap=True)
    data = st.data
    lam = 12.2639 / math.sqrt(KV * 1000 * (1 + 0.97845e-6 * KV * 1000))   # A
    T = 512
    k = np.fft.fftfreq(T, d=APIX1)
    KK = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    edges = np.linspace(1 / 60, 1 / 14, 90)
    kc = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(KK.ravel(), edges) - 1
    phi = math.asin(AC)
    dz = np.arange(1.0, 5.0001, 0.02) * 1e4                                  # A
    chi = math.pi * lam * dz[:, None] * kc[None, :] ** 2 - 0.5 * math.pi * CS * 1e7 * lam ** 3 * kc[None, :] ** 4
    model = -np.cos(2 * (chi - phi))
    model = (model - model.mean(1, keepdims=True)) / model.std(1, keepdims=True)

    def fit(views, side):
        acc, ntile = np.zeros(len(kc)), 0
        cx, cy = OX // 2, OY // 2
        xs = range(cx - 1900, cx - 400 - T + 1, T // 2) if side == "left" else range(cx + 400, cx + 1900 - T + 1, T // 2)
        for v in views:
            img = np.asarray(data[v], dtype=np.float64)
            for x0 in xs:
                for y0 in range(cy - 2300, cy + 2300 - T + 1, T):
                    t = img[y0:y0 + T, x0:x0 + T]
                    if t.std() == 0:
                        continue
                    p = np.abs(np.fft.fft2((t - t.mean()) * np.hanning(T)[:, None] * np.hanning(T)[None, :])) ** 2
                    s = np.bincount(idx[(idx >= 0) & (idx < len(kc))], weights=p.ravel()[(idx >= 0) & (idx < len(kc))], minlength=len(kc))
                    acc += s / np.maximum(np.bincount(idx[(idx >= 0) & (idx < len(kc))], minlength=len(kc)), 1)
                    ntile += 1
        y = np.log(acc / ntile)
        y = y - np.polyval(np.polyfit(kc, y, 4), kc)          # smooth background: a quartic in k (a ring spans 17-29 bins)
        y = (y - y.mean()) / y.std()
        c = (model @ y) / len(y)
        j = int(np.argmax(c))
        return dict(defocus_um=float(dz[j] / 1e4), corr=float(c[j]), tiles=ntile)

    a = np.asarray(tilt)
    pos = [int(i) for i in np.nonzero(a >= 25)[0]]
    neg = [int(i) for i in np.nonzero(a <= -25)[0]]
    zero = [int(i) for i in np.nonzero(np.abs(a) <= 6)[0]]
    out = dict(views_pos=pos, views_neg=neg, views_zero=zero)
    for name, vv in (("pos", pos), ("neg", neg), ("zero", zero)):
        for side in ("left", "right"):
            out[f"{name}_{side}"] = fit(vv, side)
    # ctfphaseflip's rule: at positive angles the right side is more underfocused (larger defocus)
    d_pos = out["pos_right"]["defocus_um"] - out["pos_left"]["defocus_um"]
    d_neg = out["neg_right"]["defocus_um"] - out["neg_left"]["defocus_um"]
    out["right_minus_left_pos_um"], out["right_minus_left_neg_um"] = d_pos, d_neg
    out["mdoc_sign_consistent"] = bool(d_pos > 0 and d_neg < 0)
    out["mdoc_sign_inverted"] = bool(d_pos < 0 and d_neg > 0)
    res["strip_check"] = out
    return out


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(prog="sfsc-prep-apoferritin")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.fsc import wedge_average as fa
    from sfsc_refine.pipelines import simulated_eman2 as fca
    from sfsc_refine.fsc import halfmap as hs
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    provenance.require_clean_tree(False)
    out, _ = oc.run_folder("apoferritin-prep")
    oc.write_provenance(str(out), [config.package_file(__file__)], dict(raw=RAW, work=WORK, outset=OUTSET, D=D, apix=APIX,
                                                                   half_angle=HALF_ANGLE, kv=KV, cs=CS, ac=AC))
    os.makedirs(WORK, exist_ok=True)
    log = str(out / "commands.log")
    res = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"))
    azim, org, tilt, rot = protomo()
    mt, mdef = mdoc()
    if not np.allclose(mt, tilt, atol=0.01):
        raise UserError("tomo3d.st.mdoc and series0015.tlt tilt angles differ")
    res["geometry"] = dict(azimuth=azim, n_views=len(tilt), tilt_range=[min(tilt), max(tilt)], rotation_range=[min(rot), max(rot)],
                           tilts=list(tilt), mdoc_defocus_um=mdef)
    write_geometry(WORK, azim, org, rot, tilt)
    sh(f"newstack -xform {WORK}/ali.xf -size {OX},{OY} -mode 2 {RAW}/tomo3d.st {WORK}/ali_bin1.st", log)

    gate_g1(WORK, log, res)
    print(f"[G1] median patch cc {res['G1']['patch_cc_median']:.3f} (min {res['G1']['patch_cc_min']:.3f})", flush=True)

    sc = strip_defocus(WORK, tilt, res)
    print("[strips]", {k: v for k, v in sc.items() if not k.startswith("views")}, flush=True)
    if sc["mdoc_sign_consistent"]:
        inv = ""
    elif sc["mdoc_sign_inverted"]:
        inv = " -InvertTiltAngles"
    else:
        raise SystemExit("strip test inconclusive: the two tilt directions disagree; stop and report")
    res["ctf_angles"] = "mdoc sign" + (" inverted (-InvertTiltAngles)" if inv else "")

    # Expected defocus: the zero-tilt strips. The mdoc's "Defocus" (2.4-3.0 um) is the microscope's lens reading, not the specimen
    # defocus (the strips give 3.7-4.3 um), and ctfplotter started from the mdoc value gives fits scattered from 1.4 to 64 um.
    expdef = 1000 * 0.5 * (sc["zero_left"]["defocus_um"] + sc["zero_right"]["defocus_um"])
    sh(f"ctfplotter -InputStack {WORK}/ali_bin1.st -AngleFile {WORK}/mdoc_sign.tlt{inv} -DefocusFile {WORK}/ctf.defocus "
       f"-AxisAngle 0 -PixelSize {APIX1 / 10:.3f} -Voltage {KV} -SphericalAberration {CS} -AmplitudeContrast {AC} "
       f"-ExpectedDefocus {expdef:.0f} -AutoFitRangeAndStep 20,4 -SaveAndExit", log)
    rows = [l.split() for l in open(f"{WORK}/ctf.defocus").read().splitlines()]
    res["ctfplotter_file_first_line"] = " ".join(rows[0]) if rows else ""
    fitted = [dict(view1=int(r[0]), view2=int(r[1]), a1=float(r[2]), a2=float(r[3]), defocus_nm=float(r[4]))
              for r in rows if len(r) >= 5 and float(r[4]) > 100]          # a version line (flags 0 0. 0. 0 3) has defocus 0
    res["ctfplotter"] = fitted
    near = [f["defocus_nm"] for f in fitted if abs(f["defocus_nm"] - expdef) <= 500]
    g2 = len(fitted) > 0 and len(near) >= 0.5 * len(fitted)
    used = float(np.median(near)) if near else float("nan")
    res["G2"] = dict(expected_from_zero_strips_nm=expdef, n_ranges=len(fitted), n_within_500nm=len(near), defocus_used_nm=used,
                     passed=bool(g2), rule="at least half of ctfplotter's 20-deg range fits within 0.5 um of the zero-tilt strips; "
                     "one defocus at the tilt axis for every view = their median (per-range fits jump to the second zero, ~2.2 um, "
                     "or fail at the extremes); ctfphaseflip applies the gradient across each view. Changed after the first run.")
    print(f"[G2] ctfplotter: {len(near)} of {len(fitted)} ranges within 0.5 um of {expdef:.0f} nm; defocus used {used:.0f} nm", flush=True)
    if not g2:
        raise SystemExit("G2 failed: fewer than half of ctfplotter's range fits agree with the zero-tilt strips")
    open(f"{WORK}/ctf_used.defocus", "w").write(f"1 {len(tilt)} {tilt[0]:.2f} {tilt[-1]:.2f} {used:.0f} 2\n")
    sh(f"ctfphaseflip -InputStack {WORK}/ali_bin1.st -OutputFileName {WORK}/flip_bin1.st -AngleFile {WORK}/mdoc_sign.tlt{inv} "
       f"-DefocusFile {WORK}/ctf_used.defocus -DefocusTol 200 -InterpolationWidth 15 -PixelSize {APIX1 / 10:.3f} -Voltage {KV} "
       f"-SphericalAberration {CS} -AmplitudeContrast {AC}", log)
    sh(f"newstack -bin {BIN} -mode 2 {WORK}/flip_bin1.st {WORK}/flip_bin2.st", log)
    # The output folder may be a FAT file system, where IMOD tilt fails writing past 2 GB ("File too large"), so the tomogram is
    # written in slabs of 330 tilt-axis rows (y), each 330 x 600 x 2060 floats = 1.6 GB
    nyb, chunk, slabs = OY // BIN, 330, []
    for y0 in range(0, nyb, chunk):
        y1 = min(nyb, y0 + chunk) - 1
        f = f"{WORK}/tomo_bin2_y{y0:04d}.mrc"
        sh(f"tilt -InputProjections {WORK}/flip_bin2.st -OutputFile {f} -TILTFILE {WORK}/recon.tlt -THICKNESS {THICK1 // BIN} "
           f"-RADIAL 0.35,0.035 -MODE 2 -SLICE {y0},{y1}", log)
        m = read(f, mmap=True)
        assert m.data.shape == (y1 - y0 + 1, THICK1 // BIN, OX // BIN), (f, m.data.shape)
        slabs.append((y0, y1, m))
    res["slabs"] = [[a, b] for a, b, _ in slabs]

    def box(ya, yb, za, zb, xa, xb):                     # (y, z, x) rows ya..yb-1 across slabs
        parts = [np.asarray(m.data[max(ya, a) - a:min(yb, b + 1) - a, za:zb, xa:xb]) for a, b, m in slabs if max(ya, a) < min(yb, b + 1)]
        return np.concatenate(parts, 0)

    # particles
    tbl = np.loadtxt(os.path.join(RAW, "non_adsorbed.tbl"))
    ny, nz, nx = nyb, THICK1 // BIN, OX // BIN
    h = D // 2
    os.makedirs(OUTSET, exist_ok=True)
    nums, centres, dropped, P = [], [], [], []
    for row in tbl:
        tag = int(row[0])
        x, y, z = [int(math.floor(2 * (v - 1) + 0.5 + 0.5)) for v in (row[23], row[24], row[25])]   # nearest voxel, halves up
        if not (h <= x < nx - h and h <= y < ny - h and h <= z < nz - h):
            dropped.append(tag)
            continue
        sub = box(y - h, y + h + 1, z - h, z + h + 1, x - h, x + h + 1).astype(np.float32).transpose(1, 0, 2)
        v = ((sub - sub.mean()) / (sub.std() + 1e-12)).astype(np.float32)
        P.append(v)
        nums.append(tag)
        centres.append([z, y, x])
    P = np.stack(P)
    for tag, v in zip(nums, P):
        write(os.path.join(OUTSET, f"particle_{tag}.mrc"), v, APIX)
    # wedge file: geometry.wedge_masks' analytic wedge at D = 49
    g = np.arange(D) - D // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    W = ((np.degrees(np.arctan2(np.abs(Z), np.abs(X))) <= HALF_ANGLE + 1e-9) & (np.sqrt(Z ** 2 + Y ** 2 + X ** 2) <= D / 2)).astype(np.float32)
    write(MASKFILE, W, APIX)
    np.save(os.path.join(OUTSET, "start_R.npy"), np.tile(np.eye(3), (len(nums), 1, 1)))

    # checks on the particles
    ps = np.zeros((D,) * 3)
    for v in P:
        ps += np.abs(np.fft.fftshift(np.fft.fftn(v))) ** 2
    ps /= len(P)
    R3 = np.sqrt(Z ** 2 + Y ** 2 + X ** 2)
    band = (R3 >= 4) & (R3 <= 20)
    perms = {"beam=axis0,tilt=axis1": (Z, X), "beam=axis0,tilt=axis2": (Z, Y), "beam=axis1,tilt=axis0": (Y, X),
             "beam=axis1,tilt=axis2": (Y, Z), "beam=axis2,tilt=axis0": (X, Y), "beam=axis2,tilt=axis1": (X, Z)}
    wedge_fit = {}
    for name, (b_ax, m_ax) in perms.items():
        best = None
        for ha in np.arange(30.0, 70.01, 1.0):
            inside = (np.degrees(np.arctan2(np.abs(b_ax), np.abs(m_ax))) <= ha) & band
            r = float(np.log(ps[inside].mean() / ps[band & ~inside].mean()))
            if best is None or r > best[1]:
                best = (float(ha), r)
        wedge_fit[name] = dict(best_half_angle=best[0], log_power_ratio_in_out=best[1])
    avg = P.mean(0)
    cz = (D - 1) / 2
    rr = np.rint(R3).astype(int)
    prof = np.bincount(rr.ravel(), weights=avg.ravel()) / np.bincount(rr.ravel())
    a2 = np.abs(avg - avg[R3 > 20].mean())
    com = [float((a2 * c).sum() / a2.sum() + cz) for c in (Z, Y, X)]
    hv = fca.halves(len(P))
    mask = W
    ev = fa.wedge_average(P, mask, np.tile(np.eye(3), (len(P), 1, 1)), hv["A"])
    od = fa.wedge_average(P, mask, np.tile(np.eye(3), (len(P), 1, 1)), hv["B"])
    f, r143, _ = hs.fsc_curve(ev, od, hs.soft_sphere(D))
    res["particles"] = dict(n_picks=int(len(tbl)), n_kept=len(nums), dropped_near_edge=dropped, box=D, apix=APIX,
                            tomogram_shape_yzx=[ny, nz, nx], wedge_fit=wedge_fit, radial_profile_of_plain_average=prof[:25].tolist(),
                            plain_average_centre_of_mass_zyx=com, box_centre=cz,
                            protein_sign_hint="shell darker than solvent if the profile dips near r ~ 5-7 voxels",
                            start_halfmap_fsc=[float(x) for x in f], start_fsc_0143_shell=int(r143))
    json.dump(dict(source="EMPIAR-10171 series0015 (tomo3d.st), own reconstruction (apoferritin_prep.py)", particles=nums, D=D,
                   apix=APIX, half_angle=HALF_ANGLE, mask="../apoferritin_bin2_wedge_mask_49.mrc", start="identity",
                   picks="non_adsorbed.tbl (Dynamo, bin 4, 1-based) -> bin 2: 2 (v - 1) + 0.5, rounded", centres_zyx_bin2=centres,
                   ctf=f"ctfphaseflip, one defocus {used:.0f} nm at the tilt axis (median of ctfplotter's agreeing range fits), " + res["ctf_angles"],
                   reconstruction="IMOD tilt WBP, bin 2, thickness 600, in slabs of 330 rows (vfat)",
                   run=str(out)), open(os.path.join(OUTSET, "manifest.json"), "w"), indent=1)
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    figures(out, res, P, avg, prof, ps)
    res.pop("_g1_slices", None)
    json.dump(res, open(out / "apoferritin_prep.json", "w"), indent=1, default=float)
    print("output ->", out, flush=True)


def figures(out, res, P, avg, prof, ps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(14, 9))
    a, b = res["_g1_slices"]
    ax[0, 0].imshow(a, cmap="gray"); ax[0, 0].set_title("deposited bin-4 tomogram, central z (low-pass)", fontsize=9)
    ax[0, 1].imshow(b, cmap="gray"); ax[0, 1].set_title(f"own bin-4 reconstruction (G1 median patch cc {res['G1']['patch_cc_median']:.2f})", fontsize=9)
    fz = [0.5 * (f["a1"] + f["a2"]) for f in res["ctfplotter"]]
    ax[0, 2].plot(fz, [f["defocus_nm"] / 1000 for f in res["ctfplotter"]], "o-", ms=3, label="ctfplotter")
    ax[0, 2].plot(res["geometry"]["tilts"], res["geometry"]["mdoc_defocus_um"], "s", ms=3, label="SerialEM mdoc")
    ax[0, 2].set_xlabel("tilt angle (deg)"); ax[0, 2].set_ylabel("defocus (um)"); ax[0, 2].legend(fontsize=8)
    ax[0, 2].set_title("defocus per tilt", fontsize=9)
    c = (D - 1) // 2
    for k, (sl, name) in enumerate(((avg[c], "plain average, central z (beam)"), (avg[:, c], "plain average, central y (tilt axis)"))):
        ax[1, k].imshow(sl, cmap="gray"); ax[1, k].set_title(name, fontsize=9)
    ax[1, 2].plot(np.arange(len(prof[:25])) * APIX, prof[:25], "o-", ms=3)
    ax[1, 2].axhline(0, color="k", lw=0.6)
    ax[1, 2].set_xlabel("radius (A)"); ax[1, 2].set_ylabel("plain average (z-scored units)")
    ax[1, 2].set_title(f"radial profile; {res['particles']['n_kept']} particles", fontsize=9)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(out / f"fig-apoferritin-prep.{ext}", dpi=110)
    json.dump(dict(defocus_tilt_deg=fz, defocus_nm=[f["defocus_nm"] for f in res["ctfplotter"]], radial_profile=list(map(float, prof[:25])),
                   radius_A=[float(x) for x in np.arange(25) * APIX]), open(out / "fig-apoferritin-prep.json", "w"))


if __name__ == "__main__":
    main()
