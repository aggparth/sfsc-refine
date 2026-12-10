#!/usr/bin/env python3
"""Checks of the real data sets before any alignment run, plus the file readers and helpers the data-preparation modules share.

Read-only: nothing under the setting `source_data` is written. Inputs, all under `source_data`:

  ribosome   Pre-Aligned_Ribosome_Data: the top 500 of ~3800 pre-aligned 80S ribosomes (Khoshouei et al. 2017), 2.62 A per
             voxel, cropped from 192^3 to 122^3, one mask each (masks_top_500). Source description: Singla, White, Stevens &
             Alber 2021, J. Struct. Biol. 213:107727, Sec. 2.1.2.
  originals  original_500: 500 .em volumes of 192^3, stamped 2.62 A (a 160^3 crop of them is too). The data folder's readme calls
             them GroEL, but their numbers run 20-3849 as the ribosomes' do and they come from the ribosome particle list.
             Read as read_em does (float32 after a 512-byte header, central box) and cropped to the central 122^3 (CROP).
  groel      GroEL: 786 GroEL14 / GroEL14-GroES7 particles of 32^3, labelled 6 A per voxel (APIX here; data_prep.groel uses the
             measured 12 A), PyTom-aligned with 7-fold symmetry, one mask each (rotated_masks_mrc_binarize)

Per set, F = fftshift(fftn(particle)), shells s = round(|k|) about D//2:
  masks      fraction of ones, mean disagreement of two masks (200 random pairs), Friedel symmetry about D//2
  own mask   per particle, the fraction of its power in shells 3 to D/2 - 2 inside its own mask against the mean over 20 other
             masks; "own wins" when higher (a test that each mask belongs to its particle)
  aligned?   two half maps (by sorted particle number, alternating) at the poses as stored (identity): the mask-weighted mean
             sum M F / sum M (plain mean for the originals, which have no masks), and their Fourier shell correlation (FSC) per
             shell; FSC 0.143 and 0.5 reported in A (d = D * apix / s)
  wedge      the sum over particles of the power normalised per shell, on the three central planes; per plane the median of its
             weakest 30-degree sector over the median of the plane (1: no wedge; well below 1: one common wedge)
  pairing    (ribosome, originals) the particle numbers present in both: the spherically averaged log power spectrum, which
             rotation and shift do not change, correlated with the same number's and with 20 other numbers'
  symmetry   (groel) the correlation of the identity average with itself turned by 360/n about each array axis, n = 6, 7, 8

Helpers used by data_prep.ribosome, groel, groel_mask, ribosome_1400 and ribosome_flip: num, read_mrc, read_em, write_mrc,
lowpass, res_at, shells, ft and the input paths RIBO_P, RIBO_M, ORIG, GROEL_P, GROEL_M.

    python -m sfsc_refine.data_prep.checks
Output: a run folder real-data-check: real_data_check.json, average_<set>.mrc, fig-real-data-check.png/pdf/json
(the figure's slices are low-pass filtered at each set's FSC 0.143 resolution, the originals at the ribosome's).
"""
import json
import os
import re
import time

import numpy as np
from sfsc_refine import config
from sfsc_refine.utils.errors import program

DATA = config.get("source_data")
RIBO_P, RIBO_M = f"{DATA}/Pre-Aligned_Ribosome_Data/particles_top_500", f"{DATA}/Pre-Aligned_Ribosome_Data/masks_top_500"
ORIG = f"{DATA}/original_500"
GROEL_P, GROEL_M = f"{DATA}/GroEL/all_rotated_mrc", f"{DATA}/GroEL/rotated_masks_mrc_binarize"
APIX = dict(ribosome=2.62, originals=2.62, groel=6.0)
CROP = 122


def num(f):
    return int(re.search(r"(\d+)", os.path.basename(f)).group(1))


def read_mrc(p):
    import mrcfile
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mrcfile.open(p, permissive=True) as m:
            return np.asarray(m.data, dtype=np.float32)


def read_em(p, D=192):
    """Reads an .em volume: float32 after a 512-byte header, (D, D, D)."""
    a = np.fromfile(p, dtype=np.float32, offset=512)
    assert a.size == D ** 3, (p, a.size)
    return a.reshape(D, D, D)


def crop(v, n):
    s = (v.shape[0] - n) // 2
    return v[s:s + n, s:s + n, s:s + n]


def shells(D):
    g = np.arange(D) - D // 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    return np.rint(np.sqrt(Z ** 2 + Y ** 2 + X ** 2)).astype(int)


def ft(v):
    return np.fft.fftshift(np.fft.fftn(v))


def fsc(A, B, S):
    n = A.shape[0] // 2
    num_ = np.bincount(S.ravel(), (A * np.conj(B)).real.ravel(), minlength=n + 1)[1:n]
    da = np.bincount(S.ravel(), (np.abs(A) ** 2).ravel(), minlength=n + 1)[1:n]
    db = np.bincount(S.ravel(), (np.abs(B) ** 2).ravel(), minlength=n + 1)[1:n]
    return num_ / np.sqrt(da * db + 1e-300)


def res_at(f, D, apix, t):
    """d (A) at the last shell before the FSC first drops below t; None if it is below t at shell 1."""
    below = np.nonzero(f < t)[0]
    s = len(f) if below.size == 0 else int(below[0])            # shells 1..s stay above t
    return None if s == 0 else round(D * apix / s, 1)


def wedge_depth(Psum, S):
    """Per central plane (axis held at 0): median power of the weakest 30-degree sector / median of the plane, shells 5 to
    D/2 - 5."""
    D = Psum.shape[0]
    c = D // 2
    out = {}
    for ax, name in ((0, "plane axis0=0"), (1, "plane axis1=0"), (2, "plane axis2=0")):
        pl = np.take(Psum, c, axis=ax)
        sl = np.take(S, c, axis=ax)
        g = np.arange(D) - c
        U, V = np.meshgrid(g, g, indexing="ij")
        ang = np.degrees(np.arctan2(V, U)) % 180
        ok = (sl >= 5) & (sl <= D // 2 - 5)
        med = np.median(pl[ok])
        starts = list(range(0, 180, 15))
        sect = [np.median(pl[ok & (((ang - a) % 180) < 30)]) for a in starts]
        k = int(np.argmin(sect))
        out[name] = dict(weakest_sector_over_median=round(float(sect[k] / med), 3), weakest_sector_start_deg=starts[k])
    return out


def norm_power(F, S, n):
    P = np.abs(F) ** 2
    m = np.bincount(S.ravel(), P.ravel(), minlength=n + 1)[: n + 1] / np.maximum(np.bincount(S.ravel(), minlength=n + 1)[: n + 1], 1)
    return P / np.maximum(m[np.minimum(S, n)], 1e-30)


def radial_logspec(F, S, n):
    P = np.abs(F) ** 2
    r = np.bincount(S.ravel(), P.ravel(), minlength=n + 1)[1:n] / np.maximum(np.bincount(S.ravel(), minlength=n + 1)[1:n], 1)
    x = np.log(r + 1e-30)
    return (x - x.mean()) / (x.std() + 1e-30)


def mask_stats(M, rng):
    n, D = len(M), M.shape[1]
    idx = (D - np.arange(D)) % D                               # -k about D//2 for an fftshifted array of even D
    fr = [float((m == m[np.ix_(idx, idx, idx)]).mean()) for m in M[:20]]
    pairs = rng.integers(0, n, (200, 2))
    dis = [float((M[a] != M[b]).mean()) for a, b in pairs if a != b]
    return dict(fraction_ones=round(float(M.mean()), 4), mean_disagreement_two_masks=round(float(np.mean(dis)), 4),
                friedel_symmetric_fraction=round(float(np.mean(fr)), 4), identical_to_first=int(sum((m == M[0]).all() for m in M)))


def particle_set(name, files, mfiles, reader, rng, crop_to=None):
    """Streams the particles once: half sums, the normalised power sum, radial spectra, and the own-mask test."""
    t0 = time.time()
    v0 = reader(files[0])
    v0 = crop(v0, crop_to) if crop_to else v0
    D = v0.shape[0]
    n = D // 2
    S = shells(D)
    M = None
    if mfiles is not None:
        M = np.stack([read_mrc(f) >= 0.5 for f in mfiles])
    band = (S >= 3) & (S <= n - 2)
    num_ = {h: np.zeros((D,) * 3, complex) for h in (0, 1)}
    den = {h: np.zeros((D,) * 3) for h in (0, 1)}
    Psum = np.zeros((D,) * 3)
    spec, own, others = [], [], []
    for i, f in enumerate(files):
        v = reader(f)
        v = crop(v, crop_to) if crop_to else v
        F = ft(v.astype(np.float64))
        h = i % 2
        if M is not None:
            num_[h] += M[i] * F
            den[h] += M[i]
            Pb = (np.abs(F) ** 2 * band).ravel()
            tot = Pb.sum()
            js = rng.choice([j for j in range(len(files)) if j != i], 20, replace=False)
            own.append(float(M[i].ravel() @ Pb / tot))
            others.append(float(np.mean(M[js].reshape(len(js), -1) @ Pb) / tot))
        else:
            num_[h] += F
            den[h] += 1.0
        Psum += norm_power(F, S, n)
        spec.append(radial_logspec(F, S, n))
    A = {h: num_[h] / np.maximum(den[h], 1e-9) for h in (0, 1)}
    f_ = fsc(A[0], A[1], S)
    avg = np.fft.ifftn(np.fft.ifftshift((num_[0] + num_[1]) / np.maximum(den[0] + den[1], 1e-9))).real
    out = dict(n=len(files), D=D, apix=APIX[name], fsc=[round(float(x), 4) for x in f_],
               res_0143_A=res_at(f_, D, APIX[name], 0.143), res_05_A=res_at(f_, D, APIX[name], 0.5),
               nyquist_A=round(2 * APIX[name], 2), nyquist_binned2_A=round(4 * APIX[name], 2), wedge=wedge_depth(Psum, S),
               seconds=round(time.time() - t0))
    if M is not None:
        own, others = np.array(own), np.array(others)
        out["masks"] = mask_stats(M, rng)
        out["own_mask"] = dict(own_wins=round(float((own > others).mean()), 3), own_median=round(float(np.median(own)), 4),
                               others_median=round(float(np.median(others)), 4))
        msum = M.sum(0).astype(float)
        out["mask_sum_wedge"] = wedge_depth(msum + 1e-9, S)
    return out, avg, Psum, np.array(spec), (M.sum(0) if M is not None else None)


def lowpass(v, D, apix, res_A, width=2):
    """v low-pass filtered at res_A (shell s0 = D * apix / res_A) with a raised-cosine edge of `width` shells; for display."""
    S = shells(D)
    s0 = D * apix / res_A
    t = np.clip((S - s0) / width + 0.5, 0, 1)
    return np.fft.ifftn(np.fft.ifftshift(ft(v) * (0.5 + 0.5 * np.cos(np.pi * t)))).real


def write_mrc(path, v, apix):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(v, dtype=np.float32))
        m.voxel_size = apix


def symmetry(avg, apix):
    from scipy.ndimage import rotate
    D = avg.shape[0]
    g = np.arange(D) - (D - 1) / 2
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    sph = (Z ** 2 + Y ** 2 + X ** 2) <= (D / 2 - 2) ** 2
    a = avg - avg[sph].mean()
    out = {}
    for axes, name in (((1, 2), "about axis 0"), ((0, 2), "about axis 1"), ((0, 1), "about axis 2")):
        out[name] = {}
        for k in (6, 7, 8):
            b = rotate(a, 360.0 / k, axes=axes, reshape=False, order=1)
            out[name][f"C{k}"] = round(float(np.corrcoef(a[sph], b[sph])[0, 1]), 3)
    return out


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(prog="sfsc-data-checks")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    from sfsc_refine.utils.figures import SLOT, plt_style
    provenance.require_clean_tree(False)
    out, _ = oc.run_folder("real-data-check")
    oc.write_provenance(str(out), [config.package_file(__file__)], dict(data=DATA, crop=CROP, apix=APIX))
    rng = np.random.default_rng(4112026)
    res, maps, psums, specs, msums = {}, {}, {}, {}, {}
    rp = sorted((os.path.join(RIBO_P, f) for f in os.listdir(RIBO_P)), key=num)
    rm = [os.path.join(RIBO_M, f"mask_{num(f)}.mrc") for f in rp]
    res["ribosome"], maps["ribosome"], psums["ribosome"], specs["ribosome"], msums["ribosome"] = particle_set("ribosome", rp, rm, read_mrc, rng)
    print("ribosome:", json.dumps({k: v for k, v in res["ribosome"].items() if k != "fsc"}), flush=True)
    op = sorted((os.path.join(ORIG, f) for f in os.listdir(ORIG)), key=num)
    res["originals"], maps["originals"], psums["originals"], specs["originals"], _ = particle_set("originals", op, None, read_em, rng, crop_to=CROP)
    print("originals:", json.dumps({k: v for k, v in res["originals"].items() if k != "fsc"}), flush=True)
    gp = sorted((os.path.join(GROEL_P, f) for f in os.listdir(GROEL_P)), key=num)
    gm = [os.path.join(GROEL_M, f"mask_{num(f)}.mrc") for f in gp]
    res["groel"], maps["groel"], psums["groel"], specs["groel"], msums["groel"] = particle_set("groel", gp, gm, read_mrc, rng)
    res["groel"]["symmetry_of_average"] = symmetry(maps["groel"], APIX["groel"])
    print("groel:", json.dumps({k: v for k, v in res["groel"].items() if k != "fsc"}), flush=True)
    # pairing: the numbers in both the ribosome set and the originals
    rn, on = [num(f) for f in rp], [num(f) for f in op]
    common = sorted(set(rn) & set(on))
    ri, oi = {k: i for i, k in enumerate(rn)}, {k: i for i, k in enumerate(on)}
    same, other, best = [], [], []
    for k in common:
        a = specs["originals"][oi[k]]
        c_same = float(np.corrcoef(a, specs["ribosome"][ri[k]])[0, 1])
        js = rng.choice([j for j in range(len(rn)) if rn[j] != k], 20, replace=False)
        c_oth = [float(np.corrcoef(a, specs["ribosome"][j])[0, 1]) for j in js]
        same.append(c_same); other.append(np.median(c_oth)); best.append(c_same > max(c_oth))
    res["pairing"] = dict(numbers_in_both=len(common), same_number_median_corr=round(float(np.median(same)), 4),
                          other_numbers_median_corr=round(float(np.median(other)), 4), same_beats_all_20_others=round(float(np.mean(best)), 3))
    print("pairing:", json.dumps(res["pairing"]), flush=True)
    (out / "real_data_check.json").write_text(json.dumps(res, indent=1))
    for name in maps:                                          # the averages at the stored poses, for ChimeraX
        write_mrc(out / f"average_{name}.mrc", maps[name], APIX[name])
    # figure
    plt = plt_style()
    fig, axs = plt.subplots(3, 4, figsize=(17, 12.4))
    data = {}
    ax = axs[0, 0]
    for name, col in (("ribosome", SLOT[0]), ("originals", SLOT[1]), ("groel", SLOT[2])):
        r = res[name]
        s = np.arange(1, len(r["fsc"]) + 1)
        x = s / (r["D"] * r["apix"])
        ax.plot(x, r["fsc"], color=col, lw=1.4, label=f"{name} (D {r['D']}, {r['apix']} A/voxel)")
        data[f"fsc_{name}"] = dict(inv_A=x.tolist(), fsc=r["fsc"])
    ax.axhline(0.143, color="0.5", lw=0.8, ls="--"); ax.axhline(0.5, color="0.7", lw=0.8, ls=":")
    ax.axvline(1 / (4 * APIX["ribosome"]), color=SLOT[0], lw=0.8, ls="-.", label="ribosome Nyquist after binning by 2")
    ax.set_xlabel("spatial frequency (1/A)"); ax.set_ylabel("half-map FSC at the stored poses")
    ax.set_title("(a) are they aligned? half-map FSC", loc="left", fontsize=10); ax.legend(fontsize=7)
    for j, name in enumerate(("ribosome", "originals", "groel")):
        lp = res["ribosome" if name == "originals" else name]["res_0143_A"]   # the originals at the ribosome's band
        m = lowpass(maps[name], maps[name].shape[0], APIX[name], lp)
        c = m.shape[0] // 2
        for row, (sl, view) in enumerate(((m[c], "plane axis0 = centre"), (m[:, c, :], "plane axis1 = centre"))):
            ax = axs[row * 2, j + 1] if row == 0 else axs[2, j]
            ax.imshow(sl, cmap="gray"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"({'bcd'[j] if row == 0 else 'ijk'[j]}) {name}: average, low-pass {lp:.0f} A, {view}", loc="left", fontsize=9)
            data[f"slice_{name}_{'axis0' if row == 0 else 'axis1'}"] = sl.tolist()
    for j, name in enumerate(("originals", "ribosome", "groel")):
        ax = axs[1, j]
        P = psums[name]
        c = P.shape[0] // 2
        ax.imshow(np.log(np.take(P, c, axis=1) + 1e-3), cmap="viridis"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"({'efg'[j]}) {name}: summed normalised power, plane axis1 = 0", loc="left", fontsize=9)
        data[f"power_plane_{name}"] = np.take(P, c, axis=1).tolist()
    ax = axs[1, 3]
    m = msums["ribosome"]
    c = m.shape[0] // 2
    ax.imshow(np.take(m, c, axis=1), cmap="viridis"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(h) ribosome: sum of the 500 masks, plane axis1 = 0", loc="left", fontsize=9)
    data["mask_sum_plane_ribosome"] = np.take(m, c, axis=1).tolist()
    axs[2, 3].axis("off")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig-real-data-check.{ext}", dpi=150)
    (out / "fig-real-data-check.json").write_text(json.dumps(data))
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
