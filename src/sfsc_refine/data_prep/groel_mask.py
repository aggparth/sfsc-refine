#!/usr/bin/env python3
"""GroEL: which rotation of the mask fits each subtomogram's Fourier transform best.

Reads the GroEL folder under the setting `source_data` (read only). The stored masks do not belong to their particles (a
particle's own mask has more of its power than other masks in none of the 786 cases), so each particle's wedge orientation is
fitted from its data.

The mask shape: the stored masks are rotated single-axis wedges of about 73% of each shell (a double-wedge fit gave
intersection over union (IoU) 0.89, alpha 66 deg, radius 14), so the model is geometry.wedge_masks' analytic wedge with
ALPHA = 66 deg: W_Q(xi) = [atan2(|eta_0|, |eta_2|) <= ALPHA], eta = Q xi, eta_0 the beam, eta_1 the tilt axis. A rotation is
a beam direction b (a line: 1500 points on a hemisphere, about 3 deg apart) and a tilt-axis angle psi about it (4-deg steps):
67,500 candidates.

  fit         per particle, its power |F|^2 divided by the shell mean (shells BAND = 2-13; the data carry signal to about
              16 A = shell 12, the masks reach shell 14-15), averaged in 3000 direction bins (a Fibonacci sphere, each voxel to
              its nearest direction); the score of a candidate is the mean normalised power inside W_Q (mask and power correlate
              most where the mask holds the most power, every candidate having the same fill). Best = the fit.
  consistency the fit from shells 2-7 against the fit from shells 8-13: the angle between their beam lines and between their
              tilt-axis lines (the wedge does not change when an axis changes sign)
  stored      each stored mask's own orientation fitted the same way (agreement of W_Q with the mask's fraction of ones per
              direction), the IoU of that model with the mask, and the angle between the stored mask's beam and the data's;
              all 48 signed axis permutations G applied to the stored masks' orientations, counted where they come within 10
              deg of the data fit (a convention error would show as one G that fits most particles)
  held out    the fit from shells 2-7 tested on shells 8-13: the mean normalised power inside the particle's own fitted mask
              against 20 other particles' fitted masks (own wins when higher), and the same for the stored masks
  maps        half-map Fourier shell correlation (FSC; alternating particles in data_config order, stored poses): wedge-weighted
              means sum M F / sum M with no masks (M = 1), the stored masks, and the fitted masks (W_Q at full resolution, radius 15)

Helpers: fib (Fibonacci sphere), frames (candidate frames Q), inside (W_Q at directions), line_angle (angle between lines).
Output: a run folder groel-mask-fit: groel_mask_fit.json, fitted_Q.npy, stored_mask_Q.npy,
fig-groel-mask-fit.png/pdf/json (data_prep.groel reads the two .npy files).

    python -m sfsc_refine.data_prep.groel_mask
"""
import json
import os
import time

import numpy as np

from sfsc_refine import config
from sfsc_refine.data_prep import checks as rdc
from sfsc_refine.utils.errors import program

G_DIR = os.path.join(config.get("source_data"), "GroEL")
ALPHA = 66.0
BAND = (2, 13)
N_DIR, N_B, PSI_STEP = 3000, 1500, 4.0
APIX = 6.0


def fib(n, hemi=False):
    i = np.arange(n) + 0.5
    z = 1 - (i / n) * (1 if hemi else 2)
    r = np.sqrt(1 - z * z)
    ph = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([z, r * np.cos(ph), r * np.sin(ph)], 1)        # (n, 3) in array-axis order (0, 1, 2)


def frames(B, psis):
    """Q rows (b, t, c) for every beam b and tilt angle psi: (len(B) * len(psis), 3, 3), right-handed."""
    out = []
    for b in B:
        a = np.array([0.0, 1.0, 0.0]) if abs(b[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        e1 = np.cross(b, a); e1 /= np.linalg.norm(e1)
        e2 = np.cross(b, e1)
        for p in psis:
            t = np.cos(p) * e1 + np.sin(p) * e2
            out.append(np.stack([b, t, np.cross(b, t)]))
    return np.array(out)


def inside(Q, d):
    """W_Q at unit directions d (m, 3): (k, m) bool for k frames."""
    e0 = np.abs(np.einsum("kj,mj->km", Q[:, 0], d))
    e2 = np.abs(np.einsum("kj,mj->km", Q[:, 2], d))
    return np.degrees(np.arctan2(e0, e2)) <= ALPHA


def line_angle(u, v):
    return np.degrees(np.arccos(np.clip(np.abs((u * v).sum(-1)), 0, 1)))


from sfsc_refine.utils.cli import Options                       # noqa: E402

# every option main reads (tests/cpu/test_cli.py checks this); anything else stops the program
OPTIONS = Options(prog="sfsc-prep-groel-mask")


@program
def main():
    from sfsc_refine.utils.cli import exit_if_help
    exit_if_help(__doc__)                     # -h / --help: print the module's description and stop
    OPTIONS.check()                           # stops on an unknown or malformed option
    from sfsc_refine.objective import shell_sfsc as oc
    from sfsc_refine.utils import provenance as provenance
    from itertools import permutations, product
    from sfsc_refine.utils.figures import SLOT, plt_style
    provenance.require_clean_tree(False)
    out, _ = oc.run_folder("groel-mask-fit")
    oc.write_provenance(str(out), [config.package_file(__file__), "data_prep/checks.py"], dict(alpha=ALPHA, band=BAND, n_dir=N_DIR, n_b=N_B, psi_step=PSI_STEP))
    t0 = time.time()
    cfg = json.load(open(os.path.join(G_DIR, "data_config.json")))
    names = [os.path.basename(r["subtomogram"]) for r in cfg]
    labels = np.array([r["cluster_label"] for r in cfg])
    P = np.stack([rdc.read_mrc(os.path.join(G_DIR, "all_rotated_mrc", f)) for f in names]).astype(np.float64)
    M = np.stack([rdc.read_mrc(os.path.join(G_DIR, "rotated_masks_mrc_binarize", f.replace("particle_", "mask_"))) >= 0.5 for f in names])
    n, D = P.shape[0], P.shape[1]
    S = rdc.shells(D)
    F = np.fft.fftshift(np.fft.fftn(P, axes=(1, 2, 3)), axes=(1, 2, 3))
    pw = np.abs(F) ** 2
    cnt = np.bincount(S.ravel(), minlength=D)
    mean_sh = np.stack([np.bincount(S.ravel(), pw[i].ravel(), minlength=D) / np.maximum(cnt, 1) for i in range(n)])
    pn = pw / np.maximum(mean_sh[:, np.minimum(S, D - 1)], 1e-30)                     # normalised power
    g = np.arange(D) - D // 2
    xi = np.stack(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T.astype(float)
    r = np.sqrt((xi ** 2).sum(1))
    dirs = fib(N_DIR)
    bands = {"full": (S.ravel() >= BAND[0]) & (S.ravel() <= BAND[1]), "low": (S.ravel() >= 2) & (S.ravel() <= 7),
             "high": (S.ravel() >= 8) & (S.ravel() <= 13)}
    vox = bands["full"] | bands["low"] | bands["high"]
    u = xi[vox] / r[vox, None]
    bin_of = np.empty(len(r), int); bin_of[:] = -1
    bin_of[vox] = np.argmax(u @ dirs.T, 1)
    Qc = frames(fib(N_B, hemi=True), np.radians(np.arange(0, 180, PSI_STEP)))
    Wc = inside(Qc, dirs).astype(np.float32)                                            # (k, N_DIR)
    print(f"{n} particles, {len(Qc)} candidate rotations [{time.time() - t0:.0f} s]", flush=True)

    def profiles(vals, band):
        sel = band & (bin_of >= 0)
        c = np.bincount(bin_of[sel], minlength=N_DIR).astype(float)
        prof = np.stack([np.bincount(bin_of[sel], v.ravel()[sel], minlength=N_DIR) for v in vals]).astype(np.float32)
        return prof, c.astype(np.float32)

    def fit(vals, band):
        prof, c = profiles(vals, band)                                                   # sums per direction, voxel counts
        num = prof @ Wc.T                                                                # (n, k)
        den = c @ Wc.T
        sc = num / np.maximum(den, 1)
        k = np.argmax(sc, 1)
        srt = np.sort(sc, 1)
        return Qc[k], sc[np.arange(len(k)), k], srt[:, -1] - np.median(sc, 1)

    res = {}
    Qf, sf, margin = fit(pn, bands["full"])
    Ql, _, _ = fit(pn, bands["low"])
    Qh, _, _ = fit(pn, bands["high"])
    beam_c, tilt_c = line_angle(Ql[:, 0], Qh[:, 0]), line_angle(Ql[:, 1], Qh[:, 1])
    res["consistency_low_vs_high"] = dict(beam_median_deg=round(float(np.median(beam_c)), 1), tilt_median_deg=round(float(np.median(tilt_c)), 1),
                                          beam_within_10deg=round(float((beam_c <= 10).mean()), 3), tilt_within_15deg=round(float((tilt_c <= 15).mean()), 3))
    ax0 = np.array([1.0, 0, 0])
    beam_to_ax0 = line_angle(Qf[:, 0], ax0[None])
    res["fitted_beam_from_axis0"] = dict(median_deg=round(float(np.median(beam_to_ax0)), 1), within_15deg=round(float((beam_to_ax0 <= 15).mean()), 3),
                                         within_30deg=round(float((beam_to_ax0 <= 30).mean()), 3))
    print(json.dumps(res), f"[{time.time() - t0:.0f} s]", flush=True)
    # the stored masks' own orientations
    Mf = M.astype(float)
    prof_m, c_m = profiles(Mf, bands["full"])
    frac = prof_m / np.maximum(c_m, 1)                                                   # fraction of ones per direction
    B1 = ((1 - frac) * c_m).astype(np.float32)
    agree = (frac * c_m).astype(np.float32) @ Wc.T + B1.sum(1, keepdims=True) - B1 @ Wc.T  # ones inside + zeros outside, (n, k)
    Qm = Qc[np.argmax(agree, 1)]
    full = bands["full"]
    pts_full = xi[full] / r[full, None]
    iou = []
    for i in range(n):
        w = inside(Qm[i:i + 1], pts_full)[0]
        m = M[i].ravel()[full]
        iou.append((w & m).sum() / max((w | m).sum(), 1))
    beam_md = line_angle(Qm[:, 0], Qf[:, 0])
    res["stored_masks"] = dict(model_iou_median=round(float(np.median(iou)), 3), beam_vs_data_median_deg=round(float(np.median(beam_md)), 1),
                               beam_vs_data_within_10deg=round(float((beam_md <= 10).mean()), 3),
                               mask_beam_from_axis0_median_deg=round(float(np.median(line_angle(Qm[:, 0], ax0[None]))), 1))
    best = []
    for perm in permutations(range(3)):
        for sg in product((1, -1), repeat=3):
            G = np.zeros((3, 3))
            for a, (p, s) in enumerate(zip(perm, sg)):
                G[a, p] = s
            for side in ("left", "right"):
                Qg = np.einsum("ij,njk->nik", G, Qm) if side == "left" else np.einsum("nij,jk->nik", Qm, G)
                ok = (line_angle(Qg[:, 0], Qf[:, 0]) <= 10) & (line_angle(Qg[:, 1], Qf[:, 1]) <= 15)
                best.append((float(ok.mean()), side, perm, sg))
    best.sort(reverse=True)
    res["stored_masks"]["best_axis_transform"] = dict(fraction_within=round(best[0][0], 3), side=best[0][1], perm=list(best[0][2]),
                                                      signs=list(best[0][3]), second=round(best[1][0], 3))
    print(json.dumps(res["stored_masks"]), f"[{time.time() - t0:.0f} s]", flush=True)
    # held out: fit on shells 2-7, test on 8-13
    rng = np.random.default_rng(4112026)
    hi = bands["high"]
    pts = xi[hi] / r[hi, None]
    Wl = inside(Ql, pts)                                                                 # (n, m) fitted masks on the test shells
    test = pn.reshape(n, -1)[:, hi]
    own = (test * Wl).sum(1) / np.maximum(Wl.sum(1), 1)
    oth = np.array([np.mean([(test[i] * Wl[j]).sum() / max(Wl[j].sum(), 1) for j in rng.choice([x for x in range(n) if x != i], 20, replace=False)])
                    for i in range(n)])
    Ms = M.reshape(n, -1)[:, hi]
    own_s = (test * Ms).sum(1) / np.maximum(Ms.sum(1), 1)
    oth_s = np.array([np.mean([(test[i] * Ms[j]).sum() / max(Ms[j].sum(), 1) for j in rng.choice([x for x in range(n) if x != i], 20, replace=False)])
                      for i in range(n)])
    res["held_out_shells_8_13"] = dict(fitted_own_wins=round(float((own > oth).mean()), 3), fitted_own_median=round(float(np.median(own)), 3),
                                       fitted_others_median=round(float(np.median(oth)), 3), stored_own_wins=round(float((own_s > oth_s).mean()), 3),
                                       by_label={int(l): round(float((own > oth)[labels == l].mean()), 3) for l in np.unique(labels)})
    print(json.dumps(res["held_out_shells_8_13"]), f"[{time.time() - t0:.0f} s]", flush=True)
    # maps: half-map FSC with no masks, the stored masks, the fitted masks
    rad15 = (r <= 15).reshape((D,) * 3)
    curves = {}
    for name, Mk in (("no masks", None), ("stored masks", M), ("fitted masks", None)):
        num = {0: 0, 1: 0}; den = {0: 0, 1: 0}
        for i in range(n):
            if name == "no masks":
                m = 1.0
            elif name == "stored masks":
                m = M[i]
            else:
                m = (inside(Qf[i:i + 1], np.where(r[:, None] > 0, xi / np.maximum(r[:, None], 1e-9), 0))[0].reshape((D,) * 3) & rad15) | (S == 0)
            h = i % 2
            num[h] = num[h] + m * F[i]; den[h] = den[h] + m
        A0, B0 = num[0] / np.maximum(den[0], 1e-9), num[1] / np.maximum(den[1], 1e-9)
        f = rdc.fsc(A0, B0, S)
        curves[name] = f
        res.setdefault("fsc", {})[name] = dict(fsc=[round(float(x), 4) for x in f], res_0143_A=rdc.res_at(f, D, APIX, 0.143), res_05_A=rdc.res_at(f, D, APIX, 0.5))
    print(json.dumps({k: {kk: v[kk] for kk in ("res_0143_A", "res_05_A")} for k, v in res["fsc"].items()}), f"[{time.time() - t0:.0f} s]", flush=True)
    res["by_label_counts"] = {int(l): int((labels == l).sum()) for l in np.unique(labels)}
    np.save(out / "fitted_Q.npy", Qf)
    np.save(out / "stored_mask_Q.npy", Qm)
    (out / "groel_mask_fit.json").write_text(json.dumps(res, indent=1))
    # figure
    plt = plt_style()
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    data = {}
    for j, (Q, title) in enumerate(((Qf, "(a) beam of the best mask rotation, from the data"), (Qm, "(b) beam of each stored mask"))):
        ax = axs[0, j]
        b = Q[:, 0] * np.sign(Q[:, 0, 0:1] + 1e-12)
        th = np.degrees(np.arccos(np.clip(np.abs(b[:, 0]), 0, 1)))
        ph = np.degrees(np.arctan2(b[:, 2], b[:, 1]))
        for l in np.unique(labels):
            ax.scatter(ph[labels == l], th[labels == l], s=6, color=SLOT[int(l)], alpha=0.6, label=f"label {l}")
        ax.set_xlabel("azimuth about axis 0 (deg)"); ax.set_ylabel("angle from array axis 0 (deg)"); ax.set_ylim(0, 90)
        ax.set_title(title, loc="left", fontsize=10); ax.legend(fontsize=7)
        data[f"beam_{'fit' if j == 0 else 'stored'}"] = dict(azimuth=ph.tolist(), from_axis0=th.tolist())
    ax = axs[0, 2]
    ax.hist(beam_c, bins=30, color=SLOT[0], alpha=0.7, label="beam: shells 2-7 vs 8-13")
    ax.hist(beam_md, bins=30, color=SLOT[1], alpha=0.7, label="beam: stored mask vs data fit")
    ax.set_xlabel("angle between beam lines (deg)"); ax.set_ylabel("particles"); ax.legend(fontsize=7)
    ax.set_title("(c) consistency, and the stored masks against the data", loc="left", fontsize=10)
    data["hist"] = dict(low_vs_high=beam_c.tolist(), stored_vs_fit=beam_md.tolist())
    ax = axs[1, 0]
    x = np.arange(1, len(curves["no masks"]) + 1) / (D * APIX)
    for i, (k, f) in enumerate(curves.items()):
        ax.plot(x, f, color=SLOT[i], lw=1.5, label=k)
        data[f"fsc_{k}"] = [float(v) for v in f]
    ax.axhline(0.143, color="0.5", lw=0.8, ls="--"); ax.set_xlabel("spatial frequency (1/A)"); ax.set_ylabel("half-map FSC")
    ax.set_title("(d) half-map FSC at the stored poses", loc="left", fontsize=10); ax.legend(fontsize=7)
    ax = axs[1, 1]
    vals = [res["held_out_shells_8_13"]["fitted_own_wins"], res["held_out_shells_8_13"]["stored_own_wins"]]
    ax.bar(["fitted masks", "stored masks"], vals, color=[SLOT[2], SLOT[1]])
    ax.axhline(0.5, color="0.5", lw=0.8, ls="--"); ax.set_ylim(0, 1); ax.set_ylabel("own mask wins (fraction)")
    ax.set_title("(e) held-out shells 8-13: own mask against 20 others", loc="left", fontsize=10)
    axs[1, 2].axis("off")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig-groel-mask-fit.{ext}", dpi=150)
    (out / "fig-groel-mask-fit.json").write_text(json.dumps(data))
    print(f"output -> {out}")


if __name__ == "__main__":
    main()
