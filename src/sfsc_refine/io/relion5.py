#!/usr/bin/env python3
"""RELION 5 particle files in and out: STAR-file I/O, pseudo-subtomogram and weight-volume reading, pose conversion.

What RELION 5 writes (from its source):
  particles.star   blocks data_general (key-value: rlnTomoSubTomosAre2DStacks), data_optics (table), data_particles (table)
                   (src/jaz/tomography/particle_set.cpp ParticleSet::write).
  pose             particle -> tomogram: A_subtomogram * A_particle (getMatrix3x3), A_subtomogram from rlnTomoSubtomogramRot/Tilt/Psi
                   (identity when absent), A_particle from rlnAngleRot/Tilt/Psi; the origin shift rlnOrigin{X,Y,Z}Angst is in the
                   subtomogram frame (getPosition: pos -= A_subtomogram * offset / px).
  pseudo-subtomo   (programs/subtomo.cpp, 3D output) <name>_data.mrc: real space, s^3, the CTF x dose premultiplied back-projection,
                   in the subtomogram frame; <name>_weights.mrc: FFTW (Fast Fourier Transform in the West) half layout
                   (s/2+1, s, 2s) as (x, y, z): z slabs 0..s-1 the CTF^2 x dose^2 weights, s..2s-1 the multiplicity.
So the box is in the subtomogram frame and (rlnAngle*, rlnOrigin*Angst) relate it to the reference exactly as for RELION 3
subtomograms: the converters `relion.score.from_relion` / `relion.score.to_relion` are used unchanged; rlnTomoSubtomogram* are
carried through.

Arrays are [z, y, x] (as `io.mrc.READ_mrc` and mrcfile give them), the optimiser's boxes are odd: RELION's even box s gets one
zero plane appended on each axis (`relion.score.to_odd`: the centre index s/2 stays). The weights are returned as a full centred
grid (s, s, s), index s/2 = zero frequency, to be sampled at c R xi with c = s / (s + 1).

    star = read_star(path); write_star(path, star)              # blocks kept in order (tables and key-value blocks)
    ps = Rel5Particles(path)                                     # optics / particles access, poses, halves, files
    R, tau = ps.poses()                                          # ours (R_frame, tau in voxels of our odd box)
    ps.write(path_out, R, tau)                                   # the same star with the six pose columns replaced
"""
import os

import numpy as np
from sfsc_refine.utils.errors import UserError

POSE_COLS = ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")


# ---------------------------------------------------------------------------------------------------------------- STAR files
def read_star(path):
    """[{name, kind: 'table'|'kv', cols, rows} or {name, kind: 'kv', items: [(key, value)]}] in file order. Values stay strings."""
    blocks, cur, in_loop = [], None, False
    for raw in open(path):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("data_"):
            cur = dict(name=line[5:], kind="kv", items=[])
            blocks.append(cur)
            in_loop = False
            continue
        if line == "loop_":
            cur.update(kind="table", cols=[], rows=[])
            cur.pop("items", None)
            in_loop = True
            continue
        if line.startswith("_"):
            if in_loop and not cur["rows"]:
                cur["cols"].append(line.split()[0][1:])
            else:
                k, v = (line.split(None, 1) + [""])[:2]
                cur.setdefault("items", []).append((k[1:], v.strip()))
            continue
        if in_loop:
            cur["rows"].append(line.split())
    for b in blocks:
        if b["kind"] == "table":
            bad = [r for r in b["rows"] if len(r) != len(b["cols"])]
            if bad:
                raise UserError(f"data_{b['name']}: {len(bad)} rows with the wrong number of fields")
    return blocks


def write_star(path, blocks):
    L = ["", "# version 50001", ""]
    for b in blocks:
        L += [f"data_{b['name']}", ""]
        if b["kind"] == "table":
            L += ["loop_"] + [f"_{c} #{i + 1}" for i, c in enumerate(b["cols"])]
            L += [" ".join(r) for r in b["rows"]]
        else:
            L += [f"_{k} {v}" for k, v in b["items"]]
        L += [""]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def block(blocks, name):
    for b in blocks:
        if b["name"] == name:
            return b
    raise KeyError(f"no data_{name}")


def column(b, name, cast=str):
    i = b["cols"].index(name)
    return [cast(r[i]) for r in b["rows"]]


# ---------------------------------------------------------------------------------------------------------------- weights
def full_from_half(H):
    """FFTW half layout [z, y, x] (s, s, s/2 + 1) of a real, symmetric (W(-k) = W(k)) Fourier-space volume -> full centred (s, s, s)."""
    s = H.shape[0]
    assert H.shape == (s, s, s // 2 + 1) and s % 2 == 0, H.shape
    F = np.empty((s, s, s), dtype=np.float64)
    F[:, :, : s // 2 + 1] = H
    neg = (-np.arange(s)) % s                                          # index of -k along an FFTW axis
    xs = np.arange(s // 2 + 1, s)                                      # kx = x - s < 0  ->  from the half at -kx = s - x
    F[:, :, xs] = H[neg][:, neg][:, :, s - xs]
    return np.fft.fftshift(F)


def half_from_full(Wc):
    """The inverse of full_from_half (for tests): centred (s, s, s) -> FFTW half (s, s, s/2 + 1)."""
    s = Wc.shape[0]
    return np.fft.ifftshift(Wc)[:, :, : s // 2 + 1].copy()


def read_mrc(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        return np.asarray(m.data, dtype=np.float32)


def load_pseudo_subtomo(data_path, weights_path):
    """(data on our odd box (s+1)^3 float32, W full centred (s, s, s) float32, multiplicity full centred (s, s, s) float32)."""
    d = read_mrc(data_path)
    s = d.shape[0]
    if d.shape != (s, s, s):
        raise UserError(f"{data_path}: expected a cube, got shape {d.shape}")
    w = read_mrc(weights_path)
    if w.shape != (2 * s, s, s // 2 + 1):
        raise UserError(f"{weights_path}: shape {w.shape}, expected ({2 * s}, {s}, {s // 2 + 1}) for box {s}")
    data = np.pad(d, ((0, 1), (0, 1), (0, 1)))                         # relion.score.to_odd: centre index s/2 kept
    W = full_from_half(w[:s].astype(np.float64)).astype(np.float32)
    mult = full_from_half(w[s:].astype(np.float64)).astype(np.float32)
    return data, W, mult


# ---------------------------------------------------------------------------------------------------------------- particles
class Rel5Particles:
    def __init__(self, path, project_dir=None):
        self.path = path
        self.project_dir = project_dir if project_dir is not None else os.getcwd()
        self.blocks = read_star(path)
        self.optics = block(self.blocks, "optics")
        self.parts = block(self.blocks, "particles")
        og = column(self.optics, "rlnOpticsGroup", int)
        self.og_row = {g: i for i, g in enumerate(og)}
        self.n = len(self.parts["rows"])

    def optic(self, name, cast=float, group=None):
        """An optics value; with group None it must be the same for every optics group."""
        vals = column(self.optics, name, cast)
        if group is not None:
            return vals[self.og_row[group]]
        if len(set(vals)) != 1:
            raise UserError(f"{name} differs between optics groups: {vals}")
        return vals[0]

    def pixel_size(self):
        return self.optic("rlnImagePixelSize")

    def box(self):
        return self.optic("rlnImageSize", int)

    def is_3d_premultiplied(self):
        dim = self.optic("rlnImageDimensionality", int)
        pre = self.optic("rlnCtfDataAreCtfPremultiplied", int) if "rlnCtfDataAreCtfPremultiplied" in self.optics["cols"] else 0
        return dim == 3, bool(pre)

    def halves(self):
        return np.array(column(self.parts, "rlnRandomSubset", int))

    def files(self, i):
        r = self.parts["rows"][i]
        c = self.parts["cols"]
        j = lambda p: p if os.path.isabs(p) else os.path.join(self.project_dir, p)
        return j(r[c.index("rlnImageName")]), j(r[c.index("rlnCtfImage")])

    def rows6(self):
        return np.array([[float(r[self.parts["cols"].index(k)]) if k in self.parts["cols"] else 0.0 for k in POSE_COLS]
                         for r in self.parts["rows"]])

    def poses(self):
        """Ours (R_frame (n, 3, 3), tau (n, 3) voxels of our box) from (rlnAngle*, rlnOrigin*Angst) via
            relion.score.from_relion."""
        from sfsc_refine.relion import score as rs
        return rs.from_relion(self.rows6(), self.pixel_size())

    def write(self, out_path, R, tau, fmt="%.6f"):
        """The same star with the six pose columns from (R, tau) (relion.score.to_relion); every other value as read."""
        import copy
        from sfsc_refine.relion import score as rs
        r6 = rs.to_relion(np.asarray(R), np.asarray(tau), self.pixel_size())
        blocks = copy.deepcopy(self.blocks)
        p = block(blocks, "particles")
        for k in POSE_COLS:
            if k not in p["cols"]:
                p["cols"].append(k)
                for r in p["rows"]:
                    r.append("0.000000")
        idx = [p["cols"].index(k) for k in POSE_COLS]
        for row, vals in zip(p["rows"], r6):
            for j, v in zip(idx, vals):
                row[j] = fmt % v
        write_star(out_path, blocks)
        return out_path


def write_optimisation_set(in_path, particles_path, out_path):
    """RELION 5's optimisation set with the particles file replaced (rlnTomoParticlesFile); every other entry as read."""
    blocks = read_star(in_path)
    b = blocks[0]
    if b["kind"] != "kv":
        raise UserError("optimisation set: expected one key-value block")
    items = [(k, particles_path if k == "rlnTomoParticlesFile" else v) for k, v in b["items"]]
    if "rlnTomoParticlesFile" not in dict(b["items"]):
        items.append(("rlnTomoParticlesFile", particles_path))
    b["items"] = items
    write_star(out_path, blocks)
    return out_path
