#!/usr/bin/env python3
"""K ratchet: re-estimating the shell cutoff K during an optimisation from RELION's FSC (Fourier shell correlation) of the current
poses.

Every `every` accepted steps of a run (`objective.gpu.run` or `objective.stream.run`, hook `k_update`), the maps are built by
RELION (run locally) from the current poses and shifts, the FSC is RELION's, and the new cutoff is
    K_new = the last of our shells (box D) at or below RELION's last shell before its corrected FSC first falls below 0.143
            (RELION box N = D - 1: K = floor(j* D / N)), never below K_MIN = 5;
    K <- max(K, K_new)          (no limit on the rise)
When K rises, the objective's SHELLS (and, FSC-weighted, SHELL_W) change, the current poses are re-scored and that J becomes the
acceptance baseline. With stop="count", after `saturate` checks in a row without a rise K is frozen for the rest of the run (all
passes); this can freeze K while the poses still move (observed: frozen at step 15 with the poses moving 0.7 deg per step). With
stop="converged" K is never frozen by a count: it is checked every `every` steps and once more whenever the optimiser stops; a
rise there cancels the stop (in `run`), so K is saturated only when the poses have converged at K and RELION's FSC at those poses
supports no more shells. every = 0 measures K0 only (fixed K).

Two rules for the FSC:
  evenodd   the even and odd particles of this half (positions 0, 2, ... and 1, 3, ... within the half, as `cutoff.k_of`), each
            reconstructed by relion_reconstruct; relion_postprocess of the pair. The half alone.
  gold      half A against half B at the same check number: each half posts its poses (sync folder), the first to have both
            computes (lock file) and writes K for both: A and B reconstructed, B's map registered onto A's
            (`fsc.averages.register` on RELION's maps, K from `relion.score.k_of_pair`), the move folded into B's poses
            (`relion.score.compose`), B reconstructed again, relion_postprocess of A and B'. A half that has finished leaves its
            final poses, used from then on. Later checks refine the registration from the previous check's rotation instead of
            searching again. `GpuTurn` lets the two halves take turns on the GPU while one waits for the other.
RELION settings as in `relion.score`: relion_reconstruct --3d_rot --ctf; relion_postprocess with one soft sphere (radius 0.40 N,
edge 0.08 N), --force_mask, corrected (phase-randomised) FSC. Particles: RELION's own particle files and the wedge / CTF volumes
and optics of the set's relion_work/particles.star (an in-memory stack, cropped to RELION's even box, only for a phase-nulled
noise control, `memory_parts`, which needs an identity frame). Poses are converted as in `relion.score.export` (R_frame = Q^T R,
shifts about the half's mean).
With `restart_best` each check also records the half's poses, K and first 0.143 crossing, so that
`optimise.passes.restart_pick` can continue a pass from its best state.

Contents
  GpuTurn                           exclusive GPU turns of the two halves (flock on a file in the sync folder)
  read_fsc, k_from_fsc, weights_from_fsc, first_crossing, halfmap_from_evenodd   RELION's postprocess FSC -> K, shell weights,
                                                                                   crossing position, half-map conversion
  gold_k0                           K0 from the A-vs-B FSC at both halves' start poses, computed once and cached
  KRatchet                          the ratchet of one half (state / restore go into the optimiser's checkpoints)

Was: kratchet.py.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

K_MIN = 5
COLS = ["rlnImageName", "rlnCtfImage", "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst",
        "rlnOriginZAngst", "rlnOpticsGroup"]
WAIT_S = 4 * 3600                     # longest wait for the other half at one check (gold)


class GpuTurn:
    """The GPU for one half of an A-vs-B pair at a time. An exclusive flock on one file in the pair's sync folder; a half holds
    it while it computes and gives it up (its GPU arrays freed first) while it waits for the other half at a check and at the end
    of every pass. Nothing in the computation changes; only when each half holds the GPU."""

    def __init__(self, path, log=print):
        self.path, self.fd, self.log = Path(path), None, log
        self.waited, self.turns = 0.0, 0

    @property
    def held(self):
        return self.fd is not None

    def acquire(self):
        if self.fd is not None:
            return
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR)
        t0 = time.time()
        fcntl.flock(fd, fcntl.LOCK_EX)
        self.fd = fd
        self.waited += time.time() - t0
        self.turns += 1

    def release(self):
        if self.fd is None:
            return
        import fcntl
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)
        self.fd = None


def _run(cmd, cwd, logf):
    with open(logf, "a") as lf:
        r = subprocess.run(cmd, cwd=str(cwd), shell=True, stdout=lf, stderr=subprocess.STDOUT)
    assert r.returncode == 0, f"RELION command failed ({r.returncode}): {cmd} (log {logf})"


def _run_pair(cmds, cwd, logf):
    """Two independent RELION commands at once (each single-threaded, the same commands and inputs as two _run calls one after the
    other, so the same output files); both must succeed."""
    with open(logf, "a") as lf:
        ps = [subprocess.Popen(c, cwd=str(cwd), shell=True, stdout=lf, stderr=subprocess.STDOUT) for c in cmds]
        rc = [q.wait() for q in ps]
    assert all(r == 0 for r in rc), f"RELION commands failed ({rc}): {cmds} (log {logf})"


def read_fsc(pp_star):
    """RELION postprocess star -> (spectral index j, corrected FSC) as arrays."""
    from sfsc_refine.relion import baseline as ral
    rows = ral.read_star_block(str(pp_star), "fsc")
    j = np.array([int(float(r["rlnSpectralIndex"])) for r in rows])
    f = np.array([float(r["rlnFourierShellCorrelationCorrected"]) for r in rows])
    return j, f


def k_from_fsc(j, f, D, N):
    """Our K (box D) from RELION's corrected FSC in box N: RELION's last shell before the first fall below 0.143, j*, frequency
    j* / (N px); our shell k has k / (D px), so K = floor(j* D / N); at least K_MIN."""
    order = np.argsort(j)
    j, f = j[order], f[order]
    js = int(j[-1])
    for a in range(1, len(j)):
        if f[a] < 0.143:
            js = int(j[a - 1])
            break
    return max(K_MIN, int(np.floor(js * D / N + 1e-9))), js


def weights_from_fsc(j, f, D, N, K):
    """FSC-weighted shells 1..K from RELION's corrected curve: F_k interpolated at k / (D px) = (k N / D) / (N px),
    w_k = sqrt(2F/(1+F)) for F >= 0.143 and the shell inside the first crossing, else 0."""
    order = np.argsort(j)
    jf, ff = j[order].astype(float), f[order]
    w = np.zeros(D // 2 + 2)
    for k in range(1, K + 1):
        F = float(np.interp(k * N / D, jf, ff))
        w[k] = np.sqrt(2 * F / (1 + F)) if F >= 0.143 else 0.0
    return w


def gold_k0(cache, work, P_by_index, A, B, relion_work, Q, D, log=print, memory_parts=False):
    """K0 from RELION's A-vs-B FSC at both halves' START poses, computed once and cached (json at `cache`), so both halves, run
    one at a time, use the same K0 and curve. A, B: dict(idx, R, tau) of each half's start (global particle positions);
    P_by_index: index -> particle volume (D^3). As the gold check: A and B reconstructed, B's map registered onto A's
    (fsc.averages.register, full search), the move folded into B's poses, B again,
    relion_postprocess (soft sphere, --force_mask), corrected curve. Returns (K0, j, f, extra)."""
    cache = Path(cache)
    if cache.exists():
        r = json.load(open(cache))
        return int(r["K0"]), np.asarray(r["j"]), np.asarray(r["f"]), dict(r["extra"], cached=str(cache))
    lock = Path(str(cache) + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())              # the owner's PID, so a dead owner's lock is taken over
        os.close(fd)
    except FileExistsError:                                  # the other half is computing it: wait
        t0 = time.time()
        while not cache.exists():
            try:
                owner = int(open(lock).read().strip() or 0)
            except (OSError, ValueError):
                owner = 0
            if owner and not os.path.exists(f"/proc/{owner}"):
                log(f"[kr] gold_k0: the lock's owner {owner} is gone; taking over")
                lock.unlink(missing_ok=True)
                return gold_k0(cache, work, P_by_index, A, B, relion_work, Q, D, log, memory_parts)
            if time.time() - t0 > WAIT_S:
                raise RuntimeError(f"gold_k0: {cache} not written after {WAIT_S} s (lock {lock}, owner {owner})")
            time.sleep(5)
        return gold_k0(cache, work, P_by_index, A, B, relion_work, Q, D, log, memory_parts)
    import mrcfile
    from sfsc_refine.fsc import averages as rsc
    from sfsc_refine.relion import score as rs
    work = Path(work)
    (work / "parts").mkdir(parents=True, exist_ok=True)
    optics, rows, px, N = rs.read_particles_star(Path(relion_work) / "particles.star")
    assert N == D - 1, (N, D)
    # RELION's own particle files and wedges (relion_work, as relion.score), so the conversion R_frame = Q^T R matches the
    # files (the pre-aligned set's files are stored rotated into the stored-pose frame); in-memory particles only for a phase-nulled
    # control (memory_parts, Q must be the identity there)
    assert not memory_parts or Q is None or np.allclose(np.asarray(Q), np.eye(3)), "in-memory particles need an identity frame"
    for i in (list(A["idx"]) + list(B["idx"])) if memory_parts else []:
        f = work / "parts" / f"p{int(i):03d}.mrc"
        if not f.exists():
            with mrcfile.new(str(f) + ".tmp", overwrite=True) as m:
                m.set_data(np.ascontiguousarray(np.asarray(P_by_index(int(i)), dtype=np.float32)[:N, :N, :N]))
                m.voxel_size = px
            os.replace(str(f) + ".tmp", f)

    def star(name, R, t, idx, center=True):
        R, t = np.asarray(R, dtype=np.float64), np.asarray(t, dtype=np.float64)
        if center:
            t = t - t.mean(0)
        ii = np.asarray(idx)
        Rf = R if Q is None else np.einsum("nji,njk->nik", Q[ii], R)
        rel = rs.to_relion(Rf, t, px)
        img = (lambda i: str(work / "parts" / f"p{int(i):03d}.mrc")) if memory_parts else (lambda i: str(Path(relion_work) / rows[int(i)][0]))
        body = [(img(i), str(Path(relion_work) / rows[int(i)][1]), *(f"{x:.6f}" for x in r), "1") for i, r in zip(ii, rel)]
        rs.write_star(work / f"{name}.star", optics, body, COLS)

    def recon(name):
        _run(f"relion_reconstruct --i {name}.star --o {name}.mrc --3d_rot --ctf --angpix {px} > {name}.log 2>&1", work, work / "relion.log")
    t0 = time.time()
    star("A", A["R"], A["tau"], A["idx"])
    star("B", B["R"], B["tau"], B["idx"])
    _run_pair([f"relion_reconstruct --i {nm}.star --o {nm}.mrc --3d_rot --ctf --angpix {px} > {nm}.log 2>&1" for nm in ("A", "B")],
              work, work / "relion.log")                 # A and B at once
    MA, MB = rs.to_odd(rs.read_map(work / "A.mrc")), rs.to_odd(rs.read_map(work / "B.mrc"))
    Kr = rs.k_of_pair(MA, MB)
    from sfsc_refine.geometry import fast_rotate as fast_rotate
    from sfsc_refine.fsc import register as march_driver_trans  # noqa: F401  (puts freq_marching/ on the path)
    from sfsc_refine.fsc import volume as fm_
    with fast_rotate.patched(fm_):                       # the same registration, its interpolation over threads
        reg = rsc.register(MA, MB, Kr)
    tB = np.asarray(B["tau"], dtype=np.float64)
    R2, t2 = rs.compose(np.asarray(B["R"], dtype=np.float64), tB - tB.mean(0), reg["H"], reg["s"])
    star("Bm", R2, t2, B["idx"], center=False)
    recon("Bm")
    _run(f"relion_mask_create --denovo --box_size {N} --outer_radius {0.40 * N:.2f} --width_soft_edge {0.08 * N:.2f} --angpix {px} "
         f"--o sphere.mrc > mask.log 2>&1", work, work / "relion.log")
    (work / "pp").mkdir(exist_ok=True)
    _run(f"relion_postprocess --i A.mrc --i2 Bm.mrc --mask sphere.mrc --force_mask --angpix {px} --o pp/postprocess > pp.log 2>&1",
         work, work / "relion.log")
    j, f = read_fsc(work / "pp" / "postprocess.star")
    for g in list(work.glob("*.mrc")) + list((work / "pp").glob("*.mrc")):
        g.unlink()
    K0, js = k_from_fsc(j, f, D, N)
    extra = dict(rule="A vs B at the start poses (static)", relion_shell=js, seconds=round(time.time() - t0, 1),
                 register_B_onto_A=dict(H=reg["H"], H_deg=reg["H_deg"], s=reg["s"], corr=reg["corr"], K=int(Kr)))
    json.dump(dict(K0=K0, j=[int(x) for x in j], f=[float(x) for x in f], extra=extra), open(str(cache) + ".tmp", "w"))
    os.replace(str(cache) + ".tmp", cache)
    log(f"[kr] K0 from RELION's A-vs-B FSC at the start poses = {K0} (last RELION shell {js} of box {N}) [{time.time() - t0:.0f}s]")
    return K0, j, f, extra


def first_crossing(j, f, t=0.143):
    """The first 0.143 crossing in RELION shells, linear between shells; the last shell
    when the curve never falls below t."""
    j, f = np.asarray(j, dtype=np.float64), np.asarray(f, dtype=np.float64)
    for i in range(1, len(f)):
        if f[i] < t:
            return float(j[i - 1] + (f[i - 1] - t) / (f[i - 1] - f[i]) * (j[i] - j[i - 1]))
    return float(j[-1])


def halfmap_from_evenodd(f):
    """The even/odd maps hold half the particles of a half map: FSC of the half maps ~ 2F/(1+F) (Rosenthal & Henderson 2003)."""
    f = np.asarray(f, dtype=np.float64)
    return np.where(f > -1, 2 * f / (1 + np.maximum(f, -0.999)), f)


class KRatchet:
    """The ratchet of one half. state() / restore() go into the optimiser's checkpoints."""

    def __init__(self, work, rule, every, saturate, P_half, idx, relion_work, Q, half, sync=None, fscw=False, D=None, log=print, stop="count",
                 memory_parts=False):
        from sfsc_refine.relion import score as rs
        assert rule in ("evenodd", "gold") and every >= 0 and saturate >= 1     # every 0: K0 only, never re-measured (fixed K)
        assert rule == "evenodd" or sync is not None
        self.work, self.rule, self.every, self.saturate = Path(work), rule, int(every), int(saturate)
        self.idx, self.Q, self.half, self.fscw, self.log = np.asarray(idx), Q, half, bool(fscw), log
        # stop: "count" = frozen after `saturate` checks without a rise; "converged" = never frozen by a count: checked every N
        # steps, and once more whenever the optimiser stops; a rise there cancels the stop (objective.gpu.run), so K is
        # saturated only when the poses have converged at K and RELION's FSC at those poses supports no more shells
        assert stop in ("count", "converged"), stop
        self.stop = stop
        self._final = False
        self.sync = None if sync is None else Path(sync)
        self.optics, rows, self.px, self.N = rs.read_particles_star(Path(relion_work) / "particles.star")
        self.D = int(P_half.shape[-1]) if D is None else int(D)
        assert self.N == self.D - 1, (self.N, self.D)
        self.work.mkdir(parents=True, exist_ok=True)
        (self.work / "parts").mkdir(exist_ok=True)
        import mrcfile
        # RELION's own particle files (relion_work) unless memory_parts (a phase-nulled control; identity frame only)
        self.memory_parts = bool(memory_parts)
        assert not self.memory_parts or Q is None or np.allclose(np.asarray(Q), np.eye(3)), "in-memory particles need an identity frame"
        for i, p in (zip(self.idx, P_half) if self.memory_parts else []):   # the optimiser's particles, RELION's even box
            f = self.work / "parts" / f"p{int(i):03d}.mrc"
            if not f.exists():
                with mrcfile.new(str(f) + ".tmp", overwrite=True) as m:
                    m.set_data(np.ascontiguousarray(np.asarray(p, dtype=np.float32)[:self.N, :self.N, :self.N]))
                    m.voxel_size = self.px
                os.replace(str(f) + ".tmp", f)
        self.W, self.rows = Path(relion_work), rows             # every particle's CTF / wedge volume (both halves, for gold)
        if self.sync is not None:
            self.sync.mkdir(parents=True, exist_ok=True)
            (self.sync / "parts").mkdir(exist_ok=True)
            for i in (self.idx if self.memory_parts else []):  # the gold computation needs both halves' particles in one place
                g = self.sync / "parts" / f"p{int(i):03d}.mrc"
                if not g.exists():
                    import shutil
                    shutil.copyfile(self.work / "parts" / f"p{int(i):03d}.mrc", str(g) + ".tmp")
                    os.replace(str(g) + ".tmp", g)
        self.sphere = self.work / "sphere.mrc"
        if not self.sphere.exists():
            _run(f"relion_mask_create --denovo --box_size {self.N} --outer_radius {0.40 * self.N:.2f} --width_soft_edge {0.08 * self.N:.2f} "
                 f"--angpix {self.px} --o sphere.mrc > mask.log 2>&1", self.work, self.work / "relion.log")
        self.K, self.w, self.seq, self.same, self.saturated, self.history = None, None, 0, 0, False, []
        self.H_reg = None                                      # gold: the last B-onto-A rotation
        self.Dacc = np.zeros((len(self.idx), 3))               # set by optimise.passes each pass (whole-voxel shifts so far)
        self.where = (0, 0)                                    # (pass, accepted step) of the last check, for the record
        # with restart_best (set by the caller) each check also keeps this half's poses, K and the first 0.143 crossing, for
        # optimise.passes.restart_pick at the pass end; off: nothing below is used
        self.restart_best, self.snaps, self.xs, self.restarts = False, {}, {}, []

    # ------------------------------------------------------------------ state
    def state(self):
        return dict(K=self.K, w=None if self.w is None else [float(x) for x in self.w], seq=self.seq, same=self.same,
                    saturated=self.saturated, history=self.history, H_reg=self.H_reg)

    def restore(self, st):
        self.K, self.seq, self.same, self.saturated, self.history = int(st["K"]), int(st["seq"]), int(st["same"]), bool(st["saturated"]), list(st["history"])
        self.w = None if st.get("w") is None else np.asarray(st["w"], dtype=np.float64)
        self.H_reg = st.get("H_reg")
        self.apply()

    def apply(self):
        """Set the objective's shells (and weights) to the current K."""
        from sfsc_refine.objective import gpu as sg
        sg.SHELLS = (1, int(self.K) + 1)
        if self.fscw:
            sg.SHELL_W = np.asarray(self.w, dtype=np.float64)

    def due(self, k):
        return self.every > 0 and (not self.saturated) and k > 0 and k % self.every == 0

    # ------------------------------------------------------------------ RELION
    def _star(self, f, R, tau, idx, root, center=True):
        """A RELION particle file: poses (R, tau) of the particles idx (global positions), files from root/parts; tau about its mean
        unless center=False (poses already registered, relion.score.export)."""
        from sfsc_refine.relion import score as rs
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(tau, dtype=np.float64)
        if center:
            t = t - t.mean(0)
        ii = np.asarray(idx)
        Rf = R if self.Q is None else np.einsum("nji,njk->nik", self.Q[ii], R)
        rel = rs.to_relion(Rf, t, self.px)
        img = (lambda i: str(Path(root) / "parts" / f"p{int(i):03d}.mrc")) if self.memory_parts else (lambda i: str(self.W / self.rows[int(i)][0]))
        body = [(img(i), str(self.W / self.rows[int(i)][1]), *(f"{x:.6f}" for x in r), "1") for i, r in zip(ii, rel)]
        rs.write_star(f, self.optics, body, COLS)

    def _recon(self, d, name):
        _run(f"relion_reconstruct --i {name}.star --o {name}.mrc --3d_rot --ctf --angpix {self.px} > {name}.log 2>&1", d, d / "relion.log")

    def _recon_pair(self, d, a, b):
        """The maps of two particle files at once (the same commands as _recon(a); _recon(b))."""
        _run_pair([f"relion_reconstruct --i {nm}.star --o {nm}.mrc --3d_rot --ctf --angpix {self.px} > {nm}.log 2>&1" for nm in (a, b)],
                  d, d / "relion.log")

    def _post(self, d, a, b):
        (d / "pp").mkdir(exist_ok=True)
        _run(f"relion_postprocess --i {a}.mrc --i2 {b}.mrc --mask {self.sphere} --force_mask --angpix {self.px} --o pp/postprocess > pp.log 2>&1",
             d, d / "relion.log")
        out = read_fsc(d / "pp" / "postprocess.star")
        for f in (d / "pp").glob("*.mrc"):
            f.unlink()
        return out

    def _clean(self, d):
        for f in d.glob("*.mrc"):
            f.unlink()

    def k_evenodd(self, R, tau, d):
        n = len(self.idx)
        R = np.asarray(R, dtype=np.float64)
        t = np.asarray(tau, dtype=np.float64) - np.asarray(tau, dtype=np.float64).mean(0)      # the half's gauge, then the subsets
        for nm, sel in (("even", np.arange(0, n, 2)), ("odd", np.arange(1, n, 2))):
            self._star(d / f"{nm}.star", R[sel], t[sel], self.idx[sel], self.work, center=False)
        self._recon_pair(d, "even", "odd")              # at once
        j, f = self._post(d, "even", "odd")
        self._clean(d)
        return j, f, {}

    def k_gold(self, R, tau, d):
        """Post this half's poses; wait for the other half's (same seq, or its final poses); compute once (lock) or read."""
        me, other = self.half, ("B" if self.half == "A" else "A")
        tot = np.asarray(tau, dtype=np.float64)
        np.savez(self.sync / f"{me}_{self.seq:04d}.tmp.npz", R=np.asarray(R), tau=tot, idx=self.idx)
        os.replace(self.sync / f"{me}_{self.seq:04d}.tmp.npz", self.sync / f"{me}_{self.seq:04d}.npz")
        res = self.sync / f"K_{self.seq:04d}.json"
        t0 = time.time()
        while True:
            if res.exists():
                r = json.load(open(res))
                self.H_reg = r["extra"].get("register_B_onto_A", {}).get("H", self.H_reg)
                return np.asarray(r["j"]), np.asarray(r["f"]), dict(r["extra"], computed_by=r["computed_by"])
            po = self.sync / f"{other}_{self.seq:04d}.npz"
            pf = self.sync / f"{other}_final.npz"
            src = po if po.exists() else (pf if pf.exists() else None)
            if src is not None:
                try:
                    fd = os.open(self.sync / f"K_{self.seq:04d}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                except FileExistsError:
                    time.sleep(2)
                    continue
                z = np.load(src)
                mine = dict(R=np.asarray(R), tau=tot, idx=self.idx)
                oth = dict(R=z["R"], tau=z["tau"], idx=z["idx"])
                A, B = (mine, oth) if me == "A" else (oth, mine)
                j, f, extra = self._gold_compute(A, B, d)
                extra["other_from"] = src.name
                json.dump(dict(j=[int(x) for x in j], f=[float(x) for x in f], extra=extra, computed_by=me), open(str(res) + ".tmp", "w"))
                os.replace(str(res) + ".tmp", res)
                return j, f, dict(extra, computed_by=me)
            if time.time() - t0 > WAIT_S * (3 if getattr(self, "turn", None) is not None else 1):   # the other half's whole turn
                raise RuntimeError(f"gold K ratchet: no poses of half {other} for check {self.seq} after {WAIT_S} s")
            time.sleep(5)

    def _gold_compute(self, A, B, d):
        from sfsc_refine.fsc import averages as rsc
        from sfsc_refine.relion import score as rs
        # each half's star (particles from the shared parts folder)
        for nm, H in (("A", A), ("B", B)):
            self._star(d / f"{nm}.star", H["R"], H["tau"], H["idx"], self.sync)
        self._recon_pair(d, "A", "B")                    # at once
        MA, MB = rs.to_odd(rs.read_map(d / "A.mrc")), rs.to_odd(rs.read_map(d / "B.mrc"))
        Kr = rs.k_of_pair(MA, MB)
        from sfsc_refine.geometry import fast_rotate as fast_rotate
        from sfsc_refine.fsc import register as mt                # puts freq_marching/ on the path
        from sfsc_refine.fsc import volume as fm
        with fast_rotate.patched(fm):                  # the same registration, its interpolation over threads (bit-identical)
            if self.H_reg is None:                     # the first check: fsc.averages.register (full rotation search)
                reg = rsc.register(MA, MB, Kr)
            else:                                      # later checks: refined from the previous check's rotation (the halves drift slowly)
                if mt.SPH is not None and mt.SPH.shape != MA.shape:
                    mt.SPH = None
                H, s_, corr, _, _ = mt.register_rigid(fm, MA, MB, Kr, np.asarray(self.H_reg))
                reg = dict(H=np.asarray(H).tolist(), s=[float(x) for x in s_], corr=float(corr), H_deg=mt.angle_deg(H))
        self.H_reg = reg["H"]
        R2, t2 = rs.compose(np.asarray(B["R"], dtype=np.float64), np.asarray(B["tau"], dtype=np.float64) - np.asarray(B["tau"]).mean(0),
                            reg["H"], reg["s"])
        self._star(d / "Bm.star", R2, t2, B["idx"], self.sync, center=False)      # registered: not centred again
        self._recon(d, "Bm")
        j, f = self._post(d, "A", "Bm")
        self._clean(d)
        return j, f, dict(register_B_onto_A=dict(H=reg["H"], H_deg=reg["H_deg"], s=reg["s"], corr=reg["corr"], K=int(Kr)))

    # ------------------------------------------------------------------ one check
    def measure(self, R, tau_total):
        d = self.work / f"check{self.seq:04d}"
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        turn = getattr(self, "turn", None)
        give = self.rule == "gold" and turn is not None and turn.held      # the other half's turn while this one waits
        if give:
            if getattr(self, "gpu_release", None) is not None:
                self.gpu_release()
            turn.release()
        try:
            j, f, extra = (self.k_evenodd if self.rule == "evenodd" else self.k_gold)(R, tau_total, d)
        finally:
            if give:
                turn.acquire()
                if getattr(self, "gpu_rebuild", None) is not None:
                    self.gpu_rebuild()
        K_new, js = k_from_fsc(j, f, self.D, self.N)
        json.dump(dict(j=[int(x) for x in j], f=[float(x) for x in f]), open(d / "fsc.json", "w"))
        return K_new, js, j, f, extra, time.time() - t0

    def set_initial(self, K0, j, f, extra):
        """K0 (and the weights) from outside, e.g. gold_k0 (A vs B at the start); the updates then follow this ratchet's own rule."""
        self.K = int(K0)
        if self.fscw:
            self.w = weights_from_fsc(j, f, self.D, self.N, self.K)
        self.history.append(dict(seq=0, pass_=0, k=0, K_new=int(K0), K=self.K, **extra))
        self.log(f"[kr] K0 = {self.K} ({extra.get('rule')}); updates: {self.rule if self.every else 'none (fixed K)'}")
        if self.restart_best:                          # the crossing of the start (the first pass's start candidate)
            self.xs[0] = first_crossing(j, f)
        self.seq = 1
        return self.K

    def initial(self, R0, tau0):
        """K0 at the start poses (check 0), by the same rule; sets the objective's shells."""
        tau0 = np.zeros((len(self.idx), 3)) if tau0 is None else tau0
        K_new, js, j, f, extra, sec = self.measure(R0, tau0)
        self.K = K_new
        if self.fscw:
            self.w = weights_from_fsc(j, f, self.D, self.N, self.K)
        self.history.append(dict(seq=0, pass_=0, k=0, K_new=K_new, K=self.K, relion_shell=js, seconds=round(sec, 1), **extra))
        self.log(f"[kr] K0 = {self.K} (rule {self.rule}, RELION's FSC; last RELION shell {js} of box {self.N}) [{sec:.0f}s]")
        if self.restart_best:
            self.xs[0] = first_crossing(j, f)
        self.seq = 1
        return self.K

    def check(self, R, tau, final=False):
        """At a due step (or, final=True, where the optimiser stopped): K_new from RELION at (R, tau + R^T Dacc); returns True when K
        (or the weights) changed."""
        self._final = bool(final)
        tau_total = np.asarray(tau, dtype=np.float64) + np.einsum("nji,nj->ni", np.asarray(R, dtype=np.float64), self.Dacc)
        K_new, js, j, f, extra, sec = self.measure(R, tau_total)
        old = self.K
        rose = K_new > self.K
        if rose:
            self.K = K_new
            self.same = 0
        else:
            self.same += 1
            if self.stop == "count":
                self.saturated = self.same >= self.saturate
        changed = rose
        self.last_rose = bool(rose)                    # the stop decision uses the rise of K only (weights move at every check)
        if self.fscw:                                  # shells past the new crossing keep their last weight
            # even/odd curves are converted to the half-map FSC, 2F/(1+F), before the weights
            wn = weights_from_fsc(j, halfmap_from_evenodd(f) if self.rule == "evenodd" else f, self.D, self.N, self.K)
            keep = (wn == 0) & (np.arange(len(wn)) <= self.K) & (np.arange(len(wn)) >= 1)
            wn[keep] = np.asarray(self.w)[keep] if self.w is not None else 0.0
            changed = changed or not np.allclose(wn, self.w)
            self.w = wn
        self.history.append(dict(seq=self.seq, pass_=self.where[0], k=self.where[1], K_new=K_new, K=self.K, relion_shell=js,
                                 seconds=round(sec, 1), saturated=self.saturated, final=bool(final), **extra))
        self.log(f"[kr] {'FINAL check at the converged poses' if final else 'check'} {self.seq} (pass {self.where[0]}, step {self.where[1]}): "
                 f"K_new {K_new}, K {old} -> {self.K}" + (" (saturated)" if self.saturated else "")
                 + ((" -> optimiser continues" if rose else " -> converged at this K") if final else "") + f" [{sec:.0f}s]")
        if self.restart_best:                          # this half's state at this check (tau in the pass's frame), K after it
            self.snaps[self.seq] = dict(R=np.array(R, dtype=np.float64, copy=True), tau=np.array(tau, dtype=np.float64, copy=True),
                                        K=int(self.K), w=None if self.w is None else np.array(self.w, dtype=np.float64, copy=True),
                                        pass_=int(self.where[0]))
            self.xs[self.seq] = first_crossing(j, f)
        self.seq += 1
        if changed:
            self.apply()
        return changed

    def finish(self, R, tau_total):
        """Gold: leave this half's final poses for the other half's remaining checks."""
        if self.sync is None:
            return
        me = self.half
        np.savez(self.sync / f"{me}_final.tmp.npz", R=np.asarray(R), tau=np.asarray(tau_total), idx=self.idx)
        os.replace(self.sync / f"{me}_final.tmp.npz", self.sync / f"{me}_final.npz")
