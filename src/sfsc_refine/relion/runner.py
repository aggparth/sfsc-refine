"""RELION's programs run without a shell (`RelionRunner`, phase 3 step 5, 11 Dec 2026).

Used by `k_selection.kratchet` (the starting K between halves and every Dynamic K check): relion_reconstruct, relion_mask_create
and relion_postprocess with the same arguments as before, given as argument lists, so no shell reads them. Each program writes
its output to its own log file in the working folder (as the shell's `> name.log 2>&1` did) and the command is added to the
folder's relion.log. A failure raises CommandFailed with the command, its exit status and the last lines of its log.
Until 11 Dec 2026 kratchet built shell command strings (shell=True).

Settings: relion_bin, the folder of RELION's programs (empty: found on PATH, as before); relion_mpi, MPI processes for
relion_reconstruct (empty or 1: none, as before; N > 1: mpirun -n N relion_reconstruct_mpi). With MPI a map may differ in the
last digits (on the GB300 one voxel of one half's map by 2.9e-11), so it is off unless set.
"""
import os
import subprocess
from pathlib import Path

from sfsc_refine.utils.errors import CommandFailed

TAIL = 15                            # lines of a failed program's log shown in the error


class RelionRunner:
    def __init__(self, bin_dir=None, mpi=None):
        from sfsc_refine import config
        if bin_dir is None:
            bin_dir = config.get("relion_bin")
        if mpi is None:
            v = config.get("relion_mpi")
            mpi = 1 if v in (None, "") else int(v)
        self.bin_dir, self.mpi = (str(bin_dir) if bin_dir else None), int(mpi)

    def program(self, name):
        return str(Path(self.bin_dir) / name) if self.bin_dir else name

    # ------------------------------------------------------------------ the commands (argument lists)
    def reconstruct_args(self, star, out, angpix):
        """relion_reconstruct --i STAR --o OUT --3d_rot --ctf --angpix PX (no regularisation; one process unless relion_mpi)."""
        tail = ["--i", str(star), "--o", str(out), "--3d_rot", "--ctf", "--angpix", f"{angpix}"]
        if self.mpi > 1:
            return ["mpirun", "-n", str(self.mpi), self.program("relion_reconstruct_mpi")] + tail
        return [self.program("relion_reconstruct")] + tail

    def sphere_args(self, box, outer_radius, soft_edge, angpix, out):
        """relion_mask_create --denovo: a soft sphere (radii in pixels, two decimals)."""
        return [self.program("relion_mask_create"), "--denovo", "--box_size", str(box), "--outer_radius", f"{outer_radius:.2f}",
                "--width_soft_edge", f"{soft_edge:.2f}", "--angpix", f"{angpix}", "--o", str(out)]

    def postprocess_args(self, half1, half2, mask, angpix, out):
        """relion_postprocess --i H1 --i2 H2 --mask M --force_mask --angpix PX --o OUT (corrected, phase-randomised FSC)."""
        return [self.program("relion_postprocess"), "--i", str(half1), "--i2", str(half2), "--mask", str(mask), "--force_mask",
                "--angpix", f"{angpix}", "--o", str(out)]

    # ------------------------------------------------------------------ running them
    def _start(self, args, cwd, log):
        cwd = Path(cwd)
        with open(cwd / "relion.log", "a") as rl:
            rl.write(" ".join(args) + f"  > {log}\n")
        lf = open(cwd / log, "w")
        try:
            return subprocess.Popen(args, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT), lf
        except FileNotFoundError:
            lf.close()
            raise CommandFailed(f"RELION program not found: {args[0]} (setting relion_bin: {self.bin_dir or 'empty, so PATH'}); "
                                f"command: {' '.join(args)}") from None

    @staticmethod
    def _failed(args, rc, cwd, log):
        try:
            tail = "".join(open(Path(cwd) / log, errors="replace").readlines()[-TAIL:])
        except OSError:
            tail = "(no log)\n"
        return f"RELION command failed (exit {rc}) in {cwd}: {' '.join(args)}\n--- last lines of {log} ---\n{tail}"

    def run(self, args, cwd, log):
        """One program in folder `cwd`, its output in cwd/log; CommandFailed if it fails."""
        p, lf = self._start(args, cwd, log)
        rc = p.wait()
        lf.close()
        if rc != 0:
            raise CommandFailed(self._failed(args, rc, cwd, log))

    def run_pair(self, jobs, cwd):
        """Two programs at once, [(args, log), (args, log)]: the same commands and files as two `run` calls; both must succeed."""
        started = [self._start(a, cwd, lg) for a, lg in jobs]
        rcs = [p.wait() for p, _ in started]
        for _, lf in started:
            lf.close()
        bad = [self._failed(a, rc, cwd, lg) for (a, lg), rc in zip(jobs, rcs) if rc != 0]
        if bad:
            raise CommandFailed("\n".join(bad))

    def reconstruct(self, name, angpix, cwd):
        """NAME.star -> NAME.mrc in `cwd` (log NAME.log)."""
        self.run(self.reconstruct_args(f"{name}.star", f"{name}.mrc", angpix), cwd, f"{name}.log")

    def reconstruct_pair(self, names, angpix, cwd):
        """Two maps at once (each NAME.star -> NAME.mrc, log NAME.log)."""
        self.run_pair([(self.reconstruct_args(f"{n}.star", f"{n}.mrc", angpix), f"{n}.log") for n in names], cwd)


def available():
    """Whether relion_reconstruct is found (setting relion_bin, else PATH)."""
    import shutil
    r = RelionRunner()
    return (os.access(r.program("relion_reconstruct"), os.X_OK) if r.bin_dir else shutil.which("relion_reconstruct") is not None)
