"""objective.core on the CPU (no GPU needed): objective.gpu and objective.stream share one core, and the checkpoint fingerprint
keeps the text of the code before 11 Dec 2026 (when each module carried its own copy), so checkpoints of earlier runs still
resume."""
import inspect

import numpy as np
import pytest

from sfsc_refine.objective import core
from sfsc_refine.objective import gpu as sg
from sfsc_refine.objective import stream as ss
from sfsc_refine.objective.settings import RunSettings
from sfsc_refine.optimise import trans_align as ta
from sfsc_refine.pipelines import real_data


def earlier_head(name, n, shells, v, alpha_t0, mask_kind, sphere_width, wvol=None):
    """The start of the fingerprint as objective.gpu.run / objective.stream.run wrote it before 11 Dec 2026 (no shell weights,
    symmetry or soft poses, which no run could use)."""
    fp = f"{name}|n{n}|shells{shells[0]}-{shells[1]}|{sorted(v.items())}|at{alpha_t0}|{mask_kind}|sw{sphere_width}"
    if wvol is not None:
        nw, wscale, weps = wvol
        fp += f"|wvol{nw}|c{wscale:.6f}|eps{float(weps):g}|wd{1e-4:g}"
    return fp


def bare(cls, settings, **attrs):
    """An Objective without its constructor (which needs a GPU), with the attributes fingerprint_head reads."""
    o = object.__new__(cls)
    o.settings, o.shell_range = settings, tuple(settings.shells)
    for k, x in attrs.items():
        setattr(o, k, x)
    return o


VARIANT_RUN = dict(core.VARIANT, **ta.BUGS, translation=True, **real_data.FAST_VARIANT)   # what optimise.passes.run_pass passes


@pytest.mark.parametrize("K", [6, 12, 45])
def test_gpu_fingerprint_head_keeps_the_earlier_text(K):
    s = RunSettings().with_shells(K)
    got = bare(sg.Objective, s).fingerprint_head(7, VARIANT_RUN, 0.5, "soft", None)
    assert got == earlier_head("sfsc_gpu", 7, (1, K + 1), VARIANT_RUN, 0.5, "soft", None)


@pytest.mark.parametrize("with_wvol", [False, True])
def test_stream_fingerprint_head_keeps_the_earlier_text(with_wvol):
    W = [np.ones((4, 4, 4))] * 5 if with_wvol else None
    s = RunSettings(weight_volumes=W, wscale=4 / 5 if with_wvol else 1.0).with_shells(9)
    o = bare(ss.Objective, s, vol=with_wvol, **(dict(wvol=W, wscale=4 / 5) if with_wvol else {}))
    got = o.fingerprint_head(5, VARIANT_RUN, 0.5, "soft", None)
    assert got == earlier_head("sfsc_stream", 5, (1, 10), VARIANT_RUN, 0.5, "soft", None,
                               wvol=(5, 4 / 5, 1e-3) if with_wvol else None)


def test_variant_keys_unchanged():
    """The fingerprint lists every VARIANT key, so the set of keys must stay (grad_fields included, though only "rotated" is
    supported)."""
    assert set(core.VARIANT) == {"transport", "project_step", "gate", "second_moment", "weights", "translation", "grad_fields",
                                 "transform", "step_rule", "stop_rel"}
    assert core.VARIANT["grad_fields"] == "rotated"


def test_both_modules_use_the_one_core():
    for m in (sg, ss):
        assert issubclass(m.Objective, core.ObjectiveCore)
        assert m.adam_step is core.adam_step and m.adam_step_t is core.adam_step_t and m.gauge_project is core.gauge_project
        assert m.VARIANT is core.VARIANT and m.SPHERE_FRAC == core.SPHERE_FRAC
        for name in ("evaluate", "_gradient", "masks", "phase", "sums_shift", "shells", "_mask_weight_grad_batch", "set_shells"):
            assert getattr(m.Objective, name) is getattr(core.ObjectiveCore, name), (m.__name__, name)
    params = set(inspect.signature(core.run).parameters)
    assert not params & {"sym", "sym_noise", "soft"}                 # removed 11 Dec 2026 (never reachable)
    assert {"prior", "shift_ctl", "k_update", "settings", "ckpt"} <= params
