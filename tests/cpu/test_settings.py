"""Run settings carried by the objective (objective.settings, phase 3 step 1, 11 Dec 2026): the defaults are the values the
module settings had, the old module names raise when set or read, and nothing in the package sets them any more."""
import os
import re

import pytest

from sfsc_refine.objective import settings as st

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src", "sfsc_refine")


def test_defaults_are_the_old_module_values():
    s = st.RunSettings()
    assert s.shells == (1, 46) and s.gbatch == 8 and s.sbatch == 40 and s.cache_gb is None
    assert s.weight_volumes is None and s.wscale == 1.0 and s.weps == 1e-3
    assert s.host_float32 is False and s.half_angle == 60.0


def test_with_shells_and_checks():
    s = st.RunSettings(sbatch=10)
    t = s.with_shells(12)
    assert t.shells == (1, 13) and t.sbatch == 10 and s.shells == (1, 46)      # a new object; the given one unchanged
    with pytest.raises(ValueError):
        st.RunSettings(shells=(5, 5))
    with pytest.raises(ValueError):
        st.RunSettings(gbatch=0)
    with pytest.raises(Exception):
        s.sbatch = 5                                                           # frozen


@pytest.mark.parametrize("mod_name, name", [(m, n) for m, names in st.MOVED.items() for n in names])
def test_old_module_names_raise(mod_name, name):
    import importlib
    mod = importlib.import_module(mod_name)
    field = st.MOVED[mod_name][name]
    with pytest.raises(AttributeError, match=f"RunSettings\\({field}="):
        getattr(mod, name)
    with pytest.raises(AttributeError, match=f"RunSettings\\({field}="):
        setattr(mod, name, 1)


def test_nothing_in_the_package_sets_the_old_names():
    names = sorted({n for names in st.MOVED.values() for n in names})
    pat = re.compile(r"\b[A-Za-z_][A-Za-z_0-9]*\.(" + "|".join(names) + r")\s*=(?!=)")
    hits = []
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith(".py"):
                for i, line in enumerate(open(os.path.join(root, f), encoding="utf-8"), 1):
                    if pat.search(line.split("#")[0]):
                        hits.append(f"{f}:{i}: {line.strip()}")
    assert not hits, hits
