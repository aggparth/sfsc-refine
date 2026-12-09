"""The package against stored values from the research code it was moved from (golden_cases.py). Set SFSC_GOLDEN_EXACT=1
to demand bit equality (holds on the machine that produced the values)."""
import importlib
import os

import pytest

from golden_cases import CASES
import golden_io

STEM = os.path.join(os.path.dirname(__file__), "..", "data", "golden_cpu")
ARRAYS, SCALARS, META = golden_io.load(STEM)
EXACT = os.environ.get("SFSC_GOLDEN_EXACT") == "1"


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden(name):
    out = CASES[name](importlib.import_module)
    bad = golden_io.compare(name, out, ARRAYS, SCALARS, EXACT)
    assert not bad, "\n".join(bad[:20])
