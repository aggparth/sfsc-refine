"""Each invocation that works in an arm folder records its own provenance (objective.shell_sfsc.write_arm_provenance).

The first invocation writes provenance.json, each later one provenance_resume<k>.json, so an arm resumed or run again at a
later commit keeps the record of every invocation. The machine versions (which call nvidia-smi) are replaced by a stub here.
"""
import json

from sfsc_refine.objective import shell_sfsc as oc
from sfsc_refine.utils import provenance


def test_each_invocation_gets_its_own_record(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "versions", lambda: {"python": "stub"})
    names = [oc.write_arm_provenance(str(tmp_path), ["objective/reference.py"], dict(arm="c1/A/trans_fast", n=n))
             for n in range(3)]
    assert names == ["provenance.json", "provenance_resume1.json", "provenance_resume2.json"]
    recs = [json.loads((tmp_path / n).read_text()) for n in names]
    for n, rec in enumerate(recs):
        assert rec["git"]["commit"] and "clean" in rec["git"]
        assert rec["command"] and rec["recorded_at"]
        ctx = rec["context"]
        assert ctx["arm"] == "c1/A/trans_fast" and ctx["n"] == n
        assert ctx["code_fingerprint"] and ctx["checks_fingerprint"]
        assert "objective/reference.py" in ctx["checks_files"]
