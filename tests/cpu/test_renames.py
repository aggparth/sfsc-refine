"""The names changed on 10 Dec 2026 (one name per term: --start, --starting-k, --dynamic-k-every, sfsc_ arm folders, the External
job's --starting_k / --dynamic_k_every): the old spellings still work, with a note, and mean the same internally (the recorded
start spec and K settings, the starting-K cache name); a run that already has a trans_ arm folder keeps using it."""
import pytest

from sfsc_refine import naming
from sfsc_refine.pipelines import real_data as rd
from sfsc_refine.pipelines import simulated as sim
from sfsc_refine.relion import external_job as ej
from sfsc_refine.utils.cli import Options


def test_old_spellings_are_read_as_the_new_ones(capsys):
    o = Options(values=("start", "dynamic-k-every"), renamed={"k-update": ("dynamic-k-every", None),
                                                               "start": ("start", {"identity": "direct"})}, prog="x")
    assert o.problems(["--k-update=5", "--start=identity"]) == []
    assert o.parse(["--k-update=5", "--start=identity"]) == {"dynamic-k-every": "5", "start": "direct"}
    err = capsys.readouterr().err
    assert "x: note: --k-update=5 is now --dynamic-k-every=5 (the old spelling still works)" in err
    assert "--start=identity is now --start=direct" in err
    assert o.parse(["--start=direct"]) == {"start": "direct"} and capsys.readouterr().err == ""    # no note for the new spelling
    with pytest.raises(SystemExit, match="--dynamic-k-every given twice"):
        o.parse(["--k-update=5", "--dynamic-k-every=10"])


def test_real_data_options():
    old = ["--start-from=stored:global_dk", "--k-update=5", "--k0=ab", "--tag=x"]
    new = ["--start=stored:global_dk", "--dynamic-k-every=5", "--starting-k=between-halves", "--tag=x"]
    assert rd.OPTIONS.parse(old) == rd.OPTIONS.parse(new) == {"start": "stored:global_dk", "dynamic-k-every": "5",
                                                             "starting-k": "between-halves", "tag": "x"}
    # 12 Dec 2026: global-search is the package's own search (gs2_dk); the research code's search keeps its arm name
    assert rd.OPTIONS.parse(["--start=global-search"])["start"] == "global-search"
    assert rd.OPTIONS.parse(["--start-from=eman2_rc:12"])["start"] == "eman2:12"
    assert rd.OPTIONS.parse(["--start-from=relion:final"])["start"] == "relion:final"
    # the internal spec, recorded as start_from and naming the starting-K cache, is the one used before the rename
    assert [rd.start_spec(v) for v in (None, "direct", "global-search", "eman2:12", "relion:5", "stored:global", "stored:global_dk")] == \
        [None, None, "stored:gs2_dk", "eman2_rc:12", "relion:5", "stored:global", "stored:global_dk"]
    with pytest.raises(Exception, match="--start=globalsearch"):
        rd.start_spec("globalsearch")


def test_simulated_options():
    old = ["--start=global_dk", "--k0=ab", "--k-update=5"]
    assert sim.OPTIONS.parse(old) == {"start": "global_dk", "starting-k": "between-halves", "dynamic-k-every": "5"}
    assert sim.OPTIONS.parse(["--start=identity"])["start"] == "direct"
    assert {sim.START.get(v, v) for v in ("direct", "global_dk", "eman2", "relion", "global")} == set(sim.METHOD)
    assert sim.START["global-search"] == "stored:gs2_dk"          # the package's search (12 Dec 2026; global_dk before)


def test_arm_folders_keep_the_old_name_where_it_exists(tmp_path):
    assert rd.arm_folder(tmp_path, "ribosome_unaligned", "t") == "sfsc_t"
    naming.arm_dir(tmp_path, "ribosome_unaligned", "A", "trans_t").mkdir(parents=True)      # a run made until 10 Dec 2026
    assert rd.arm_folder(tmp_path, "ribosome_unaligned", "t") == "trans_t"                  # both halves: half B too
    naming.arm_dir(tmp_path, "ribosome_unaligned", "B", "sfsc_t").mkdir(parents=True)
    assert rd.arm_folder(tmp_path, "ribosome_unaligned", "t") == "sfsc_t"                   # a new folder exists: the new name
    m = "sfsc_globaldk_crab_gpu"
    assert sim.arm_folder(tmp_path, 0, m) == m
    naming.arm_dir(tmp_path, "c0", "B", "trans_globaldk_crab_gpu").mkdir(parents=True)
    assert sim.arm_folder(tmp_path, 0, m) == "trans_globaldk_crab_gpu" and sim.arm_folder(tmp_path, 1, m) == m


def test_external_job_labels_renamed():
    log = []
    new = ej.rename_labels({"o": "x", "k0": "ab", "k_update": "5"}, log.append)
    assert new == {"o": "x", "starting_k": "between_halves", "dynamic_k_every": "5"}
    assert log == ["[in] label --k0 ab is now --starting_k between_halves (the old label still works)",
                   "[in] label --k_update 5 is now --dynamic_k_every 5 (the old label still works)"]
    assert ej.settings({"k0": "ab", "k_update": "5"}) == ej.settings({"dynamic_k_every": "5"})
    assert ej.settings({})["k0"] == "ab"                                                   # recorded as before the rename
    with pytest.raises(Exception, match="both given"):
        ej.rename_labels({"k_update": "5", "dynamic_k_every": "10"})
    ej.check_labels({"k0": "ab", "k_update": "5"}, log.append)                             # old labels are known labels
    assert ej.half_label(1) == "half A (RELION half 1)" and ej.half_label(2) == "half B (RELION half 2)"
