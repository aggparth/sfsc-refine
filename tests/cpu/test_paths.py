"""utils.paths: run folders by name, any label (no table of known labels), in results/<YYYY-Mon-DD>/<run>/."""
import pytest

from sfsc_refine.utils import paths


def test_any_label_and_lookup(tmp_path):
    home = paths.Home(tmp_path)
    new = home / "Run_my-new-pipeline_2026-12-10_4pm"
    assert new == tmp_path / "2026-Dec-10" / "Run_my-new-pipeline_2026-12-10_4pm" and not new.exists()
    run = tmp_path / "2026-Nov-25" / "Run_five-cluster-align_2026-11-25_8pm"
    (run / "c0").mkdir(parents=True)
    assert home / "Run_five-cluster-align_2026-11-25_8pm" == run
    assert home / "Run_five-cluster-align_2026-11-25_8pm/c0" == run / "c0"
    assert [p.name for p in home.iterdir()] == ["Run_five-cluster-align_2026-11-25_8pm"]


def test_a_name_in_two_date_folders_is_refused(tmp_path):
    for day in ("2026-Nov-25", "2026-11-25"):
        (tmp_path / day / "Run_x_2026-11-25_8pm").mkdir(parents=True)
    with pytest.raises(SystemExit):
        paths.Home(tmp_path) / "Run_x_2026-11-25_8pm"


def test_not_a_run_name(tmp_path):
    with pytest.raises(ValueError):
        paths.Home(tmp_path) / "results_2026"
