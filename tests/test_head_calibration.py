"""Stage-2b calibration on the synthetic head-logit store of test_head_study."""
import json

import numpy as np
import pandas as pd
import pytest

from src.eval import head_calibration as hc
from src.eval.head_study import macro_f1
from tests.test_head_study import _store


def test_coordinate_ascent_recovers_a_known_task_shift():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, 2000)
    scores = rng.normal(size=(2000, 4)).astype(np.float32)
    scores[np.arange(2000), labels] += 3.0
    scores[:, 2:] -= 2.0                                 # columns 2-3 pushed down by 2
    before = macro_f1(labels, scores.argmax(1), 4)
    shifts, after = hc.coordinate_ascent(scores, labels, [np.asarray([2, 3])])
    assert after > before + 0.1
    assert after == pytest.approx(macro_f1(labels, scores.argmax(1), 4))   # scores updated in place
    assert 1.0 <= shifts[2] <= 3.0 and shifts[2] == shifts[3] and shifts[0] == shifts[1] == 0


def test_calibration_reports_honest_and_in_sample_scores(tmp_path):
    _store(tmp_path / "results" / "run")
    archive = hc.main([str(tmp_path), "--out", str(tmp_path / "cal")])
    assert archive.is_file()
    selected = pd.read_csv(tmp_path / "cal" / "selected.csv").set_index("method")
    assert list(selected.index) == list(hc.METHOD_NAMES)
    assert selected.loc["baseline", "parameters"] == 0 and selected.loc["class_bias_f1", "parameters"] == 16
    assert selected.loc["task_bias_f1", "parameters"] == 7 and selected.loc["task_affine_nll", "parameters"] == 14
    baseline = selected.loc["baseline"]
    assert baseline.cv_validation_cil == pytest.approx(baseline.fit_validation_cil)
    for method in ("tau_norm+logit_adjust", "task_affine_nll", "task_bias_f1", "class_bias_f1"):
        assert selected.loc[method, "test_cil"] > baseline.test_cil + 0.05
        assert selected.loc[method, "cv_validation_cil"] > baseline.cv_validation_cil
    # Coordinate ascent never ends below its logit-adjustment start on the data it was fitted on.
    assert selected.loc["class_bias_f1", "fit_validation_cil"] >= selected.loc["task_bias_f1", "cv_validation_cil"] - 0.05
    # Whole-task shifts keep the order inside each task: TIL is unchanged.
    assert selected.loc["task_bias_f1", "test_til"] == pytest.approx(baseline.test_til)
    params = {p["method"]: p for p in json.loads((tmp_path / "cal" / "params.json").read_text())}
    assert len(params["class_bias_f1"]["bias"]) == 16 and params["task_affine_nll"]["converged"]
    tasks = pd.read_csv(tmp_path / "cal" / "task_f1_share.csv")
    assert np.allclose(tasks.groupby(["method", "split"]).predicted_share.sum(), 1.0)


def test_method_subset(tmp_path):
    _store(tmp_path / "results" / "run")
    hc.main([str(tmp_path), "--methods", "task_bias_f1", "--out", str(tmp_path / "cal")])
    assert list(pd.read_csv(tmp_path / "cal" / "selected.csv").method) == ["task_bias_f1"]
