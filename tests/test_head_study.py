"""Stage-2 head study on a synthetic head-logit store."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.eval import head_study

CLASSES = np.arange(100, 116)                  # 16 classes, 2 per task
TASK_OF_CLASS = {int(c): i // 2 for i, c in enumerate(CLASSES)}


def _member_file(path, rng, ids, *, skewed):
    labels = rng.choice(CLASSES, size=len(ids))
    columns = np.searchsorted(CLASSES, labels)
    tasks = np.asarray([TASK_OF_CLASS[int(c)] for c in CLASSES])
    norms = np.where(tasks == 0, 3.0, 0.6) if skewed else np.ones(len(CLASSES))
    signal = rng.normal(size=(len(ids), len(CLASSES)))
    signal[np.arange(len(ids)), columns] += 2.0
    logits = signal * norms + (np.where(tasks == 0, 4.0, 0.0) if skewed else 0.0)
    counts = np.where(tasks == 0, 500, 20)
    np.savez_compressed(
        path, logits=logits.astype(np.float16), labels=labels, sample_ids=np.asarray(ids).astype(np.str_),
        class_ids=CLASSES, head_row_norm=norms, head_bias=np.zeros(len(CLASSES)), train_class_count=counts)


def _store(directory, *, skewed=True, seed=0):
    rng = np.random.default_rng(seed)
    store = directory / "head_logits"
    (store / "arm").mkdir(parents=True)
    files = []
    test_ids = [f"t{i}" for i in range(600)]
    for member in range(3):
        _member_file(store / "arm" / f"member_{member}_test.npz", np.random.default_rng(seed + 100), test_ids,
                     skewed=skewed)
        _member_file(store / "arm" / f"member_{member}_validation.npz", rng,
                     [f"v{member}_{i}" for i in range(500)], skewed=skewed)
        files += [f"arm/member_{member}_test.npz", f"arm/member_{member}_validation.npz"]
    (store / "meta.json").write_text(json.dumps({
        "kind": "ddi_cil_head_logits_v1", "task": 7, "arms": ["arm"], "members": [0, 1, 2], "files": files,
        "task_of_class": {str(k): v for k, v in TASK_OF_CLASS.items()}}))


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(1)
    labels, predictions = rng.integers(0, 9, 400), rng.integers(0, 7, 400)    # classes 7, 8 never predicted
    expected = f1_score(labels, predictions, labels=list(range(10)), average=None, zero_division=0)
    assert np.allclose(head_study.per_class_f1(labels, predictions, 10), expected)


def test_study_selects_on_validation_and_fixes_task0_dominance(tmp_path):
    _store(tmp_path / "results" / "run")
    archive = head_study.main([str(tmp_path), "--out", str(tmp_path / "study")])
    assert archive.is_file()
    out = tmp_path / "study"
    selected = pd.read_csv(out / "selected.csv").set_index("method")
    curves = pd.read_csv(out / "curves.csv")
    assert set(selected.index) == set(head_study.METHODS)

    baseline = selected.loc["baseline"]
    assert baseline[["tau_norm", "tau_la", "tau_task"]].eq(0).all()
    # Validation choice is the argmax of the validation curve; test is read at that point.
    for method in ("tau_norm", "logit_adjust", "task_prior_adjust", "tau_norm+logit_adjust"):
        curve = curves[(curves.method == method) & (curves.split == "validation")]
        assert selected.loc[method, "validation_cil"] == pytest.approx(curve.cil_macro_f1.max())
        assert selected.loc[method, "validation_cil"] >= baseline.validation_cil
        # Every fix contains the baseline at tau = 0.
        zero = curve[(curve[["tau_norm", "tau_la", "tau_task"]] == 0).all(axis=1)]
        assert zero.cil_macro_f1.iloc[0] == pytest.approx(baseline.validation_cil)
    # The synthetic head over-weights task 0; the fixes recover the tail.
    assert selected.loc["logit_adjust", "test_cil"] > baseline.test_cil + 0.1
    assert selected.loc["tau_norm", "test_cil"] > baseline.test_cil + 0.05
    # Task-level shifts keep the order inside each task, so TIL does not move.
    assert selected.loc["task_prior_adjust", "test_til"] == pytest.approx(baseline.test_til)
    assert np.isnan(selected.loc["tau_norm+logit_adjust", "test_oracle_cil"])
    assert set(curves[curves.method == "tau_norm+logit_adjust"].split) == {"validation"}

    tasks = pd.read_csv(out / "task_f1_share.csv")
    share = tasks.groupby(["method", "split"]).predicted_share.sum()
    assert np.allclose(share, 1.0)
    assert "Selected fix per run" in (out / "SUMMARY.md").read_text(encoding="utf-8")


def test_baseline_must_match_packaged_diagnostics(tmp_path):
    run = tmp_path / "results" / "run"
    _store(run)
    pd.DataFrame([{"split": "test", "arm": "arm", "task": 7, "cil_macro_f1": 0.99}]).to_csv(
        run / "cil_til_balanced.csv", index=False)
    with pytest.raises(ValueError, match="packaged diagnostics"):
        head_study.run(tmp_path, out=tmp_path / "study")


def test_overlapping_validation_folds_are_rejected(tmp_path):
    run = tmp_path / "results" / "run"
    _store(run)
    store = run / "head_logits" / "arm"
    first = dict(np.load(store / "member_0_validation.npz"))
    np.savez_compressed(store / "member_1_validation.npz", **first)
    with pytest.raises(ValueError, match="overlap"):
        head_study.run(tmp_path, out=tmp_path / "study")
