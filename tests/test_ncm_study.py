"""Stage-2c NCM / probe study on a synthetic feature store with a broken tail head."""
import json

import numpy as np
import pandas as pd
import pytest

from src.eval import ncm_study

CLASSES = np.arange(200, 216)                     # 16 classes, 2 per task (tasks 0..7)
TASK_OF_CLASS = {int(c): i // 2 for i, c in enumerate(CLASSES)}
DIM = 8


def _store(directory, seed=0):
    """Features cluster cleanly by class; the head only knows tasks 0-3 (tail rows near zero)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(len(CLASSES), DIM)) * 3
    weight = centers.copy()
    weight[8:] *= 0.05                             # tasks 4-7: untrained rows
    store = directory / "features"
    (store / "arm").mkdir(parents=True)
    files = []
    test_labels = rng.choice(CLASSES, 400)
    test_ids = np.asarray([f"t{i}" for i in range(400)])
    test_x = centers[np.searchsorted(CLASSES, test_labels)] + rng.normal(size=(400, DIM))
    for member in range(3):
        for split, n in (("train", 600), ("validation", 300), ("test", 400)):
            if split == "test":
                labels, x, ids = test_labels, test_x, test_ids
            else:
                labels = rng.choice(CLASSES, n)
                x = centers[np.searchsorted(CLASSES, labels)] + rng.normal(size=(n, DIM))
                ids = np.asarray([f"{split}{member}_{i}" for i in range(n)])
            np.savez_compressed(store / "arm" / f"member_{member}_{split}.npz", features=x.astype(np.float16),
                                labels=labels, sample_ids=ids.astype(np.str_), class_ids=CLASSES,
                                head_weight=weight.astype(np.float32), head_bias=np.zeros(len(CLASSES), np.float32))
            files.append(f"arm/member_{member}_{split}.npz")
    (store / "meta.json").write_text(json.dumps({
        "kind": "ddi_cil_features_v1", "task": 7, "arms": ["arm"], "files": files,
        "task_of_class": {str(k): v for k, v in TASK_OF_CLASS.items()}}))


def test_ncm_recovers_the_tail_that_the_learned_head_loses(tmp_path):
    _store(tmp_path / "run")
    out = ncm_study.main([str(tmp_path / "run"), "--name", "er", "--device", "cpu"])
    selected = pd.read_csv(out / "ncm_selected.csv").set_index("method")
    assert list(selected.index) == ["learned_head", "ncm_cosine", "ncm_centered", "imprinted_tail",
                                    "linear_probe_balanced"]
    assert (selected.run == "er").all() and not selected.loc["learned_head", "oracle"]
    assert selected.drop(index="learned_head").oracle.all()
    head = selected.loc["learned_head"]
    for method in ("ncm_cosine", "ncm_centered", "imprinted_tail", "linear_probe_balanced"):
        assert selected.loc[method, "test_tail_f1"] > head.test_tail_f1 + 0.3
    # The hybrid replaces exactly the broken tail: tasks >= 4 chosen on validation.
    params = json.loads(selected.loc["imprinted_tail", "params"])
    assert params["first_task"] <= 4 and selected.loc["imprinted_tail", "grid_points"] == 7 * 8
    tasks = pd.read_csv(out / "ncm_task_f1.csv")
    assert np.allclose(tasks.groupby(["method", "split"]).predicted_share.sum(), 1.0)
    assert "Stage 2c" in (out / "NCM_SUMMARY.md").read_text(encoding="utf-8")


def test_learned_head_must_reproduce_the_run(tmp_path):
    run = tmp_path / "run"
    _store(run)
    pd.DataFrame([{"split": "test", "arm": "arm", "task": 7, "cil_macro_f1": 0.999}]).to_csv(
        run / "cil_til_balanced.csv", index=False)
    with pytest.raises(ValueError, match="features do not match"):
        ncm_study.main([str(run), "--device", "cpu"])


def test_batch_root_mode_reads_every_run(tmp_path):
    for name in ("er", "opcm_task0"):
        _store(tmp_path / "results" / name)
    out = ncm_study.main([str(tmp_path), "--device", "cpu"])
    assert out == tmp_path / "ncm_study"
    assert set(pd.read_csv(out / "ncm_selected.csv").run) == {"er", "opcm_task0"}
