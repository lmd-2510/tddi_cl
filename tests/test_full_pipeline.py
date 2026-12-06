"""Tiny CPU trajectory through all eight tasks, three members and final report."""
import hashlib
import json
import sys
import pytest
import numpy as np

from tests.test_fold_training import data, tiny, cli
from src.training import fold_training, train_cil as engine
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing
from src.eval.predictions import load_member_prediction_artifact
from src.eval.ensemble_ue import aggregate_member_predictions, export_offline_ensemble_artifact
from src.eval.threshold import (
    load_threshold_selection_config, select_confidence_threshold,
    export_frozen_threshold_artifact, load_frozen_threshold_artifact,
    evaluate_with_frozen_threshold, export_threshold_report,
)
from src.eval.report import build_final_report


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
@pytest.mark.parametrize("protocol", ["head_to_tail", "shuffled"])
def test_eight_task_ensemble_threshold_and_auto_protocol_report(data, tiny, monkeypatch, protocol):
    if protocol == "shuffled":
        spec = json.loads(data["tasks"].read_text())
        classes = [c for t in spec["tasks"] for c in t["classes"]]
        classes = np.random.default_rng(0).permutation(classes).tolist()
        offset = 0
        for task in spec["tasks"]:
            width = len(task["classes"])
            task["classes"] = classes[offset:offset + width]
            offset += width
        spec.update(protocol="shuffled", seed=0)
        data["tasks"].write_text(json.dumps(spec))
    monkeypatch.setattr(fold_training, "DEFAULT_META_COLS", ["drugid-drug_a", "drugid-drug_b"])
    root = data["root"] / "ensemble"
    for member in range(3):
        prep = prepare_fold_preprocessing(
            data["context"], task_file=data["tasks"], feature_columns=["x", "y"],
            member_id=member, validation_fold=member, policy="raw_identity")
        path = save_fold_preprocessing(prep, data["root"] / f"prep_member_{member}")
        command = cli(data, extra=[
            "--member-id", str(member), "--fold-preprocessing", str(path),
            "--outdir", str(root / f"member_{member}"), "--stop-after-task", "7",
            "--epochs", "1", "--export-member-predictions",
        ])
        command.remove("--validation-only")
        monkeypatch.setattr(sys, "argv", command)
        engine.main()
    config = load_threshold_selection_config("configs/eval_macro_f1_entropy.json")
    for task in range(8):
        output = root / "offline_evaluation" / f"task_{task}"
        ensembles = {}
        for split in ("validation", "test"):
            paths = [root / f"member_{m}/member_predictions/task_{task}/{split}.npz" for m in range(3)]
            artifact = aggregate_member_predictions(
                [load_member_prediction_artifact(p) for p in paths],
                source_artifact_paths=paths, ensemble_mode="stratified_3fold")
            target = output / ("oof.npz" if split == "validation" else "test.npz")
            export_offline_ensemble_artifact(artifact, target)
            ensembles[split] = artifact
        selected = select_confidence_threshold(
            ensembles["validation"], config, source_ensemble_path=output / "oof.npz")
        frozen_path = export_frozen_threshold_artifact(selected, output / "frozen_threshold.json")
        frozen = load_frozen_threshold_artifact(frozen_path, config_path=config.source_path)
        export_threshold_report(
            evaluate_with_frozen_threshold(ensembles["test"], frozen), output / "test_threshold_report.json")
    spec = json.loads(data["tasks"].read_text())
    (root / "full_manifest.json").write_text(json.dumps({"protocol": {
        "name": spec["protocol"], "tasks": spec["tasks"],
        "sha256": hashlib.sha256(data["tasks"].read_bytes()).hexdigest(),
    }}))
    paths = build_final_report(full_root=root)
    label = "ORDERED" if protocol == "head_to_tail" else "SHUFFLED"
    assert f"CB-Replay {label} Final Report" in paths["report"].read_text(encoding="utf-8")
    if protocol == "head_to_tail":
        _check_cl_diagnostics(root)


def _check_cl_diagnostics(root):
    """Post-hoc diagnostics read the exported member logits of a finished CL run."""
    import pandas as pd
    from src.eval import diagnose_run

    from tests.test_ddinet_merging_training import check_features, check_head_logits

    diagnose_run.main([str(root), "--device", "cpu", "--keep-logits", "--keep-features"])
    out = root / "diagnostics"
    check_head_logits(out, ["class_balanced_fixed_budget_replay"])
    check_features(out, ["class_balanced_fixed_budget_replay"], "cl")
    summary = pd.read_csv(out / "cil_til_balanced.csv")
    assert set(summary.split) == {"validation", "test"} and sorted(summary.task.unique()) == list(range(8))
    assert summary.balanced_macro_f1.notna().all()
    first = summary[summary.task == 0]
    assert (first.til_macro_f1 == first.cil_macro_f1).all()
    consistency = pd.read_csv(out / "consistency_check.csv")
    assert consistency.ok.astype(bool).all()
    # The test CIL equals the offline-evaluation full-set Macro-F1 of every task.
    assert (consistency.check == "cil_vs_packaged_macro_f1").sum() == 8
    head = pd.read_csv(out / "task_head_norms.csv")
    assert set(head.split) == {"validation", "test"} and set(head.member) == {0, 1, 2}
    assert pd.read_csv(out / "task_confusion.csv").groupby(["split", "task"])["count"].sum().gt(0).all()
    assert (out / "merging_ladder.csv").read_text().strip() == ""
    # Full-table head fix (in memory): tau = 0 reproduces the offline-evaluation final-task score exactly.
    from src.eval import final_head

    fixed = final_head.select(final_head.cl_source(root))
    report = json.loads((root / "offline_evaluation/task_7/test_threshold_report.json").read_text())
    assert abs(fixed["raw_test_macro_f1"] - report["full_set"]["macro_f1"]) < 1e-12
    assert fixed["head_validation_macro_f1"] >= fixed["raw_validation_macro_f1"]
