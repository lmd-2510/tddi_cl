import csv
import shutil
import zipfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.eval.ensemble_ue import aggregate_member_predictions, export_offline_ensemble_artifact
from src.eval.metrics import compute_classification_metrics
from src.eval.predictions import (
    MemberPredictionArtifact, MemberPredictionContext, PredictionProvenance, partition_identity_sha256,
)
from src.methods import our
from src.training import our_head_to_tail as run
from src.training.fold_run_setup import member_command
from src.utils.seed import resolve_seed_configuration


@pytest.fixture
def our_project(tmp_path, monkeypatch):
    for relative in ("configs/ordered_baseline.json", "configs/eval_macro_f1_entropy.json",
                     "study_assets/task_protocols/head_to_tail_tasks.json"):
        dest = tmp_path / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run.ROOT / relative, dest)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "load_full_config", partial(run.load_full_config, project_root=tmp_path))
    (tmp_path / "data").mkdir()
    return tmp_path


def test_tddi_check_and_training_use_server_data_directory(our_project, monkeypatch, capsys):
    root = our_project
    config = run.er_config("tddi", root / "base_er")
    expected = {split: root / "data" / f"{split}_extracted.parquet" for split in ("train", "validation", "test")}
    other_inputs = [Path(path) for key, path in config["inputs"].items() if key not in expected]
    shard = root / "study_assets/source_shard_cache_ordered_seed0_fold42/manifest.json"
    preprocessing = [Path(config["preprocessing"]["artifact_template"].format(member_id=m)) for m in range(3)]
    for path in [*expected.values(), *other_inputs, shard, *preprocessing]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("CIL_SOURCE_SHARD_CACHE_ROOT", "")
    monkeypatch.setenv("CIL_COMMON_TASK_CACHE_ROOT", "")
    run.main(["check", "--backbone", "tddi"])
    assert "[OK] OUR tddi" in capsys.readouterr().out
    assert not (root / "outputs").exists()
    for member in (0, 1, 2):
        command = member_command(config, member)
        for split, path in expected.items():
            assert command[command.index(f"--{split}") + 1] == str(path)


def test_legacy_parquet_set_and_explicit_overrides(our_project):
    root = our_project
    splits = ("train", "validation", "test")
    for split in splits:
        (root / "data" / f"{split}_extracted.parquet").touch()
    (root / "train_extracted.parquet").touch()
    custom_test = root / "held-out.parquet"
    config = run.load_full_config(root / "configs/ordered_baseline.json", overrides={"test": custom_test})
    assert config["inputs"]["test"] == str(custom_test)
    for split in ("train", "validation"):
        assert config["inputs"][split] == str(root / "data" / f"{split}_extracted.parquet")

    for split in ("validation", "test"):
        (root / f"{split}_extracted.parquet").touch()
    config = run.er_config("tddi", root / "base_er")
    for split in splits:
        assert config["inputs"][split] == str(root / f"{split}_extracted.parquet")


def test_fit_prior_correction_and_identity_on_float32_tie():
    classes = np.array([4, 19, 93])
    labels = np.array([4] * 8 + [19, 93])
    probabilities = np.array([[.95, .04, .01]] * 8 + [[.52, .46, .02], [.03, .02, .95]])
    oof = SimpleNamespace(context=SimpleNamespace(method="er", split="oof", task_id=1, ensemble_mode="stratified_3fold"),
                          raw_class_ids=classes, labels=labels, probabilities=probabilities,
                          predictions=classes[probabilities.argmax(1)], prediction_count=np.ones(10))
    fit = our.fit_oof(oof, [93])
    rules = fit["rules"]
    assert len(fit["candidates"]) == 15
    assert fit["oof_counts"] == [8, 1, 1]
    assert rules["our"]["oof_macro_f1"] == 1.0 > rules["er"]["oof_macro_f1"]
    assert rules["our"]["group"] == 0.0 and rules["our"]["within"] == .5
    assert rules["group_only"]["within"] == rules["within_only"]["group"] == 0.0
    group, within = our._prior_ratios(np.array(fit["oof_counts"]), np.array([False, False, True]))
    np.testing.assert_allclose(group * within, 1 / (3 * .5 * np.array([9/11, 2/11, 1.0])))

    tie = np.array([[.5, .5, 0]], dtype=np.float32)
    assert our.predict(tie, classes, rules["er"], er_predictions=np.array([19])).tolist() == [19]
    with pytest.raises(ValueError, match="class order"):
        our.predict(tie, classes[::-1], rules["our"])
    oof.context.split = "test"
    with pytest.raises(ValueError, match="out-of-fold"):
        our.fit_oof(oof, [93])


def test_task_zero_tie_prefers_er_and_smooths_absent_classes():
    oof = SimpleNamespace(context=SimpleNamespace(method="er", split="oof", task_id=0, ensemble_mode="stratified_3fold"),
                          raw_class_ids=np.array([12, 31]), labels=np.array([12]),
                          probabilities=np.array([[1., 0.]]), predictions=np.array([12]), prediction_count=np.ones(1))
    fit = our.fit_oof(oof, [12, 31])
    assert len(fit["candidates"]) == 3 and fit["oof_counts"] == [1, 0]
    assert fit["rules"]["our"] == fit["rules"]["er"]
    with pytest.raises(ValueError, match="arriving classes"):
        our.fit_oof(oof, [12, 93])


def test_selection_can_trade_accuracy_for_macro_f1():
    classes = np.array([10, 20])
    labels = np.array([10] * 8 + [20] * 2)
    probabilities = np.array([[.9, .1]] * 5 + [[.55, .45]] * 5)
    er = classes[probabilities.argmax(1)]
    oof = SimpleNamespace(context=SimpleNamespace(method="er", split="oof", task_id=0, ensemble_mode="stratified_3fold"),
                          raw_class_ids=classes, labels=labels, probabilities=probabilities,
                          predictions=er, prediction_count=np.ones(10))
    rules = our.fit_oof(oof, [10, 20])["rules"]
    adjusted = our.predict(probabilities, classes, rules["our"])
    assert rules["our"]["oof_macro_f1"] > rules["er"]["oof_macro_f1"]
    assert (adjusted == labels).mean() == .7 < .8 == (er == labels).mean()


def export_toy_predictions(source, manifest, task, split, seen):
    # Each seen class has one held-out example per fold. All members see the same test IDs.
    validation = split == "oof"
    labels = np.asarray(seen, dtype=np.int64)
    count = len(labels)
    probabilities = np.eye(count, dtype=np.float32) * .9 + .1 / count
    if not validation:
        probabilities[[0, 1]] = probabilities[[1, 0]]
    folds = np.repeat(np.arange(3, dtype=np.int16), count)
    oof_ids = np.array([f"dev-{m}-{c}" for m in range(3) for c in seen])
    all_sha = partition_identity_sha256(oof_ids, np.tile(labels, 3), folds)
    artifacts = []
    for m, member in enumerate(manifest["members"]):
        ids = oof_ids[m * count:(m + 1) * count] if validation else np.array([f"test-{c}" for c in seen])
        row_folds = np.full(count, m if validation else -1, dtype=np.int16)
        context = MemberPredictionContext(
            run_id=member["run_id"], method="er", method_protocol=run.METHOD_POLICIES["er"],
            task_id=task, split="validation" if validation else "test", member_id=m,
            experiment_seed=0, member_seed=member["member_seed"], ensemble_mode="stratified_3fold",
            fold_id=m, fold_count=3, fold_seed=42,
        )
        provenance = PredictionProvenance(
            assignment_sha256="a" * 64, fold_manifest_sha256="b" * 64, task_file_sha256=manifest["task_file_sha256"],
            study_contract_sha256="d" * 64, preprocessing_policy=manifest["preprocessing_policy"],
            preprocessing_member_id=m, preprocessing_sha256=str(m + 1) * 64, ranking_policy=manifest["ranking_policy"],
            buffer_policy="reservoir_uniform_v1", member_memory_budget=member["memory_budget"],
            global_memory_budget=manifest["global_slot_budget"], expected_partition_rows=count,
            expected_partition_sha256=partition_identity_sha256(ids, labels, row_folds),
            expected_oof_rows=3 * count if validation else None, expected_oof_sha256=all_sha if validation else None,
        )
        artifacts.append(MemberPredictionArtifact(context, ids, labels, labels, np.log(probabilities),
                                                  probabilities, row_folds, provenance))
    combined = aggregate_member_predictions(artifacts, ensemble_mode="stratified_3fold")
    path = export_offline_ensemble_artifact(combined, run.ensemble_path(source, task, split))
    return {"path": str(path), "sha256": run.file_hash(path)}


def toy_er_source(source, config):
    manifest = {
        "artifact_kind": run.MANIFEST_KIND, "method": "er", "training": config["training"], "model": config["model"],
        "protocol": {**config["protocol"], "tasks": config["tasks"]}, "task_file_sha256": config["protocol"]["sha256"],
        "study_scope": {"completed_tasks": list(range(8))}, "experiment_seed": 0, "fold_seed": 42,
        "members": [{"member_id": m, "validation_fold": m, "run_id": f"toy-member-{m}",
                     "member_seed": resolve_seed_configuration(0, m).member_seed,
                     "memory_budget": config["member_budgets"][str(m)]} for m in range(3)],
        "global_slot_budget": config["global_slot_budget"], "evaluations": [],
        "preprocessing_policy": config["preprocessing"]["policy"], "ranking_policy": config["replay"]["ranking_policy"],
    }
    seen = []
    for task, spec in enumerate(config["tasks"]):
        seen = sorted(seen + spec["classes"])
        artifacts = {f"{s}_ensemble": export_toy_predictions(source, manifest, task, s, seen) for s in ("oof", "test")}
        manifest["evaluations"].append({"task_id": task, "artifacts": artifacts})
    run.write_json(source / "full_manifest.json", manifest)
    return manifest


@pytest.mark.parametrize(("backbone", "variant"), [("tddi", "tddi_paper_member"), ("ddinet", "ddinet_multiclass_cil"),
                                                   ("mfp", "mfp_siamese_member")])
def test_locked_er_training_route(tmp_path, monkeypatch, backbone, variant):
    output = tmp_path / "our"
    base = output / "base_er"
    calls = []
    monkeypatch.setattr(run, "choose_source", lambda *args: (base, {"method": "our", "backbone": backbone}))
    monkeypatch.setattr(run, "check_training_assets", lambda name, cfg: calls.append(("assets", name)))

    def train(config):
        calls.append(("train", config["model"]["variant"]))
        assert config["training"]["method"] == "er" and config["training"]["loss_variant"] == "cross_entropy"
        assert config["execution"]["stop_after_task"] == 7
        assert config["replay"]["fraction"] == .5 and config["member_budgets"] == dict.fromkeys(("0", "1", "2"), 27778)
        assert config["output_root"] == str(base)
        return base / "full_manifest.json"

    monkeypatch.setattr(run, "execute_full", train)
    monkeypatch.setattr(run, "checked_manifest", lambda *args: {"trained": True})
    monkeypatch.setattr(run, "calibrate", lambda s, o, manifest, b: calls.append(("calibrate", b, manifest["trained"])))
    run.main(["run", "--backbone", backbone, "--output-root", str(output)])
    assert calls == [("assets", backbone), ("train", variant), ("calibrate", backbone, True)]


def test_calibration_from_real_format_exports_and_interrupted_resume(tmp_path, monkeypatch):
    source = tmp_path / "outputs" / "er_head_to_tail_fixed_head_full_seed0_20261103T032635Z"
    output = tmp_path / "our"
    config = run.er_config("tddi", source)
    manifest = toy_er_source(source, config)
    manifest_path = source / "full_manifest.json"
    args = ["--backbone", "tddi", "--er-root", str(source), "--output-root", str(output)]
    monkeypatch.setattr(run, "execute_full", lambda *args: pytest.fail("Completed ER must be reused"))
    with monkeypatch.context() as c:
        c.setattr(run, "ROOT", tmp_path)
        monitor = tmp_path / "outputs" / "er_head_to_tail_full_monitor"
        run.atomic_text(monitor / "latest.txt", str(monitor / "interrupted_run"))
        assert run.choose_source("tddi", output, None)[0] == source
        assert run.choose_source("mfp", output, None)[0] == output / "base_er"
        with pytest.raises(ValueError, match="outside"):
            run.choose_source("tddi", source / "member_0", source)
    run.main(["check", *args])
    assert not output.exists()
    with pytest.raises(ValueError, match="model"):
        run.checked_manifest(source, run.er_config("mfp", source))

    # An unreadable test export must leave a valid frozen OOF rule on disk.
    test_record = manifest["evaluations"][0]["artifacts"]["test_ensemble"]
    original_sha = test_record["sha256"]
    test_record["sha256"] = "0" * 64
    run.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="SHA256"):
        run.main(["run", *args])
    frozen = output / "task_0" / "frozen_rule.json"
    frozen_before = frozen.read_bytes()
    assert not (output / "task_0" / "test_metrics.json").exists()
    test_record["sha256"] = original_sha
    run.write_json(manifest_path, manifest)
    run.main(["run", *args])
    assert frozen.read_bytes() == frozen_before

    with (output / "final_results" / "ensemble3_ordered_paper_table.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["task_id"]) for r in rows] == list(range(8))
    assert rows[0]["our_old_macro_f1"] == ""
    last = rows[-1]
    test = run.load_split(source, manifest, 7, "test")
    official = compute_classification_metrics(test.labels, test.predictions, labels=test.raw_class_ids.tolist())
    assert int(last["seen_classes"]) == 178 and float(last["coverage"]) == 1.0
    assert float(last["er_macro_f1"]) == float(last["full_macro_f1"]) == official["macro_f1"] < 1.0
    review = output / "our_tddi_head_to_tail_seed0_metrics_review.zip"
    with zipfile.ZipFile(review) as archive:
        assert len(archive.namelist()) == 18
        assert all(name.endswith((".json", ".csv")) for name in archive.namelist())
    monkeypatch.setattr(run, "load_split", lambda *args: pytest.fail("Completed tasks must be reused"))
    run.main(["run", *args])
