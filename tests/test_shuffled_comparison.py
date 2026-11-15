"""Batch durability, safe cleanup, protocol recipes and merging expert resume."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

import pytest
import torch

from tests.test_fold_training import data, tiny, cli
from src.training import shuffled_comparison as batch
from src.training import model_merging_training as merging
from src.training import train_cil as engine
from src.training.fold_ensemble3_full import load_full_config
from src.training.fold_run_setup import member_command
from src.training.merging_resume import ResumableExpertTrainer
from src.training.replay_checkpoint import fold_state_digest
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing


@pytest.fixture(autouse=True)
def isolate_cache_environment(monkeypatch):
    for key in ("CIL_SOURCE_SHARD_CACHE_ROOT", "CIL_COMMON_TASK_CACHE_ROOT", "CIL_DDINET_FINGERPRINT_CACHE", "CIL_MFP_FINGERPRINT_CACHE"):
        monkeypatch.setenv(key, os.environ.get(key, ""))


def test_all_27_recipes_preserve_backbone_presets(tmp_path, monkeypatch):
    monkeypatch.setenv("CIL_DDINET_FINGERPRINT_CACHE", str(tmp_path / "ddinet"))
    monkeypatch.setenv("CIL_MFP_FINGERPRINT_CACHE", str(tmp_path / "mfp"))
    for backbone in batch.BACKBONES:
        for method in batch.METHODS:
            recipe = batch.comparison_recipe(backbone, method, tmp_path / f"{backbone}_{method}")
            assert recipe["protocol"]["id"] == "SHUFFLED"
            assert recipe["protocol"]["name"] == "shuffled"
            assert recipe["protocol"]["layout"] == [38] + [20] * 7
            recipe_path = tmp_path / "recipe.json"
            batch.write_json(recipe_path, recipe)
            config = load_full_config(recipe_path, overrides={"method": method if method not in batch.MERGING else "er"})
            args = engine.parse_args(member_command(config, 0)[2:])
            if method in batch.MERGING:
                args.method = method
            assert (args.seed, args.fold_seed, args.stop_after_task) == (0, 42, 7)
            assert args.epochs == (200 if backbone == "mfp" else 30)
            assert args.patience == 5
            assert args.batch_size == (512 if backbone == "mfp" else 64)
            assert args.effective_batch_size == (512 if backbone == "mfp" else 1024)
            assert args.lr == (0.0001 if backbone == "mfp" else 0.001)
            assert args.variant == {"tddi": "tddi_paper_member", "ddinet": "ddinet_multiclass_cil", "mfp": "mfp_siamese_member"}[backbone]
            if backbone == "ddinet" and method == "upcl":
                assert config["model"]["hidden_dims"][-1] == 256


def test_queue_stops_retains_failure_resumes_and_cleans_27(tmp_path):
    root = tmp_path / "batch"
    untouched = tmp_path / "old_head_to_tail"
    untouched.mkdir()
    (untouched / "checkpoint.pt").write_text("keep")
    calls = Counter()

    def execute(root, backbone, method):
        key = f"{backbone}_{method}"
        calls[key] += 1
        home = root / "work" / key
        (home / "output").mkdir(parents=True, exist_ok=True)
        (home / "monitor").mkdir(exist_ok=True)
        (home / "monitor/main.log").write_text("diagnostics")
        (home / "output/model.pt").write_text("large checkpoint")
        if key == "tddi_ider" and calls[key] == 1:
            raise RuntimeError("simulated failure")
        return (batch.BACKBONES.index(backbone) * 9 + batch.METHODS.index(method) + 1) / 100

    with pytest.raises(RuntimeError, match="simulated failure"):
        batch.run_batch(root, execute=execute, prepare=lambda root: None)
    state = batch.read_json(root / "state.json")
    assert len(state["results"]) == 3 and state["status"] == "failed"
    assert (root / "work/tddi_ider/monitor/main.log").exists()
    assert not (root / "work/tddi_ewc").exists()
    assert "tddi_upcl" not in calls
    batch.run_batch(root, execute=execute, prepare=lambda root: None)
    state = batch.read_json(root / "state.json")
    assert state["status"] == "complete" and len(state["results"]) == 27
    assert calls["tddi_ewc"] == 1 and calls["tddi_ider"] == 2
    assert not list((root / "work").iterdir())
    with (root / "macro_f1.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 27 and set(rows[0]) == {"method", "backbone", "macro_f1"}
    table_rows = [line for line in (root / "MACRO_F1_COMPARISON.md").read_text(encoding="utf-8").splitlines() if line.startswith("| ")][2:]
    assert len(table_rows) == 9 and all("—" not in row for row in table_rows)
    assert (untouched / "checkpoint.pt").read_text() == "keep"
    batch.run_batch(root, execute=lambda *args: pytest.fail("Completed runs must be reused"),
                    prepare=lambda root: pytest.fail("Completed batch needs no new data preparation"))


def test_result_survives_interrupted_table_publish(tmp_path, monkeypatch):
    root = tmp_path / "batch"
    calls = []
    original = batch.render_results

    def fail_publish(root, state):
        raise OSError("disk full while writing table")

    def execute(root, backbone, method):
        calls.append((backbone, method))
        home = root / "work" / f"{backbone}_{method}"
        home.mkdir(parents=True, exist_ok=True)
        return 0.25

    monkeypatch.setattr(batch, "render_results", fail_publish)
    with pytest.raises(OSError, match="disk full"):
        batch.run_batch(root, execute=execute, prepare=lambda root: None)
    assert (root / "work/tddi_ewc").exists()
    assert batch.read_json(root / "state.json")["results"]["tddi_ewc"] == 0.25
    monkeypatch.setattr(batch, "render_results", original)
    batch.run_batch(root, execute=execute, prepare=lambda root: None)
    assert calls.count(("tddi", "ewc")) == 1
    assert len(calls) == 27


def test_cleanup_rejects_parent_and_unrelated_directories(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "data"
    outside.mkdir()
    for target in (outside, work, tmp_path):
        with pytest.raises(ValueError, match="Refusing cleanup"):
            batch.remove_owned_directory(target, work)
    assert outside.exists() and work.exists()


def test_saved_combo_metric_needs_no_new_process(tmp_path, monkeypatch):
    home = tmp_path / "work/mfp_magmax"
    batch.write_json(home / "macro_f1.json", {"method": "magmax", "backbone": "mfp", "task_id": 7, "macro_f1": 0.3})
    monkeypatch.setattr(batch, "run_process", lambda *args: pytest.fail("The durable metric already exists"))
    assert batch.execute_combo(tmp_path, "mfp", "magmax") == 0.3


@pytest.mark.parametrize("backbone", ["tddi", "mfp"])
def test_cl_combo_retains_full_coverage_macro_f1(tmp_path, monkeypatch, backbone):
    from src.training import fold_ensemble3_full

    root = tmp_path / "batch"
    partial = root / "work" / f"{backbone}_ewc" / "output/member_0"
    partial.mkdir(parents=True)
    (partial / "failed_task.log").write_text("interrupted before first boundary")

    def execute(config, **kwargs):
        assert config["protocol"]["name"] == "shuffled"
        assert config["training"]["method"] == "ewc"
        output = Path(config["output_root"])
        report = {"task_id": 7, "evaluation_split": "test", "raw_class_ids": list(range(178)),
                  "full_set": {"macro_f1": 0.4}, "threshold_score_selective_metrics": {"macro_f1": 0.9}}
        batch.write_json(output / config["evaluation"]["ensemble_namespace"] / "task_7/test_threshold_report.json", report)
        return output / "full_manifest.json"

    monkeypatch.setattr(fold_ensemble3_full, "execute_full", execute)
    for key in ("CIL_SOURCE_SHARD_CACHE_ROOT", "CIL_COMMON_TASK_CACHE_ROOT", "CIL_DDINET_FINGERPRINT_CACHE", "CIL_MFP_FINGERPRINT_CACHE"):
        monkeypatch.delenv(key, raising=False)
    batch.run_combo(root, backbone, "ewc")
    result = batch.read_json(root / "work" / f"{backbone}_ewc" / "macro_f1.json")
    assert result["macro_f1"] == 0.4
    assert len(list((partial.parents[1] / "interrupted").glob("member_0_*"))) == 1


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_prepare_shuffled_assets_once_and_validate_reuse(data, tmp_path, monkeypatch):
    from src.data.morgan_fingerprints import MorganFingerprintConfig, build_morgan_fingerprint_cache
    from src.data.source_shard_cache import load_source_shard

    spec = batch.read_json(data["tasks"])
    spec.update(protocol="shuffled", seed=0)
    data["tasks"].write_text(json.dumps(spec))
    monkeypatch.setattr(batch, "PROJECT_ROOT", data["root"])
    monkeypatch.setattr(batch, "TASK_FILE", data["tasks"])
    inputs = {**data["paths"], "feature_cols": data["cols"],
              "fold_assignments": data["folds"] / "fold_assignments.parquet", "fold_manifest": data["folds"] / "fold_manifest.json"}
    monkeypatch.setattr(batch, "input_paths", lambda: inputs)
    paths = batch.asset_paths()
    records = {"B": "CCO"}
    for split, count in (("train", 534), ("validation", 534), ("test", 178)):
        records.update({f"{split}_{i}": "CC" for i in range(count)})
    for backbone, bits, consumer in (("ddinet", 1024, "ddinet"), ("mfp", 2048, "mfp_siamese")):
        build_morgan_fingerprint_cache(paths[backbone], records, config=MorganFingerprintConfig(n_bits=bits, consumer=consumer))
    root = tmp_path / "batch"
    batch.prepare_assets(root)
    signature = batch.read_json(root / "assets.json")
    batch.prepare_assets(root)
    assert batch.read_json(root / "assets.json") == signature
    arrays = load_source_shard(paths["source"], member_id=0, task_id=0, validation_fold=0, role="train", feature_columns=["x", "y"])
    assert set(arrays.labels) == set(spec["tasks"][0]["classes"])
    for member in range(3):
        for key in ("standard", "raw"):
            assert (paths[key] / f"member_{member}/fold_preprocessing.json").exists()


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_mfp_merging_combo_three_members_and_reuse(data, tiny, monkeypatch):
    from src.data.morgan_fingerprints import MorganFingerprintConfig, build_morgan_fingerprint_cache
    from src.models.mfp_siamese_member import MFPSiameseMember, MFPSiameseMemberConfig, MFP_SIAMESE_SINGLETON_BN_POLICY

    spec = batch.read_json(data["tasks"])
    spec.update(protocol="shuffled", seed=0)
    data["tasks"].write_text(json.dumps(spec))
    monkeypatch.setattr(batch, "TASK_FILE", data["tasks"])
    monkeypatch.setattr(batch, "input_paths", lambda: {**data["paths"], "feature_cols": data["cols"],
        "fold_assignments": data["folds"] / "fold_assignments.parquet", "fold_manifest": data["folds"] / "fold_manifest.json"})
    paths = {key: data["root"] / key for key in batch.asset_paths()}
    monkeypatch.setattr(batch, "asset_paths", lambda: paths)
    records = {"B": "CCO"}
    for split, count in (("train", 534), ("validation", 534), ("test", 178)):
        records.update({f"{split}_{i}": "CC" for i in range(count)})
    build_morgan_fingerprint_cache(paths["mfp"], records, config=MorganFingerprintConfig(n_bits=2048, consumer="mfp_siamese"))
    for member in range(3):
        prep = prepare_fold_preprocessing(data["context"], task_file=data["tasks"], feature_columns=["x", "y"],
            member_id=member, validation_fold=member, policy="raw_identity")
        save_fold_preprocessing(prep, paths["raw"] / f"member_{member}")
    monkeypatch.setattr(merging, "DEFAULT_META_COLS", ["drugid-drug_a", "drugid-drug_b"])

    def expand(previous, previous_map, class_map, **kwargs):
        assert kwargs["input_dim"] == 4096
        return MFPSiameseMember(MFPSiameseMemberConfig(encoder_hidden_dim=8, drug_latent_dim=4,
            classifier_hidden_dim=8, dropout=0.0, singleton_batchnorm_policy=MFP_SIAMESE_SINGLETON_BN_POLICY))

    parse = engine.parse_args

    def small_args(command):
        args = parse(command)
        args.epochs = 1
        args.batch_size = args.effective_batch_size = 79
        args.device = "cpu"
        return args

    monkeypatch.setattr(engine, "expand_model_for_seen_classes", expand)
    monkeypatch.setattr(engine, "parse_args", small_args)
    root = data["root"] / "batch"
    batch.run_combo(root, "mfp", "magmax")
    result_path = root / "work/mfp_magmax/macro_f1.json"
    result = batch.read_json(result_path)
    assert 0 <= result["macro_f1"] <= 1
    monkeypatch.setattr(merging, "_train_expert", lambda *args, **kwargs: pytest.fail("All three members are complete"))
    batch.run_combo(root, "mfp", "magmax")
    assert batch.read_json(result_path) == result


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
@pytest.mark.parametrize("method", ["task_arithmetic", "ties", "opcm", "magmax"])
def test_shuffled_merging_resume_matches_uninterrupted(data, tiny, monkeypatch, method):
    spec = batch.read_json(data["tasks"])
    spec.update(protocol="shuffled", seed=0)
    data["tasks"].write_text(json.dumps(spec))
    prep = prepare_fold_preprocessing(
        data["context"], task_file=data["tasks"], feature_columns=["x", "y"],
        member_id=0, validation_fold=0, policy="task0_standard_frozen",
    )
    prep_path = save_fold_preprocessing(prep, data["root"] / "shuffled_preprocessing")
    monkeypatch.setattr(merging, "DEFAULT_META_COLS", ["drugid-drug_a", "drugid-drug_b"])

    def arguments(name):
        return engine.parse_args(cli(data, extra=[
            "--method", method, "--fold-preprocessing", str(prep_path),
            "--preprocessing-policy", "task0_standard_frozen", "--epochs", "1",
            "--batch-size", "79", "--stop-after-task", "7", "--outdir", str(data["root"] / name),
        ])[1:])

    reference = arguments("reference")
    merging.run_model_merging_member(reference, engine=engine)
    interrupted = arguments("interrupted")
    trained = []

    def train(args, **kwargs):
        trained.append(kwargs["task_id"])
        return merging._train_expert(args, **kwargs)

    class InterruptedTrainer(ResumableExpertTrainer):
        def save(self, payload, path):
            super().save(payload, path)
            if payload["task_id"] == 1:
                raise RuntimeError("interruption after expert checkpoint")

    with pytest.raises(RuntimeError, match="interruption after expert"):
        merging.run_model_merging_member(
            interrupted, engine=engine, expert_trainer=InterruptedTrainer(train, interrupted.outdir))
    assert trained == [0, 1]
    merging.run_model_merging_member(
        interrupted, engine=engine, expert_trainer=ResumableExpertTrainer(train, interrupted.outdir))
    assert trained == list(range(8))
    for task in range(8):
        expected = torch.load(reference.outdir / f"merged/task_{task}/model.pt", weights_only=True)["model_state"]
        actual = torch.load(interrupted.outdir / f"merged/task_{task}/model.pt", weights_only=True)["model_state"]
        assert fold_state_digest(expected) == fold_state_digest(actual)
    assert batch.read_json(interrupted.outdir / "run_config.json")["protocol"] == "shuffled"
