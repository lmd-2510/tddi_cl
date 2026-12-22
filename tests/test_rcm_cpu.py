"""scripts/rcm_cpu.py: per-member jobs + aggregate give the same result as rcm.run_protocol."""
import importlib.util
import os
from pathlib import Path

import pytest

from tests.test_fold_training import data, tiny  # noqa: F401  (fixtures)
from src.training import full_table as table
from src.training import model_merging_training as merging
from src.training import rcm, rcm_balanced
from src.training import train_cil as engine
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing

SPEC = importlib.util.spec_from_file_location("rcm_cpu", Path(__file__).resolve().parents[1] / "scripts/rcm_cpu.py")
rcm_cpu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rcm_cpu)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):
    for key in ("CIL_SOURCE_SHARD_CACHE_ROOT", "CIL_COMMON_TASK_CACHE_ROOT", "CIL_DDINET_FINGERPRINT_CACHE",
                "CIL_MFP_FINGERPRINT_CACHE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    # rcm_cpu patches table.config_overrides; restore it after the test.
    monkeypatch.setattr(table, "config_overrides", table.config_overrides)
    yield
    rcm_balanced.uninstall()


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_member_jobs_then_aggregate(data, tiny, monkeypatch):
    monkeypatch.setattr(table, "task_file", lambda protocol: data["tasks"])
    monkeypatch.setattr(table, "input_paths", lambda: {**data["paths"], "feature_cols": data["cols"],
        "fold_assignments": data["folds"] / "fold_assignments.parquet", "fold_manifest": data["folds"] / "fold_manifest.json"})
    paths = {key: data["root"] / key for key in table.asset_paths("head_to_tail")}
    monkeypatch.setattr(table, "asset_paths", lambda protocol: paths)
    for member in range(3):
        prep = prepare_fold_preprocessing(data["context"], task_file=data["tasks"], feature_columns=["x", "y"],
                                          member_id=member, validation_fold=member, policy="task0_standard_frozen")
        save_fold_preprocessing(prep, paths["tddi"] / f"member_{member}")
    monkeypatch.setattr(merging, "DEFAULT_META_COLS", ["drugid-drug_a", "drugid-drug_b"])
    parse = engine.parse_args
    devices = []

    def small_args(command):
        args = parse(command)
        devices.append(args.device)
        args.epochs = 1
        args.batch_size = args.effective_batch_size = 79
        return args

    monkeypatch.setattr(engine, "parse_args", small_args)
    root = data["root"] / "rcm_cpu"
    with pytest.raises(SystemExit):
        rcm_cpu.main(["--protocol", "head_to_tail", "--aggregate", "--root", str(root)])
    for member in range(3):
        rcm_cpu.main(["--protocol", "head_to_tail", "--member", str(member), "--root", str(root)])
    assert devices and set(devices) == {"cpu"}
    monkeypatch.setattr(merging, "_train_expert", lambda *a, **k: pytest.fail("members are complete"))
    rcm_cpu.main(["--protocol", "head_to_tail", "--aggregate", "--root", str(root)])
    result = rcm.read_json(root / "work/head_to_tail/result.json")
    assert set(result["branches"]) == set(rcm.BRANCHES)
    assert all(len(row["ensemble_macro_f1_by_task"]) == 8 for row in result["branches"].values())
    assert (root / "RCM_RESULTS.md").is_file() and (root / "rcm_review.zip").is_file()


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_balanced_flag_runs_rcm_b_and_records_its_plan(data, tiny, monkeypatch):
    monkeypatch.setattr(table, "task_file", lambda protocol: data["tasks"])
    monkeypatch.setattr(table, "input_paths", lambda: {**data["paths"], "feature_cols": data["cols"],
        "fold_assignments": data["folds"] / "fold_assignments.parquet", "fold_manifest": data["folds"] / "fold_manifest.json"})
    paths = {key: data["root"] / key for key in table.asset_paths("head_to_tail")}
    monkeypatch.setattr(table, "asset_paths", lambda protocol: paths)
    for member in range(3):
        prep = prepare_fold_preprocessing(data["context"], task_file=data["tasks"], feature_columns=["x", "y"],
                                          member_id=member, validation_fold=member, policy="task0_standard_frozen")
        save_fold_preprocessing(prep, paths["tddi"] / f"member_{member}")
    monkeypatch.setattr(merging, "DEFAULT_META_COLS", ["drugid-drug_a", "drugid-drug_b"])
    parse = engine.parse_args

    def small_args(command):
        args = parse(command)
        args.epochs = 1
        args.batch_size = args.effective_batch_size = 79
        return args

    monkeypatch.setattr(engine, "parse_args", small_args)
    weighted = []
    original = rcm_balanced.weighted_input_covariances
    monkeypatch.setattr(rcm_balanced, "weighted_input_covariances",
                        lambda *a, **k: weighted.append(1) or original(*a, **k))
    root = data["root"] / "rcm_balanced_cpu"
    for member in range(3):
        rcm_cpu.main(["--balanced", "--protocol", "head_to_tail", "--member", str(member), "--root", str(root)])
        rcm_balanced.uninstall()                  # each job is its own process; mimic that
    assert len(weighted) == 3 * (7 + 8)
    rcm_cpu.main(["--balanced", "--protocol", "head_to_tail", "--aggregate", "--root", str(root)])
    assert rcm.read_json(root / "state.json")["plan"]["kind"] == "rcm_class_balanced_gram_v1"
    assert "RCM-B" in (root / "RCM_RESULTS.md").read_text(encoding="utf-8")
