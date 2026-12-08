"""Full 54-run table: recipes, column order, durable resume/cleanup and the in-memory new head."""
import csv
import json
import os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from tests.test_fold_training import data, tiny  # noqa: F401  (fixtures)
from src.eval import final_head
from src.eval import head_study as hs
from src.training import full_table as table
from src.training import model_merging_training as merging
from src.training import train_cil as engine
from src.training.fold_ensemble3_full import load_full_config
from src.training.fold_run_setup import member_command
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing


@pytest.fixture(autouse=True)
def isolate_cache_environment(monkeypatch):
    for key in ("CIL_SOURCE_SHARD_CACHE_ROOT", "CIL_COMMON_TASK_CACHE_ROOT", "CIL_DDINET_FINGERPRINT_CACHE", "CIL_MFP_FINGERPRINT_CACHE"):
        monkeypatch.setenv(key, os.environ.get(key, ""))


def fake_result(protocol, backbone, method, value=0.3):
    return {"protocol": protocol, "backbone": backbone, "method": method, "task_id": 7,
            "head_test_macro_f1": value + 0.1, "raw_test_macro_f1": value, "head_validation_macro_f1": value + 0.05,
            "raw_validation_macro_f1": value, "tau_norm": 0.5, "tau_la": 1.0, "head_test_new_task_f1": 0.2,
            "head_test_old_tasks_f1": 0.4, "raw_check_abs_difference": 0.0}


def test_all_54_recipes_keep_presets_protocols_and_task0_base(tmp_path, monkeypatch):
    monkeypatch.setenv("CIL_DDINET_FINGERPRINT_CACHE", str(tmp_path / "ddinet"))
    monkeypatch.setenv("CIL_MFP_FINGERPRINT_CACHE", str(tmp_path / "mfp"))
    assert len(table.COMBOS) == 54
    # Column order of the table: protocol, then backbone, then the 9 methods.
    assert table.COMBOS[:9] == tuple(("head_to_tail", "tddi", m) for m in table.METHODS)
    assert table.COMBOS[9][1] == "ddinet" and table.COMBOS[27] == ("shuffled", "tddi", "ewc")
    for protocol, backbone, method in table.COMBOS:
        output = tmp_path / table.key_of(protocol, backbone, method)
        recipe = table.table_recipe(protocol, backbone, method, output)
        assert recipe["protocol"]["name"] == protocol
        assert recipe["protocol"]["id"] == ("ORDERED" if protocol == "head_to_tail" else "SHUFFLED")
        assert recipe["protocol"]["layout"] == [38] + [20] * 7
        assert Path(recipe["protocol"]["task_file"]) == table.task_file(protocol)
        assert recipe["preprocessing"]["artifact_template"].startswith(str(table.asset_paths(protocol)[backbone]))
        path = tmp_path / "recipe.json"
        table.write_json(path, recipe)
        config = load_full_config(path, overrides=table.config_overrides(method, output))
        args = engine.parse_args(member_command(config, 0)[2:])
        assert (args.seed, args.fold_seed, args.stop_after_task) == (0, 42, 7)
        assert args.epochs == (200 if backbone == "mfp" else 30)
        assert args.batch_size == (512 if backbone == "mfp" else 64)
        assert args.variant == {"tddi": "tddi_paper_member", "ddinet": "ddinet_multiclass_cil", "mfp": "mfp_siamese_member"}[backbone]
        assert args.preprocessing_policy == table.preprocessing_policy(backbone)
        if backbone == "ddinet" and method == "upcl":
            assert config["model"]["hidden_dims"][-1] == 256
        if method in table.MERGING:
            merged = table._merging_member_args(engine, config, method, 1, tmp_path / "source")
            assert merged.method == method and merged.member_id == 1
            assert getattr(merged, "merging_base", "shared_initialization") == (
                "task0" if method in {"opcm", "magmax"} else "shared_initialization")
    # Head-to-tail reuses the launchers' assets; shuffled shares one raw preprocessing for DDINet/MFP.
    h2t = table.asset_paths("head_to_tail")
    assert h2t["tddi"].name == "preprocessing_ordered_seed0_fold42"
    assert (h2t["ddinet"].name, h2t["mfp"].name) == ("preprocessing_ddinet_seed0_fold42", "preprocessing_mfp_seed0_fold42")
    shuffled = table.asset_paths("shuffled")
    assert shuffled["ddinet"] == shuffled["mfp"] != shuffled["tddi"]


def test_queue_column_order_failure_resume_cleanup_and_head_only_table(tmp_path):
    root = tmp_path / "batch"
    order, calls = [], Counter()
    prepared = []

    def execute(root, protocol, backbone, method):
        key = table.key_of(protocol, backbone, method)
        calls[key] += 1
        order.append(key)
        home = root / "work" / key
        (home / "output").mkdir(parents=True, exist_ok=True)
        (home / "output/model.pt").write_text("large checkpoint")
        if key == "head_to_tail_tddi_ider" and calls[key] == 1:
            raise RuntimeError("simulated failure")
        return fake_result(protocol, backbone, method, (table.COMBOS.index((protocol, backbone, method)) + 1) / 100)

    with pytest.raises(RuntimeError, match="simulated failure"):
        table.run_batch(root, execute=execute, prepare=lambda root, protocols: prepared.append(list(protocols)))
    state = table.read_json(root / "state.json")
    assert state["status"] == "failed" and len(state["results"]) == 3
    assert (root / "work/head_to_tail_tddi_ider").exists() and not (root / "work/head_to_tail_tddi_ewc").exists()
    table.run_batch(root, execute=execute, prepare=lambda root, protocols: prepared.append(list(protocols)))
    state = table.read_json(root / "state.json")
    assert state["status"] == "complete" and len(state["results"]) == 54
    assert prepared == [list(table.PROTOCOLS)] * 2
    assert order[4:] == [table.key_of(*combo) for combo in table.COMBOS[3:]]
    assert calls["head_to_tail_tddi_ewc"] == 1 and calls["head_to_tail_tddi_ider"] == 2
    assert not list((root / "work").iterdir())
    with (root / "macro_f1.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 54 and tuple(rows[0]) == table.CSV_FIELDS
    first = rows[0]
    assert (first["protocol"], first["backbone"], first["method"]) == ("head_to_tail", "tddi", "ewc")
    assert float(first["old_table_raw"]) == 0.377209
    assert float(first["raw_minus_old"]) == pytest.approx(0.01 - 0.377209)
    text = (root / "MACRO_F1_NEW_HEAD.md").read_text(encoding="utf-8")
    body = [line for line in text.splitlines() if line.startswith("| ")]
    assert body[0].count("|") == 8 and "Head-to-Tail TDDI" in body[0] and "Shuffled MFP-Siamese" in body[0]
    assert len(body) == 11 and all("—" not in row for row in body[2:])
    # Only the new-head numbers are in the table: EWC head-to-tail TDDI = 0.01 + 0.1.
    assert body[2].split("|")[2].strip() == "0.110000"
    with ZipFile(root / "full_table_review.zip") as zipped:
        assert set(zipped.namelist()) == {"MACRO_F1_NEW_HEAD.md", "macro_f1.csv", "frequency_buckets.csv", "state.json"}
        assert json.loads(zipped.read("state.json"))["status"] == "complete"
    table.run_batch(root, execute=lambda *args: pytest.fail("Completed runs must be reused"),
                    prepare=lambda *args: pytest.fail("A complete batch needs no data preparation"))


def test_saved_result_needs_no_new_process_and_identity_is_checked(tmp_path, monkeypatch):
    home = tmp_path / "work/shuffled_mfp_magmax"
    table.write_json(home / "result.json", fake_result("shuffled", "mfp", "magmax"))
    monkeypatch.setattr(table, "run_process", lambda *args: pytest.fail("The durable result already exists"))
    assert table.execute_combo(tmp_path, "shuffled", "mfp", "magmax")["head_test_macro_f1"] == pytest.approx(0.4)
    table.write_json(home / "result.json", fake_result("head_to_tail", "mfp", "magmax"))
    with pytest.raises(ValueError, match="identity"):
        table.execute_combo(tmp_path, "shuffled", "mfp", "magmax")


def test_invalid_result_stops_before_cleanup(tmp_path):
    root = tmp_path / "batch"

    def execute(root, protocol, backbone, method):
        (root / "work" / table.key_of(protocol, backbone, method)).mkdir(parents=True, exist_ok=True)
        return {**fake_result(protocol, backbone, method), "head_test_macro_f1": float("nan")}

    with pytest.raises(ValueError, match="Invalid head_test_macro_f1"):
        table.run_batch(root, execute=execute, prepare=lambda *args: None)
    assert (root / "work/head_to_tail_tddi_ewc").exists()


def _synthetic_source(seed=0):
    rng = np.random.default_rng(seed)
    class_ids = np.arange(100, 130)
    task_of_class = {int(c): (0 if i < 9 else 1 + (i - 9) // 3) for i, c in enumerate(class_ids)}
    counts = np.where(np.arange(30) < 9, 200, 10)
    bias = rng.normal(0, 0.5, 30) + np.where(np.arange(30) < 9, 1.0, 0.0)
    norms = np.where(np.arange(30) < 9, 3.0, 1.0) + rng.random(30) * 0.1

    def member(n, prefix, labels=None):
        labels = rng.choice(class_ids, n) if labels is None else labels
        logits = rng.normal(0, 1, (n, 30)) * norms + bias
        logits[np.arange(n), np.searchsorted(class_ids, labels)] += 2.0
        return hs.make_member(logits=logits, labels=labels, sample_ids=np.asarray([f"{prefix}{i}" for i in range(n)]),
                              class_ids=class_ids, norms=norms, biases=bias, counts=counts, task_of_class=task_of_class)

    test_labels = rng.choice(class_ids, 300)
    members = {"validation": [member(200, f"v{m}_") for m in range(3)],
               "test": [member(300, "t", test_labels) for _ in range(3)]}
    return final_head.build_source("synthetic", members)


def test_select_equals_stage2_head_study():
    source = _synthetic_source()
    fixed = final_head.select(source)
    results = {"curves": [], "selected": [], "tasks": [], "consistency": []}
    hs.study(source, results)
    stage2 = next(r for r in results["selected"] if r["method"] == "tau_norm+logit_adjust")
    assert (fixed["tau_norm"], fixed["tau_la"]) == (stage2["tau_norm"], stage2["tau_la"])
    assert fixed["head_test_macro_f1"] == pytest.approx(stage2["test_cil"], abs=1e-12)
    assert fixed["head_validation_macro_f1"] == pytest.approx(stage2["validation_cil"], abs=1e-12)
    assert fixed["raw_test_macro_f1"] == pytest.approx(results["consistency"][1]["baseline_cil"], abs=1e-12)
    assert fixed["head_validation_macro_f1"] >= fixed["raw_validation_macro_f1"]
    # Frequency groups: 5 groups covering every class and every test sample, most frequent first.
    groups = fixed["test_frequency_buckets"]
    assert [g["bucket"] for g in groups] == [1, 2, 3, 4, 5] and sum(g["classes"] for g in groups) == 30
    for name in ("raw", "head"):
        assert sum(g[f"{name}_predicted_share"] for g in groups) == pytest.approx(1.0)
    assert sum(g["true_share"] for g in groups) == pytest.approx(1.0)
    # The synthetic head is biased towards the frequent classes (group 1); the fix reduces that bias.
    assert groups[0]["raw_predicted_share"] > groups[0]["true_share"]
    assert groups[0]["head_predicted_share"] < groups[0]["raw_predicted_share"]


def test_frequency_buckets_written_per_run(tmp_path):
    root = tmp_path / "batch"
    group = {"classes": 36, "true_share": 0.2, "raw_predicted_share": 0.3, "head_predicted_share": 0.21,
             "raw_macro_f1": 0.4, "head_macro_f1": 0.45}

    def execute(root, protocol, backbone, method):
        (root / "work" / table.key_of(protocol, backbone, method)).mkdir(parents=True, exist_ok=True)
        result = fake_result(protocol, backbone, method)
        if method == "upcl":
            result["test_frequency_buckets"] = [{"bucket": b, **group} for b in range(1, 6)]
        return result

    table.run_batch(root, execute=execute, prepare=lambda *args: None)
    with (root / "frequency_buckets.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * 3 * 5 and {r["method"] for r in rows} == {"upcl"}
    assert tuple(rows[0]) == table.BUCKET_FIELDS and float(rows[0]["raw_predicted_share"]) == 0.3


def test_build_source_rejects_misaligned_members():
    source = _synthetic_source()
    members = {"test": [(m, source.class_ids, source.class_task) for m in source.members["test"]],
               "validation": [(m, source.class_ids, source.class_task) for m in source.members["validation"]]}
    overlapping = {**members, "validation": [members["validation"][0]] * 3}
    with pytest.raises(ValueError, match="overlap"):
        final_head.build_source("x", overlapping)
    shifted = {**members, "test": members["test"][:2] + members["validation"][:1]}
    with pytest.raises(ValueError, match="test samples"):
        final_head.build_source("x", shifted)


@pytest.mark.parametrize("backbone", ["tddi", "mfp"])
def test_cl_combo_keeps_raw_and_new_head_and_checks_reproduction(tmp_path, monkeypatch, backbone):
    from src.training import fold_ensemble3_full

    root = tmp_path / "batch"

    def execute(config, **kwargs):
        assert config["protocol"]["name"] == "head_to_tail" and config["training"]["method"] == "ewc"
        output = Path(config["output_root"])
        report = {"task_id": 7, "evaluation_split": "test", "raw_class_ids": list(range(178)), "full_set": {"macro_f1": 0.4}}
        table.write_json(output / config["evaluation"]["ensemble_namespace"] / "task_7/test_threshold_report.json", report)
        return output / "full_manifest.json"

    monkeypatch.setattr(fold_ensemble3_full, "execute_full", execute)
    monkeypatch.setattr(final_head, "cl_source", lambda output, name: name)
    monkeypatch.setattr(final_head, "select", lambda source: {**fake_result("x", "y", "z", 0.4), "raw_test_macro_f1": 0.4000001})
    for key in ("CIL_SOURCE_SHARD_CACHE_ROOT", "CIL_COMMON_TASK_CACHE_ROOT", "CIL_DDINET_FINGERPRINT_CACHE", "CIL_MFP_FINGERPRINT_CACHE"):
        monkeypatch.delenv(key, raising=False)
    table.run_combo(root, "head_to_tail", backbone, "ewc")
    result = table.read_json(root / "work" / f"head_to_tail_{backbone}_ewc" / "result.json")
    assert (result["protocol"], result["backbone"], result["method"], result["task_id"]) == ("head_to_tail", backbone, "ewc", 7)
    assert result["raw_test_macro_f1"] == 0.4 and result["head_test_macro_f1"] == pytest.approx(0.5)
    assert result["raw_check_abs_difference"] == pytest.approx(1e-7)
    assert os.environ["CIL_SOURCE_SHARD_CACHE_ROOT"].endswith("source_shard_cache_ordered_seed0_fold42")
    # tau = 0 must reproduce the run's own score; otherwise the head fix would use the wrong logits.
    monkeypatch.setattr(final_head, "select", lambda source: {**fake_result("x", "y", "z", 0.9)})
    (root / "work" / f"head_to_tail_{backbone}_ewc" / "result.json").unlink()
    with pytest.raises(ValueError, match="does not reproduce"):
        table.run_combo(root, "head_to_tail", backbone, "ewc")


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_tddi_task0_opcm_combo_new_head_from_real_checkpoints(data, tiny, monkeypatch):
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
        args.device = "cpu"
        return args

    monkeypatch.setattr(engine, "parse_args", small_args)
    root = data["root"] / "batch"
    table.run_combo(root, "head_to_tail", "tddi", "opcm")
    output = root / "work/head_to_tail_tddi_opcm/output"
    result = table.read_json(output.parent / "result.json")
    assert result["merging_base"] == "task0"
    assert all(table.read_json(output / f"member_{m}/run_summary.json")["merging_base"] == "task0" for m in range(3))
    # tau = 0 recomputed from the merged TDDI checkpoints reproduces the packaged ensemble score.
    assert result["raw_check_abs_difference"] < 1e-9
    assert 0 <= result["head_test_macro_f1"] <= 1 and result["head_validation_macro_f1"] >= result["raw_validation_macro_f1"]
    assert result["tau_norm"] in hs.COARSE_GRID and result["tau_la"] in hs.COARSE_GRID
    assert not list(output.rglob("*head_logits*"))
    # Resume: every member is complete, nothing is retrained; the result is recomputed identically.
    monkeypatch.setattr(merging, "_train_expert", lambda *args, **kwargs: pytest.fail("All three members are complete"))
    (output.parent / "result.json").unlink()
    table.run_combo(root, "head_to_tail", "tddi", "opcm")
    assert table.read_json(output.parent / "result.json") == result


def test_available_memory_reads_meminfo(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       65011712 kB" + chr(10) + "MemAvailable:   15728640 kB" + chr(10))
    assert table.available_memory_gb(meminfo) == pytest.approx(15.0)
    assert table.available_memory_gb(tmp_path / "missing") is None


def test_wait_for_memory_blocks_until_enough_ram():
    readings, slept = iter([8.5, 12.0, 20.0]), []
    assert table.wait_for_memory(15, read=lambda: next(readings), sleep=slept.append, poll=7) == 20.0
    assert slept == [7, 7]
    assert table.wait_for_memory(15, read=lambda: None, sleep=lambda s: pytest.fail("no wait")) is None


def test_auto_resume_retries_a_killed_run_then_completes(tmp_path):
    root = tmp_path / "batch"
    calls, waits = Counter(), []

    def execute(root, protocol, backbone, method):
        key = table.key_of(protocol, backbone, method)
        calls[key] += 1
        (root / "work" / key).mkdir(parents=True, exist_ok=True)
        if key == "head_to_tail_tddi_ider" and calls[key] <= 2:
            raise RuntimeError("Run exited with code 1 (train_cil died with SIGKILL)")
        return fake_result(protocol, backbone, method)

    run = lambda root: table.run_batch(root, execute=execute, prepare=lambda *args: None)
    table.run_with_auto_resume(root, run=run, max_retries=3, wait=lambda: waits.append(1), sleep=lambda s: None)
    assert table.read_json(root / "state.json")["status"] == "complete"
    assert calls["head_to_tail_tddi_ider"] == 3 and calls["head_to_tail_tddi_ewc"] == 1 and len(waits) == 2


def test_auto_resume_stops_after_max_retries_and_never_retries_a_stop(tmp_path):
    root = tmp_path / "batch"

    def broken(root, protocol, backbone, method):
        (root / "work" / table.key_of(protocol, backbone, method)).mkdir(parents=True, exist_ok=True)
        raise ValueError("a real bug")

    run = lambda root: table.run_batch(root, execute=broken, prepare=lambda *args: None)
    attempts = []
    with pytest.raises(ValueError, match="a real bug"):
        table.run_with_auto_resume(root, run=run, max_retries=2, wait=lambda: attempts.append(1), sleep=lambda s: None)
    assert len(attempts) == 2 and table.read_json(root / "state.json")["status"] == "failed"

    def stopped(root):
        raise KeyboardInterrupt("Batch interrupted")

    with pytest.raises(KeyboardInterrupt):
        table.run_with_auto_resume(root, run=stopped, wait=lambda: pytest.fail("a stop is not retried"), sleep=lambda s: None)


def test_was_killed_reads_exit_code_and_only_the_last_traceback(tmp_path):
    assert table.was_killed(tmp_path, None, RuntimeError("Run exited with code -9; inspect x"))
    assert not table.was_killed(tmp_path, None, RuntimeError("Run exited with code 1; inspect x"))
    log = tmp_path / "work/head_to_tail_tddi_ider/monitor/main.log"
    log.parent.mkdir(parents=True)
    kill = "Traceback (most recent call last):\n  ...\nCalledProcessError: Command '[...]' died with <Signals.SIGKILL: 9>.\n"
    bug = "Traceback (most recent call last):\n  ...\nValueError: a real bug\n"
    error = RuntimeError("Run exited with code 1; inspect log")
    log.write_text("training...\n" + kill)
    assert table.was_killed(tmp_path, "head_to_tail_tddi_ider", error)
    log.write_text("training...\n" + kill + "resumed...\n" + bug)       # an old kill never hides a later bug
    assert not table.was_killed(tmp_path, "head_to_tail_tddi_ider", error)
    assert not table.was_killed(tmp_path, "head_to_tail_tddi_er", error)


def test_oom_kills_are_resumed_without_limit(tmp_path):
    root = tmp_path / "batch"
    calls = Counter()

    def execute(root, protocol, backbone, method):
        key = table.key_of(protocol, backbone, method)
        calls[key] += 1
        (root / "work" / key).mkdir(parents=True, exist_ok=True)
        if key == "shuffled_mfp_er" and calls[key] <= 6:
            raise RuntimeError("Run exited with code -9; inspect log")
        return fake_result(protocol, backbone, method)

    run = lambda root: table.run_batch(root, execute=execute, prepare=lambda *args: None)
    table.run_with_auto_resume(root, run=run, max_retries=1, wait=lambda: None, sleep=lambda s: None)
    assert table.read_json(root / "state.json")["status"] == "complete" and calls["shuffled_mfp_er"] == 7
