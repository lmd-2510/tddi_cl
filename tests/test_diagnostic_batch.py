"""Orchestration of the wave-1 diagnostic batch with fake train/diagnose children."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch

from src.training import diagnostic_batch as batch


def _write_diagnostics(directory, merging):
    directory.mkdir(parents=True)
    rows = [{"split": s, "arm": "x", "task": t, "seen_classes": 38 + 20 * t, "samples": 10,
             "cil_macro_f1": 0.2, "til_macro_f1": 0.9, "balanced_macro_f1": 0.3,
             "til_minus_cil": 0.7, "balanced_minus_cil": 0.1} for s in ("validation", "test") for t in range(8)]
    pd.DataFrame(rows).to_csv(directory / "cil_til_balanced.csv", index=False)
    pd.DataFrame([{"split": "test", "task": 7, "old_macro_f1": 0.2, "new_macro_f1": 0.0}]).to_csv(
        directory / "old_new_f1.csv", index=False)
    pd.DataFrame([{"split": s, "arm": "x", "task": 7, "true_task": a, "predicted_task": b, "count": 1 + a,
                   "row_share": 0.1} for s in ("validation", "test") for a in range(8) for b in range(8)]).to_csv(
        directory / "task_confusion.csv", index=False)
    ladder = pd.DataFrame([{"split": s, "arm": "x", "task": 7, "a_expert_til": 0.9, "b_merged_til": 0.8,
                            "c_experts_cil": 0.2, "d_merged_cil": 0.2} for s in ("validation", "test")])
    (ladder if merging else pd.DataFrame()).to_csv(directory / "merging_ladder.csv", index=False)
    pd.DataFrame([{"split": s, "arm": "x", "member": m, "boundary": 7, "task": t, "mean_head_row_norm": 1.0,
                   "mean_head_bias": 0.1, "balance_factor": 1.0, "mean_logit": 0.0, "mean_max_logit": 1.0,
                   "own_max_logit": 1.0, "rival_max_logit": 2.0, "rival_task_0_share": 0.9}
                  for s in ("validation", "test") for m in range(3) for t in range(8)]).to_csv(
        directory / "task_head_norms.csv", index=False)
    pd.DataFrame().to_csv(directory / "task_vector_geometry.csv", index=False)
    pd.DataFrame([{"check": "c", "ok": True}]).to_csv(directory / "consistency_check.csv", index=False)
    (directory / "SUMMARY.md").write_text("# x\n")
    with zipfile.ZipFile(directory / "output_diagnostics.zip", "w") as zipped:
        for name in batch.DIAGNOSTIC_FILES:
            zipped.write(directory / name, name)


class FakeChildren:
    """Stands in for run_process: writes what the real children would write."""

    def __init__(self, scores=None, fail=None):
        self.calls = []
        self.scores = scores or {}
        self.fail = set(fail or ())

    def __call__(self, command, log):
        action, root, name, wave = command[3], command[5], command[7], command[9]
        self.calls.append((action, name))
        run = batch.run_by_name(name)
        output = batch.Path(root) / "work" / name / "output"
        if (action, name) in self.fail:
            self.fail.discard((action, name))
            raise RuntimeError(f"Run exited with code 1; inspect {log}")
        if action == "_ncm":
            diagnostics = output / "diagnostics"
            pd.DataFrame([{"method": "learned_head", "oracle": False, "params": "{}", "validation_cil": 0.2,
                           "test_cil": 0.2, "test_til": 0.8, "test_tail_f1": 0.0}]).to_csv(
                diagnostics / "ncm_selected.csv", index=False)
            for name in ("ncm_task_f1.csv", "ncm_consistency.csv", "NCM_SUMMARY.md"):
                (diagnostics / name).write_text("x")
            return
        if action == "_train":
            score = self.scores.get(name, run.reference if run.reference is not None else 0.21)
            if run.kind == "cl":
                report = output / "offline_evaluation" / "task_7" / "test_threshold_report.json"
                report.parent.mkdir(parents=True)
                report.write_text(json.dumps({"task_id": 7, "raw_class_ids": list(range(178)),
                                              "full_set": {"macro_f1": score}}))
            else:
                output.mkdir(parents=True)
                summary = {"final_task": 7, "members": [0, 1, 2], "method": run.method, "final_macro_f1": score}
                if run.merging_base == "task0":
                    summary["merging_base"] = "task0"
                (output / "ensemble_summary.json").write_text(json.dumps(summary))
        else:
            _write_diagnostics(output / "diagnostics", merging=run.kind == "merging")
            if batch.WAVES[wave].keep_logits:
                logits = output / "diagnostics" / "head_logits"
                (logits / run.name).mkdir(parents=True)
                files = []
                for member in range(3):
                    for split in ("validation", "test"):
                        np.savez_compressed(logits / run.name / f"member_{member}_{split}.npz",
                                            logits=np.zeros((2, 3), dtype=np.float16))
                        files.append(f"{run.name}/member_{member}_{split}.npz")
                (logits / "meta.json").write_text(json.dumps({"files": files}))
            if batch.WAVES[wave].keep_features:
                kept = output / "diagnostics" / "features"
                (kept / run.name).mkdir(parents=True)
                files = []
                for member in range(3):
                    for split in ("train", "validation", "test"):
                        np.savez_compressed(kept / run.name / f"member_{member}_{split}.npz",
                                            features=np.zeros((2, 4), dtype=np.float16))
                        files.append(f"{run.name}/member_{member}_{split}.npz")
                (kept / "meta.json").write_text(json.dumps({"files": files}))


def test_runs_in_order_keeps_results_and_deletes_work(tmp_path):
    children = FakeChildren()
    archive = batch.run_batch(tmp_path, execute=children)
    assert [name for action, name in children.calls if action == "_train"] == [
        "er", "ewc", "task_arithmetic", "opcm_task0", "magmax_task0"]
    assert not any((tmp_path / "work").iterdir())
    for run in batch.RUNS:
        result = tmp_path / "results" / run.name
        assert (result / "SUMMARY.md").is_file()
        assert json.loads((result / "run_result.json").read_text())["name"] == run.name
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["status"] == "complete" and all(r["status"] == "done" for r in state["results"].values())
    check = pd.read_csv(tmp_path / "reproduction_check.csv").set_index("run")
    assert check.loc["magmax_task0", "status"] == "new_number"
    assert (check.drop(index="magmax_task0").status == "ok").all()
    summary = (tmp_path / "SUMMARY.md").read_text()
    assert "Reproduction check" in summary and "Expert ladder" in summary
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
    assert "SUMMARY.md" in names and "reproduction_check.csv" in names
    with zipfile.ZipFile(archive) as zipped:
        assert json.loads(zipped.read("state.json"))["status"] == "complete"
    assert "results/er/cil_til_balanced.csv" in names
    assert not any(name.endswith((".pt", ".npz")) for name in names)


def test_deviation_stops_keeps_output_and_resume_needs_acceptance(tmp_path):
    children = FakeChildren(scores={"ewc": 0.30})
    with pytest.raises(SystemExit) as stopped:
        batch.run_batch(tmp_path, execute=children)
    assert stopped.value.code == 3
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["status"] == "stopped" and state["results"]["ewc"]["status"] == "deviation"
    assert state["results"]["er"]["status"] == "done"
    assert (tmp_path / "work" / "ewc" / "output").is_dir()        # kept for inspection
    assert not (tmp_path / "work" / "er").exists()
    # Resuming without acceptance stops again, without retraining.
    with pytest.raises(SystemExit):
        batch.run_batch(tmp_path, execute=children)
    assert children.calls.count(("_train", "ewc")) == 1
    batch.run_batch(tmp_path, accept_deviation={"ewc"}, execute=children)
    assert children.calls.count(("_train", "ewc")) == 1 and children.calls.count(("_train", "er")) == 1
    check = pd.read_csv(tmp_path / "reproduction_check.csv").set_index("run")
    assert check.loc["ewc", "status"] == "accepted_deviation"


def test_failure_resumes_from_the_failed_run(tmp_path):
    children = FakeChildren(fail={("_diagnose", "task_arithmetic")})
    with pytest.raises(RuntimeError):
        batch.run_batch(tmp_path, execute=children)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["status"] == "failed" and state["current"] == "task_arithmetic"
    batch.run_batch(tmp_path, execute=children)
    trains = [name for action, name in children.calls if action == "_train"]
    assert trains.count("er") == 1 and trains.count("task_arithmetic") == 1   # training reused
    assert children.calls.count(("_diagnose", "task_arithmetic")) == 2


def test_head_logits_wave_keeps_logits_on_disk_but_not_in_the_zip(tmp_path):
    children = FakeChildren()
    wave = batch.WAVES["head_logits"]
    archive = batch.run_batch(tmp_path, wave=wave, execute=children)
    assert [name for action, name in children.calls if action == "_train"] == ["er", "opcm_task0", "magmax_task0"]
    assert not any((tmp_path / "work").iterdir())
    for run in wave.runs:
        kept = tmp_path / "results" / run.name / "head_logits"
        assert (kept / "meta.json").is_file() and len(list(kept.glob("*/*.npz"))) == 6
    with zipfile.ZipFile(archive) as zipped:
        assert not any(name.endswith(".npz") for name in zipped.namelist())
    assert "kept on the server" in (tmp_path / "SUMMARY.md").read_text()
    # Diagnostics without the kept logits are incomplete for this wave and are redone.
    assert not batch.diagnostics_complete(tmp_path / "results" / "er" / "missing", keep_logits=True)
    with pytest.raises(ValueError, match="different batch plan"):
        batch.run_batch(tmp_path, wave=batch.WAVES["wave1"], execute=children)


def test_features_wave_keeps_features_and_passes_the_flag(tmp_path):
    children = FakeChildren()
    wave = batch.WAVES["features"]
    archive = batch.run_batch(tmp_path, wave=wave, execute=children)
    assert [name for action, name in children.calls if action == "_train"] == ["er", "opcm_task0", "magmax_task0"]
    for run in wave.runs:
        kept = tmp_path / "results" / run.name / "features"
        assert (kept / "meta.json").is_file() and len(list(kept.glob("*/*.npz"))) == 9
        assert not (tmp_path / "results" / run.name / "head_logits").exists()
    with zipfile.ZipFile(archive) as zipped:
        assert not any(name.endswith(".npz") for name in zipped.namelist())
    summary = (tmp_path / "SUMMARY.md").read_text()
    assert "Final-model features" in summary and "Prototype (NCM)" in summary
    assert [name for action, name in children.calls if action == "_ncm"] == ["er", "opcm_task0", "magmax_task0"]
    with zipfile.ZipFile(archive) as zipped:
        assert "results/er/ncm_selected.csv" in zipped.namelist() and "results/er/NCM_SUMMARY.md" in zipped.namelist()
    # Diagnostics are complete for this wave only with every kept feature file present.
    result = tmp_path / "results" / "er"
    assert batch.diagnostics_complete(result, keep_features=True)
    next(result.glob("features/*/member_0_train.npz")).unlink()
    assert not batch.diagnostics_complete(result, keep_features=True)
    assert batch.diagnostics_complete(result, keep_features=False)
    assert batch._plan(wave)["keep_features"] is True and batch._plan(wave)["ncm"] is True
    assert "keep_logits" not in batch._plan(wave)
    # The saved head_logits plan is unchanged by the new wave.
    assert "keep_features" not in batch._plan(batch.WAVES["head_logits"])


def test_failed_ncm_resumes_without_retraining_or_rediagnosing(tmp_path):
    children = FakeChildren(fail={("_ncm", "opcm_task0")})
    wave = batch.WAVES["features"]
    with pytest.raises(RuntimeError):
        batch.run_batch(tmp_path, wave=wave, execute=children)
    batch.run_batch(tmp_path, wave=wave, execute=children)
    assert children.calls.count(("_train", "opcm_task0")) == 1
    assert children.calls.count(("_diagnose", "opcm_task0")) == 1
    assert children.calls.count(("_ncm", "opcm_task0")) == 2


def test_wave1_plan_is_unchanged_for_saved_progress():
    plan = batch._plan(batch.WAVES["wave1"])
    assert plan["wave"] == 1 and "keep_logits" not in plan
    assert [run["name"] for run in plan["runs"]] == ["er", "ewc", "task_arithmetic", "opcm_task0", "magmax_task0"]


def test_recipes_match_the_table_launchers(tmp_path):
    from src.training import train_cil as engine

    for run in batch.RUNS:
        if run.kind == "cl":
            command = batch.cl_command(run, tmp_path, execute=True)
            assert command[command.index("--method") + 1] == run.method and command[-1] == "--execute"
            assert batch.Path(command[command.index("--config") + 1]).parts[-2:] == ("configs", "ordered_ddinet_ewc.json")
        else:
            args = engine.parse_args(batch.merging_arguments(run, 1, tmp_path))
            assert (args.method, args.variant, args.preprocessing_policy) == (
                run.method, "ddinet_multiclass_cil", "raw_identity")
            assert (args.epochs, args.lr, args.batch_size, args.effective_batch_size) == (30, 0.001, 64, 1024)
            assert not hasattr(args, "merging_base")   # set by the batch, never via CLI


def test_diagnostics_read_resumable_expert_checkpoints(tmp_path):
    from src.eval.diagnose_run import _load_state

    path = tmp_path / "task_0.pt"
    torch.save({"model_state": {"w": torch.ones(2)}, "expert_progress": {"rng": {"numpy": np.random.get_state()}}},
               path)
    assert torch.equal(_load_state(path)["w"], torch.ones(2))
