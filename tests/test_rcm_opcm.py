"""R-OPCM: the SVD projection merge, the saved initial weights, and a tiny two-protocol-style full run."""
import json
import os
from collections import OrderedDict

import pytest
import torch

from tests.test_fold_training import data, tiny  # noqa: F401  (fixtures)
from src.training import full_table as table
from src.training import model_merging_training as merging
from src.training import rcm, rcm_opcm
from src.training import train_cil as engine
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing


@pytest.fixture(autouse=True)
def restore_rcm():
    yield
    rcm_opcm.uninstall()


def test_nothing_learned_yet_leaves_the_update_untouched():
    torch.manual_seed(0)
    old = torch.randn(5, 6)
    new = old + torch.randn(5, 6)
    merged, ratio, rank = rcm_opcm.projection_merge(old, old, new)       # base == old
    assert torch.allclose(merged, new, atol=1e-6) and ratio == pytest.approx(1.0) and rank == 0


def test_projection_removes_the_diagonal_in_the_singular_coordinates_of_what_was_learned():
    torch.manual_seed(1)
    base, old = torch.randn(6, 7), None
    old = base + torch.randn(6, 7)
    new = old + torch.randn(6, 7)
    merged, ratio, _ = rcm_opcm.projection_merge(base, old, new, alpha=0.5)
    u, _, vh = torch.linalg.svd(old - base, full_matrices=True)
    coordinates = u.T @ (merged - old) @ vh.T
    assert float(coordinates.diagonal().abs().max()) < 1e-4
    assert 0.0 < ratio < 1.0, "part of the update is removed, not all of it"
    assert float(torch.linalg.vector_norm(merged - old)) <= float(torch.linalg.vector_norm(new - old)) + 1e-5


def _state(seed):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(OrderedDict(lin=torch.nn.Linear(4, 3), norm=torch.nn.LayerNorm(3),
                                            head=torch.nn.Linear(3, 2)))
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def test_chain_merge_projects_linear_layers_averages_norms_and_keeps_the_expert_head(tmp_path, monkeypatch):
    base, previous, expert = _state(0), _state(1), _state(2)
    torch.save(base, tmp_path / rcm_opcm.INIT_FILE)
    monkeypatch.setitem(rcm_opcm._CHAIN, "path", tmp_path)
    heads = {"head.weight", "head.bias"}
    merged, retained = rcm_opcm.opcm_chain_merge(previous, expert, None, None, linear_names=["lin"],
                                                 heads=heads, task_id=3, device="cpu")
    augmented = lambda s: torch.cat([s["lin.weight"], s["lin.bias"][:, None]], dim=1)  # noqa: E731
    want, ratio, _ = rcm_opcm.projection_merge(augmented(base), augmented(previous), augmented(expert))
    assert torch.allclose(merged["lin.weight"], want[:, :-1], atol=1e-6)
    assert torch.allclose(merged["lin.bias"], want[:, -1], atol=1e-6)
    assert retained == {"lin": pytest.approx(ratio)}
    assert torch.equal(merged["head.weight"], expert["head.weight"])
    assert torch.allclose(merged["norm.weight"], previous["norm.weight"] + (expert["norm.weight"] - previous["norm.weight"]) / 4)


def test_missing_initial_weights_is_an_error_not_a_silent_fallback(tmp_path, monkeypatch):
    monkeypatch.setitem(rcm_opcm._CHAIN, "path", tmp_path)
    with pytest.raises(RuntimeError, match="theta_init"):
        rcm_opcm.opcm_chain_merge(_state(1), _state(2), None, None, linear_names=["lin"],
                                  heads=set(), task_id=1, device="cpu")


def test_execute_protocol_forwards_alpha_to_the_training_subprocess(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, log):
        calls.append(command)
        home = tmp_path / "work" / "shuffled"
        home.mkdir(parents=True, exist_ok=True)
        (home / "result.json").write_text(json.dumps({"protocol": "shuffled", "task_id": rcm.FINAL_TASK}))

    monkeypatch.setattr(rcm_opcm, "run_process", fake_run)
    rcm_opcm.execute_protocol(tmp_path, "shuffled", alpha=0.3)
    assert calls[0][calls[0].index("--alpha") + 1] == "0.3"


def test_plan_pins_alpha_and_the_base():
    plan = rcm_opcm.plan()
    assert plan["alpha"] == 0.5 and plan["base"] == "shared_random_initialization" and plan["rescale"] is False


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_tiny_full_run_saves_the_initialization_and_projects_from_task_one(data, tiny, monkeypatch):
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
    rcm_opcm.install(reference=False)
    root = data["root"] / "rcm_opcm"
    rcm.run_protocol(root, "head_to_tail")

    result = rcm.read_json(root / "work/head_to_tail/result.json")
    assert set(result["branches"]) == set(rcm.BRANCHES)
    assert rcm.BRANCH_LABELS["rcm"] == rcm_opcm.LABEL
    for branch, row in result["branches"].items():
        assert row["raw_check_abs_difference"] < 1e-6, branch
        assert len(row["ensemble_macro_f1_by_task"]) == 8
    for member in range(3):
        chain = root / "work/head_to_tail/output/chain" / f"member_{member}"
        initial = torch.load(chain / rcm_opcm.INIT_FILE, map_location="cpu")
        assert any(key.endswith(".weight") for key in initial)
        records = result["diagnostics"][str(member)]
        # The task-0 model is not the base, so the projection already acts at task 1.
        assert 0.0 < max(records[1]["retained_update_ratio"].values()) < 1.0
        assert all(0.0 <= max(r["retained_update_ratio"].values()) <= 1.0 + 1e-4 for r in records[1:])
