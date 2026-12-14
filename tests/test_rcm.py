"""RCM: merge-rule limits, the covariance hook, and one tiny real run of both protocols' pipeline."""
import os

import pytest
import torch

from tests.test_fold_training import data, tiny  # noqa: F401  (fixtures)
from src.eval import head_study as hs
from src.training import full_table as table
from src.training import model_merging_training as merging
from src.training import rcm
from src.training import train_cil as engine
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing


@pytest.fixture(autouse=True)
def isolate_cache_environment(monkeypatch):
    for key in ("CIL_SOURCE_SHARD_CACHE_ROOT", "CIL_COMMON_TASK_CACHE_ROOT", "CIL_DDINET_FINGERPRINT_CACHE", "CIL_MFP_FINGERPRINT_CACHE"):
        monkeypatch.setenv(key, os.environ.get(key, ""))


def test_covariance_merge_limits():
    torch.manual_seed(0)
    old, expert = torch.randn(3, 4), torch.randn(3, 4)
    # No old memory: the expert is kept (full-rank C, lambda -> 0).
    c = torch.diag(torch.tensor([1.0, 2.0, 0.5, 0.5])).double()
    merged, ratio = rcm.covariance_merge(old, expert, c, None, lambda_rel=0.0)
    assert torch.allclose(merged, expert, atol=1e-5) and ratio == pytest.approx(1.0)
    # Isotropic statistics, t old tasks: running average 1/(t+1).
    t = 3
    merged, _ = rcm.covariance_merge(old, expert, torch.eye(4).double(), t * torch.eye(4).double(), lambda_rel=0.0)
    assert torch.allclose(merged, old + (expert - old) / (t + 1), atol=1e-5)
    # Disjoint input subspaces: old inputs (dims 0,1) keep the old map, new inputs (dims 2,3) get the expert's.
    s_old = torch.diag(torch.tensor([2.0, 2.0, 0.0, 0.0])).double()
    c_new = torch.diag(torch.tensor([0.0, 0.0, 2.0, 2.0])).double()
    merged, _ = rcm.covariance_merge(old, expert, c_new, s_old, lambda_rel=1e-6)
    assert torch.allclose(merged[:, :2], old[:, :2], atol=1e-4)
    assert torch.allclose(merged[:, 2:], expert[:, 2:], atol=1e-4)


def test_input_covariance_folds_bias_and_normalizes_trace():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 2))
    x = torch.randn(10, 3)
    gram = rcm.input_covariances(model, x.numpy(), ["0"], device="cpu", batch_size=4)["0"]
    augmented = torch.cat([x, torch.ones(10, 1)], dim=1).double()
    expected = augmented.T @ augmented
    assert torch.allclose(gram, expected * 4 / torch.trace(expected), atol=1e-6)
    assert float(torch.trace(gram)) == pytest.approx(4.0)


def test_rcm_merge_keeps_head_and_averages_norm_layers():
    previous = {"ln.weight": torch.zeros(3), "lin.weight": torch.zeros(2, 3), "lin.bias": torch.zeros(2),
                "head.weight": torch.zeros(4, 2), "head.bias": torch.zeros(4)}
    expert = {key: torch.ones_like(value) for key, value in previous.items()}
    c = {"lin": torch.eye(4).double()}
    merged, retained = rcm.rcm_merge(previous, expert, c, {"lin": torch.eye(4).double()}, linear_names=["lin"],
                                     heads={"head.weight", "head.bias"}, task_id=1, device="cpu", lambda_rel=0.0)
    assert torch.equal(merged["head.weight"], expert["head.weight"]) and torch.equal(merged["head.bias"], expert["head.bias"])
    assert torch.allclose(merged["ln.weight"], torch.full((3,), 0.5))
    assert torch.allclose(merged["lin.weight"], torch.full((2, 3), 0.5)) and retained["lin"] == pytest.approx(0.5)


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_tiny_rcm_protocol_run_with_new_head_and_resume(data, tiny, monkeypatch):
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
    root = data["root"] / "rcm"
    rcm.run_protocol(root, "head_to_tail")
    home = root / "work/head_to_tail"
    result = rcm.read_json(home / "result.json")
    assert set(result["branches"]) == set(rcm.BRANCHES)
    for branch, row in result["branches"].items():
        assert row["raw_check_abs_difference"] < 1e-6, branch
        assert len(row["ensemble_macro_f1_by_task"]) == 8
        assert row["tau_norm"] in hs.COARSE_GRID and row["tau_la"] in hs.COARSE_GRID
    records = result["diagnostics"]["0"]
    assert [r["task_id"] for r in records] == list(range(8))
    assert all(len(r["interpolation"]) == len(rcm.ALPHAS) and r["relative_distance"] > 0 for r in records[1:])
    # Task 0: every branch is the task-0 expert.
    assert len(set(records[0]["test_macro_f1"].values())) == 1
    # Results files render; resume recomputes the same result without retraining.
    state = {"plan": {}, "results": {"head_to_tail": result}}
    rcm.render_results(root, state)
    assert (root / "rcm_review.zip").is_file() and "RCM" in (root / "RCM_RESULTS.md").read_text(encoding="utf-8")
    monkeypatch.setattr(merging, "_train_expert", lambda *a, **k: pytest.fail("members are complete"))
    (home / "result.json").unlink()
    rcm.run_protocol(root, "head_to_tail")
    assert rcm.read_json(home / "result.json") == result
