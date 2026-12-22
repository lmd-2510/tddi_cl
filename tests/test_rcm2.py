"""RCM2: the pair-feature algebra, proxy inputs, and the two merge patches (S1 blend, S3 clamp)."""
import os
from collections import OrderedDict

import numpy as np
import pytest
import torch

from tests.test_fold_training import data, tiny  # noqa: F401  (fixtures)
from src.data import drug_descriptors as dd
from src.training import full_table as table
from src.training import model_merging_training as merging
from src.training import rcm, rcm2
from src.training import train_cil as engine
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing

BASE = ["D0", "D1", "D2"]
COLUMNS = ([f"{a}*{b}" for a in BASE for b in BASE] + [f"{a}+{a}" for a in BASE]
           + [f"{a}ex" for a in BASE] + list(BASE))


@pytest.fixture(autouse=True)
def restore_rcm():
    yield
    rcm2.uninstall()


def descriptors_of(n, seed=0):
    return np.random.default_rng(seed).uniform(0.5, 9.0, size=(n, len(BASE)))


def test_split_and_plan_describe_every_column():
    base, bare, sums, ex, products = dd.split_feature_columns(
        [f"{a}*{b}" for a in BASE for b in BASE] + [f"{a}+{a}" for a in BASE]
        + [f"{a}ex" for a in BASE] + list(BASE))
    assert base == BASE and len(products) == 9 and len(sums) == 3 and bare == BASE
    # bare and ex must line up descriptor by descriptor: the table builder reads them as blocks.
    assert ex == [f"{name}ex" for name in bare]
    shuffled = list(reversed(COLUMNS))
    assert dd.split_feature_columns(shuffled)[3] == [f"{name}ex" for name in dd.split_feature_columns(shuffled)[1]]
    plan = dd.column_plan(COLUMNS, BASE)
    covered = np.concatenate([plan[key][0] for key in ("prod", "sum", "bare", "ex")])
    assert sorted(covered.tolist()) == list(range(len(COLUMNS)))


def test_pair_features_match_the_verified_algebra():
    desc = descriptors_of(5)
    plan = dd.column_plan(COLUMNS, BASE)
    a, b = desc[[0, 1, 2]], desc[[3, 4, 0]]
    values = dd.pair_features(a, b, plan, len(COLUMNS))
    for position, column in enumerate(COLUMNS):
        if "*" in column:
            left, right = column.split("*")
            expected = a[:, BASE.index(left)] * b[:, BASE.index(right)]
        elif "+" in column:
            expected = a[:, BASE.index(column.split("+")[0])] + b[:, BASE.index(column.split("+")[0])]
        elif column.endswith("ex"):
            expected = b[:, BASE.index(column[:-2])]
        else:
            expected = a[:, BASE.index(column)]
        assert np.allclose(values[:, position], expected), column


def test_descriptor_table_recovers_each_drug_and_rejects_inconsistency():
    desc = descriptors_of(4, seed=1)
    ids = np.asarray(["DB1", "DB2", "DB3", "DB4"])
    batches = [(ids[[0, 1, 2]], ids[[3, 3, 1]], desc[[0, 1, 2]], desc[[3, 3, 1]]),
               (ids[[3]], ids[[0]], desc[[3]], desc[[0]])]
    drug_ids, table_values, worst = dd.build_descriptor_table(batches, BASE)
    assert drug_ids.tolist() == ["DB1", "DB2", "DB3", "DB4"] and worst == 0.0
    assert np.allclose(table_values, desc)
    broken = list(batches) + [(ids[[0]], ids[[1]], desc[[1]], desc[[2]])]
    with pytest.raises(ValueError, match="not constant"):
        dd.build_descriptor_table(broken, BASE)


def test_proxy_pairs_are_distinct_drugs_and_follow_the_preprocessing(tmp_path):
    desc = descriptors_of(6, seed=2)
    plan = dd.column_plan(COLUMNS, BASE)
    mean, scale = np.full(len(COLUMNS), 2.0), np.full(len(COLUMNS), 4.0)
    proxy = dd.ProxyPairFeatures(desc, plan, len(COLUMNS), mean=mean, scale=scale, count=50, seed=7)
    assert len(proxy) == 50 and not (proxy.index_a == proxy.index_b).any()
    block = proxy[0:10]
    assert block.shape == (10, len(COLUMNS)) and block.dtype == np.float32
    raw = dd.pair_features(desc[proxy.index_a[:10]], desc[proxy.index_b[:10]], plan, len(COLUMNS))
    assert np.allclose(block, ((raw - mean) / scale).astype(np.float32))
    # Same seed, same pairs; a saved/loaded table round-trips.
    assert np.array_equal(dd.ProxyPairFeatures(desc, plan, len(COLUMNS), mean=mean, scale=scale,
                                               count=50, seed=7)[0:10], block)
    dd.save_descriptor_table(tmp_path / "t", np.asarray(["a", "b", "c", "d", "e", "f"]), desc, BASE, {"n_drugs": 6})
    ids, loaded, names = dd.load_descriptor_table(tmp_path / "t", expected_base_names=BASE)
    assert names == BASE and np.allclose(loaded, desc) and len(ids) == 6


def _tiny_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(OrderedDict(lin=torch.nn.Linear(3, 2)))


def test_gamma_zero_without_clamp_reproduces_rcm():
    model, values = _tiny_model(), np.random.default_rng(3).normal(size=(40, 3)).astype(np.float32)
    before = rcm.input_covariances(model, values, ["lin"], device="cpu")
    old = torch.tensor([[0.3, -0.2, 0.1, 0.0], [0.0, 0.5, -0.4, 0.2]])
    expert = old + 0.25
    c_new = torch.eye(4, dtype=torch.float64) * 2.0
    baseline_merge, baseline_ratio = rcm.covariance_merge(old, expert, c_new)

    rcm2.install(gamma=0.0, tau=None, reference=False)
    rcm2._PROXY = values                     # ignored while gamma == 0
    after = rcm.input_covariances(model, values, ["lin"], device="cpu")
    merged, ratio = rcm.covariance_merge(old, expert, c_new)
    assert torch.allclose(before["lin"], after["lin"])
    assert torch.allclose(baseline_merge, merged) and ratio == baseline_ratio


def test_blend_is_the_trace_preserving_mix_of_real_and_proxy():
    model = _tiny_model()
    real = np.random.default_rng(4).normal(size=(40, 3)).astype(np.float32)
    proxy = np.random.default_rng(5).normal(loc=3.0, size=(40, 3)).astype(np.float32)
    base_real = rcm.input_covariances(model, real, ["lin"], device="cpu")
    base_proxy = rcm.input_covariances(model, proxy, ["lin"], device="cpu")

    rcm2.install(gamma=1.0, tau=None, reference=False)
    rcm2._PROXY = proxy
    blended = rcm.input_covariances(model, real, ["lin"], device="cpu")["lin"]
    assert torch.allclose(blended, (base_real["lin"] + base_proxy["lin"]) / 2.0)
    # input_covariances normalises every Gram to trace == d, so the blend keeps that weighting.
    assert float(torch.trace(blended)) == pytest.approx(blended.shape[0], rel=1e-9)


def test_clamp_bounds_an_amplifying_merge():
    # Old task uses [1, 0]; the new task's inputs are almost parallel, which is what blows up.
    old_input, new_input = torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.05])
    s_old = torch.outer(old_input, old_input).double()
    c_new = torch.outer(new_input, new_input).double()
    old = torch.zeros(1, 2)
    expert = torch.tensor([[1.0, 0.0]])
    _, ratio = rcm.covariance_merge(old, expert, c_new, s_old)
    assert ratio > 5.0, "expected the ill-conditioned case to amplify"

    rcm2.install(gamma=0.0, tau=1.0, reference=False)
    merged, reported = rcm.covariance_merge(old, expert, c_new, s_old)
    assert reported == pytest.approx(ratio), "the pre-clamp ratio is still what gets recorded"
    assert float(torch.linalg.vector_norm(merged - old)) == pytest.approx(1.0, rel=1e-5)
    assert rcm2._CLAMPS["fired"] == 1


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_tiny_two_branch_run_with_proxy_and_clamp(data, tiny, monkeypatch):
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
    seen = []

    def fake_proxy(table_directory, columns, preprocessing_path, *, count, seed):
        seen.append(seed)
        return np.random.default_rng(seed).normal(size=(count, len(columns))).astype(np.float32), 11

    monkeypatch.setattr(rcm2, "build_proxy_pairs", fake_proxy)
    rcm2.install(gamma=1.0, tau=1.0, proxy_pairs=128, reference=False)
    root = data["root"] / "rcm2"
    rcm.run_protocol(root, "head_to_tail")

    result = rcm.read_json(root / "work/head_to_tail/result.json")
    assert len(seen) == 3, "every member builds its own proxy sample"
    assert set(result["branches"]) == set(rcm.BRANCHES)
    assert rcm2._CLAMPS["total"] > 0
    for branch, row in result["branches"].items():
        assert row["raw_check_abs_difference"] < 1e-6, branch
        assert len(row["ensemble_macro_f1_by_task"]) == 8
    records = result["diagnostics"]["0"]
    assert [r["task_id"] for r in records] == list(range(8))
    assert all(max(r["retained_update_ratio"].values()) > 0 for r in records[1:])


def test_execute_protocol_forwards_this_invocations_settings_to_the_subprocess(tmp_path, monkeypatch):
    """--tau -1 must reach the training subprocess, which re-installs the patches from its own CLI."""

    import json

    calls = []

    def fake_run(command, log):
        calls.append(command)
        home = tmp_path / "work" / "shuffled"
        home.mkdir(parents=True, exist_ok=True)
        (home / "result.json").write_text(json.dumps({"protocol": "shuffled", "task_id": rcm.FINAL_TASK}))

    monkeypatch.setattr(rcm2, "run_process", fake_run)
    monkeypatch.setattr(rcm2, "_ACTIVE", {"gamma": 1.0, "tau": None, "proxy_pairs": 123, "proxy_seed": 7})
    rcm2.execute_protocol(tmp_path, "shuffled")
    command = calls[0]
    assert command[command.index("--tau") + 1] == "-1.0"
    assert command[command.index("--proxy-pairs") + 1] == "123"
    assert command[command.index("--gamma") + 1] == "1.0"


def test_a_descriptor_table_built_from_the_test_split_is_refused(tmp_path):
    import json

    assert rcm2.assert_no_test_drugs(tmp_path) is None            # no manifest: build_proxy_pairs reports it
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": ["train", "validation"]}))
    assert rcm2.assert_no_test_drugs(tmp_path) is None
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": ["train", "validation", "test"]}))
    with pytest.raises(RuntimeError, match="test split"):
        rcm2.assert_no_test_drugs(tmp_path)
