"""RCM-B: the class-balanced Gram, its limit (uniform classes = RCM's Gram) and the patch bookkeeping."""
import numpy as np
import pytest
import torch

from tests.test_fold_training import data, tiny  # noqa: F401  (fixtures)
from src.data.fold_preprocessing import prepare_fold_preprocessing, save_fold_preprocessing
from src.training import full_table as table
from src.training import model_merging_training as merging
from src.training import rcm, rcm_balanced as rb
from src.training import train_cil as engine


@pytest.fixture(autouse=True)
def restore_rcm():
    yield
    rb.uninstall()


def tiny_model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(3, 2))


def test_class_weights_give_every_class_the_same_mass():
    labels = np.array([5, 5, 5, 5, 9, 2, 2])
    weights = rb.class_weights(labels)
    assert weights.tolist() == pytest.approx([0.25] * 4 + [1.0] + [0.5] * 2)
    for label in (2, 5, 9):
        assert weights[labels == label].sum() == pytest.approx(1.0)


def test_uniform_classes_give_rcms_own_gram():
    model, x = tiny_model(), torch.randn(12, 3)
    labels = np.repeat([0, 1, 2], 4)
    plain = rcm.input_covariances(model, x.numpy(), ["0"], device="cpu", batch_size=5)["0"]
    balanced = rb.weighted_input_covariances(model, x.numpy(), ["0"], rb.class_weights(labels),
                                             device="cpu", batch_size=5)["0"]
    assert torch.allclose(plain, balanced, atol=1e-6)


def test_balanced_gram_matches_the_per_class_average_and_is_batch_independent():
    model, x = tiny_model(), torch.randn(11, 3)
    labels = np.array([0] * 8 + [1] * 2 + [2])
    augmented = torch.cat([x, torch.ones(11, 1)], dim=1).double()
    expected = sum(augmented[labels == c].T @ augmented[labels == c] / (labels == c).sum() for c in (0, 1, 2))
    expected = expected * 4 / torch.trace(expected)
    for batch_size in (1, 4, 100):
        gram = rb.weighted_input_covariances(model, x.numpy(), ["0"], rb.class_weights(labels),
                                             device="cpu", batch_size=batch_size)["0"]
        assert torch.allclose(gram, expected, atol=1e-5)
        assert float(torch.trace(gram)) == pytest.approx(4.0)
    plain = rcm.input_covariances(model, x.numpy(), ["0"], device="cpu")["0"]
    assert not torch.allclose(plain, expected, atol=1e-3)         # the rare classes really change the Gram


def test_weights_must_match_the_samples():
    with pytest.raises(ValueError):
        rb.weighted_input_covariances(tiny_model(), np.zeros((4, 3), dtype=np.float32), ["0"], np.ones(3), device="cpu")


def test_patch_refuses_an_unweighted_gram_and_uninstall_restores_rcm():
    original = (rcm.input_covariances, rcm.run_member, merging._load_task_arrays)
    rb.install()
    assert rcm.input_covariances is not original[0] and rcm.BRANCH_LABELS["rcm"] == rb.LABEL
    with pytest.raises(RuntimeError):                  # no train labels recorded: never fall back silently
        rcm.input_covariances(tiny_model(), np.zeros((4, 3), dtype=np.float32), ["0"], device="cpu")
    rb._TASK["labels"] = np.array([0, 0, 1, 1])
    gram = rcm.input_covariances(tiny_model(), np.ones((4, 3), dtype=np.float32), ["0"], device="cpu")["0"]
    assert gram.shape == (4, 4)
    rb.uninstall()
    assert (rcm.input_covariances, rcm.run_member, merging._load_task_arrays) == original
    assert rb.plan()["kind"] == "rcm_class_balanced_gram_v1"


@pytest.mark.parametrize("data", ["full_test"], indirect=True)
def test_tiny_run_uses_the_balanced_gram_on_every_merge(data, tiny, monkeypatch):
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
    calls = []
    original = rb.weighted_input_covariances

    def spy(model, values, names, weights, **kwargs):
        calls.append((len(values), len(weights), float(np.sum(weights))))
        return original(model, values, names, weights, **kwargs)

    monkeypatch.setattr(rb, "weighted_input_covariances", spy)
    rb.install()
    root = data["root"] / "rcm_balanced"
    rcm.run_protocol(root, "head_to_tail")
    result = rcm.read_json(root / "work/head_to_tail/result.json")
    assert set(result["branches"]) == set(rcm.BRANCHES)
    assert calls and all(n == w for n, w, _ in calls)
    # 7 merges per member need C_t and the merged-model Gram of every task: 8 tasks x 3 members + 7 x 3 more.
    assert len(calls) == 3 * (7 + 8)
    assert all(mass >= 1 for _, _, mass in calls)           # one unit of mass per class present
    assert merging._load_task_arrays is not None and rb._TASK["labels"] is None
