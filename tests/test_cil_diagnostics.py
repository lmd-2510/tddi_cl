import numpy as np
import pytest
import torch

from src.eval import cil_diagnostics as diagnostics
from src.eval.merging_diagnostics import (
    head_row_biases,
    head_row_norms,
    stitch_expert_logits,
    task_logit_statistics,
    task_vector_geometry,
)


CLASSES = np.asarray([10, 11, 20, 21])
TASK_OF_CLASS = {10: 0, 11: 0, 20: 1, 21: 1}


def test_til_recovers_samples_that_cil_sends_to_the_wrong_task():
    labels = np.asarray([10, 11, 20, 21])
    # Sample 0 and 1 (task 0) are pulled into task 1 under CIL, but task 0's
    # own block still ranks the right class first.
    probabilities = np.asarray([
        [0.30, 0.10, 0.50, 0.10],
        [0.05, 0.25, 0.10, 0.60],
        [0.10, 0.10, 0.70, 0.10],
        [0.10, 0.10, 0.20, 0.60],
    ])
    cil = diagnostics.cil_predictions(probabilities, CLASSES)
    til = diagnostics.til_predictions(probabilities, labels, CLASSES, TASK_OF_CLASS)
    np.testing.assert_array_equal(cil, [20, 21, 20, 21])
    np.testing.assert_array_equal(til, [10, 11, 20, 21])
    result = diagnostics.diagnose_boundary(
        [probabilities], labels, CLASSES, TASK_OF_CLASS, new_task=1, kind="probabilities")
    assert result["til_macro_f1"] == 1.0
    assert result["cil_macro_f1"] == pytest.approx(diagnostics.macro_f1(labels, cil, CLASSES))
    assert result["old_new"] == {"new_macro_f1": pytest.approx(2 / 3), "old_macro_f1": 0.0}
    assert result["predicted_task_share"] == {0: 0.0, 1: 1.0}
    confusion = {(row["true_task"], row["predicted_task"]): row["count"] for row in result["task_confusion"]}
    assert confusion == {(0, 0): 0, (0, 1): 2, (1, 0): 0, (1, 1): 2}


def test_single_task_til_equals_cil():
    rng = np.random.default_rng(0)
    classes = np.asarray([10, 11])
    labels = rng.choice(classes, size=20)
    logits = rng.normal(size=(20, 2))
    result = diagnostics.diagnose_boundary([logits], labels, classes, TASK_OF_CLASS, new_task=0)
    assert result["til_macro_f1"] == result["cil_macro_f1"]


def test_head_balancing_rescales_task_logits_and_is_identity_when_balanced():
    labels = np.asarray([10, 11, 20, 21])
    logits = np.asarray([
        [1.0, 0.0, 1.5, 0.0],
        [0.0, 1.0, 0.0, 1.5],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 2.0],
    ])
    equal = np.ones(4)
    balanced, factors = diagnostics.balanced_cil_macro_f1([logits], [equal], labels, CLASSES, TASK_OF_CLASS)
    plain = diagnostics.diagnose_boundary([logits], labels, CLASSES, TASK_OF_CLASS, new_task=1)
    assert balanced == plain["cil_macro_f1"]
    assert factors == [{0: 1.0, 1: 1.0}]
    # Task 1 rows are twice as long: gamma_0 = 1.5/1 = 1.5, gamma_1 = 1.5/2 = 0.75.
    norms = np.asarray([1.0, 1.0, 2.0, 2.0])
    assert diagnostics.task_balance_factors(norms, CLASSES, TASK_OF_CLASS) == {0: 1.5, 1: 0.75}
    scaled = diagnostics.balance_logits(logits, norms, CLASSES, TASK_OF_CLASS)
    np.testing.assert_allclose(scaled[0], [1.5, 0.0, 1.125, 0.0])
    balanced, _ = diagnostics.balanced_cil_macro_f1([logits], [norms], labels, CLASSES, TASK_OF_CLASS)
    assert balanced == 1.0 > plain["cil_macro_f1"]
    with pytest.raises(ValueError, match="needs logits"):
        diagnostics.diagnose_boundary([logits], labels, CLASSES, TASK_OF_CLASS, new_task=1,
                                      kind="probabilities", member_row_norms=[norms])


def test_ensemble_averages_member_probabilities():
    first = np.asarray([[2.0, 0.0]])
    second = np.asarray([[0.0, 2.0]])
    np.testing.assert_allclose(diagnostics.ensemble_probabilities([first, second]), [[0.5, 0.5]])
    with pytest.raises(ValueError, match="shape"):
        diagnostics.diagnose_boundary([first, np.zeros((1, 3))], np.asarray([10]), np.asarray([10, 11]),
                                      TASK_OF_CLASS, new_task=0)


def test_stitch_takes_each_column_from_its_owning_expert():
    stitched = stitch_expert_logits(
        {0: np.asarray([[1.0, 2.0]]), 1: np.asarray([[3.0, 4.0]])},
        {0: np.asarray([10, 11]), 1: np.asarray([20, 21])},
        np.asarray([10, 11, 20, 21]),
    )
    np.testing.assert_array_equal(stitched, [[1.0, 2.0, 3.0, 4.0]])
    # Columns of classes not yet seen are ignored.
    partial = stitch_expert_logits(
        {0: np.asarray([[1.0, 2.0]])}, {0: np.asarray([10, 11])}, np.asarray([10, 11]))
    np.testing.assert_array_equal(partial, [[1.0, 2.0]])
    with pytest.raises(ValueError, match="owning expert"):
        stitch_expert_logits({0: np.asarray([[1.0, 2.0]])}, {0: np.asarray([10, 11])}, np.asarray([10, 11, 20]))


def test_task_vector_geometry_norms_and_cosines():
    base = {"w": torch.zeros(2, 2), "b": torch.tensor([3.0, 4.0])}
    experts = {
        0: {"w": torch.zeros(2, 2), "b": torch.tensor([3.0, 4.0])},   # zero task vector (the base)
        1: {"w": torch.tensor([[1.0, 0.0], [0.0, 0.0]]), "b": torch.tensor([3.0, 4.0])},
        2: {"w": torch.tensor([[0.0, 2.0], [0.0, 0.0]]), "b": torch.tensor([3.0, 4.0])},
        3: {"w": torch.tensor([[-1.0, 0.0], [0.0, 0.0]]), "b": torch.tensor([3.0, 4.0])},
    }
    rows = task_vector_geometry(base, experts, ["w", "b"])
    overall = {(r["metric"], r["task_i"], r["task_j"]): r["value"] for r in rows if r["layer"] == "all"}
    assert overall[("task_vector_norm", 0, None)] == 0.0
    assert overall[("relative_norm", 2, None)] == pytest.approx(2 / 5)
    assert overall[("cosine", 1, 2)] == pytest.approx(0.0)
    assert overall[("cosine", 1, 3)] == pytest.approx(-1.0)
    assert ("cosine", 0, 1) not in overall
    assert any(r["layer"] == "w" for r in rows) and any(r["layer"] == "b" for r in rows)


def test_task_logit_statistics_report_own_versus_rival_blocks():
    labels = np.asarray([10, 20, 21])
    logits = np.asarray([
        [3.0, 1.0, 0.0, 2.0],   # task-0 sample: own max 3, rival max 2 (task 1)
        [5.0, 0.0, 1.0, 0.0],   # task-1 sample: own max 1, rival max 5 (task 0)
        [4.0, 2.0, 0.0, 3.0],   # task-1 sample: own max 3, rival max 4 (task 0)
    ])
    stats = task_logit_statistics(logits, labels, CLASSES, TASK_OF_CLASS)
    assert stats[0]["own_max_logit"] == 3.0 and stats[0]["rival_max_logit"] == 2.0
    assert stats[0]["rival_task_0_share"] == 0.0
    assert stats[1]["own_max_logit"] == 2.0 and stats[1]["rival_max_logit"] == 4.5
    assert stats[1]["rival_task_0_share"] == 1.0
    assert stats[1]["mean_logit"] == pytest.approx(1.0)   # (0+2+1+0+0+3) / 6
    assert stats[0]["mean_max_logit"] == 4.0


def test_head_row_biases_default_to_zero_without_bias():
    state = {"head.bias": torch.tensor([0.5, -1.0, 2.0])}
    np.testing.assert_allclose(head_row_biases(state, "head.bias", [2, 1]), [2.0, -1.0])
    np.testing.assert_allclose(head_row_biases(state, None, [0, 1]), [0.0, 0.0])


def test_head_row_norms_follow_the_requested_rows():
    state = {"head.weight": torch.tensor([[3.0, 4.0], [0.0, 1.0], [6.0, 8.0]])}
    np.testing.assert_allclose(head_row_norms(state, "head.weight", [2, 0]), [10.0, 5.0])
