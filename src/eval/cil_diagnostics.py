"""Method-agnostic class-incremental diagnostics on ensembled member outputs.

Every score uses the same test samples, the same three-member probability
ensemble and the same Macro-F1 (``f1_score`` over every seen class, macro,
``zero_division=0``) as the main table.  Only the rule that turns ensembled
probabilities into a predicted class changes:

* ``cil``: argmax over every seen class (the reported metric).
* ``til``: argmax restricted to the classes of the sample's true task.  The
  task comes from the true label, so this is a diagnostic oracle, never a
  method result.
* ``balanced``: each member's logits of task ``t`` are multiplied by
  ``gamma_t = mean head-row norm over all seen classes / mean head-row norm of
  task t`` before the softmax, then argmax over every seen class.  Scaling a
  task's logits equals scaling the weight and bias of its head rows together.
  It needs logits and head-row norms; it uses no data and has no
  hyperparameter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.metrics import f1_score


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def _class_tasks(class_ids: np.ndarray, task_of_class: Mapping[int, int]) -> np.ndarray:
    try:
        return np.asarray([int(task_of_class[int(raw)]) for raw in class_ids], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"Class {error.args[0]} has no task assignment.") from None


def _validate(members: Sequence[np.ndarray], labels: np.ndarray, class_ids: np.ndarray) -> None:
    if not members:
        raise ValueError("At least one member output is required.")
    shape = (len(labels), len(class_ids))
    for values in members:
        if values.shape != shape:
            raise ValueError(f"Member output shape {values.shape} does not match {shape}.")
        if not np.isfinite(values).all():
            raise ValueError("Member outputs must be finite.")
    if not np.isin(labels, class_ids).all():
        raise ValueError("Every label must be one of the evaluated class IDs.")


def macro_f1(labels: np.ndarray, predictions: np.ndarray, class_ids: Sequence[int]) -> float:
    """Macro-F1 over an explicit class list, identical to the main table."""

    return float(f1_score(labels, predictions, labels=list(class_ids), average="macro", zero_division=0))


def ensemble_probabilities(
    member_outputs: Sequence[np.ndarray], *, kind: str = "logits",
) -> np.ndarray:
    """Arithmetic mean of member probabilities (softmax first when given logits)."""

    if kind not in {"logits", "probabilities"}:
        raise ValueError("kind must be 'logits' or 'probabilities'.")
    stacked = [
        _softmax(np.asarray(values, dtype=np.float64)) if kind == "logits" else np.asarray(values, dtype=np.float64)
        for values in member_outputs
    ]
    return np.mean(stacked, axis=0)


def cil_predictions(probabilities: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    return class_ids[np.argmax(probabilities, axis=1)]


def til_predictions(
    probabilities: np.ndarray,
    labels: np.ndarray,
    class_ids: np.ndarray,
    task_of_class: Mapping[int, int],
) -> np.ndarray:
    """Argmax inside the true task's class block (task taken from the label)."""

    column_task = _class_tasks(class_ids, task_of_class)
    sample_task = np.asarray([int(task_of_class[int(raw)]) for raw in labels], dtype=np.int64)
    masked = np.where(column_task[None, :] == sample_task[:, None], probabilities, -np.inf)
    return class_ids[np.argmax(masked, axis=1)]


def task_balance_factors(
    row_norms: np.ndarray, class_ids: np.ndarray, task_of_class: Mapping[int, int],
) -> dict[int, float]:
    """gamma_t = mean row norm over all seen classes / mean row norm of task t."""

    row_norms = np.asarray(row_norms, dtype=np.float64)
    if row_norms.shape != (len(class_ids),) or not np.isfinite(row_norms).all() or (row_norms < 0).any():
        raise ValueError("Head row norms must be finite, non-negative and aligned with class_ids.")
    column_task = _class_tasks(class_ids, task_of_class)
    overall = float(row_norms.mean())
    factors = {}
    for task in np.unique(column_task):
        task_mean = float(row_norms[column_task == task].mean())
        if task_mean == 0.0:
            raise ValueError(f"Task {int(task)} has zero head-row norm.")
        factors[int(task)] = overall / task_mean
    return factors


def balance_logits(
    logits: np.ndarray, row_norms: np.ndarray, class_ids: np.ndarray, task_of_class: Mapping[int, int],
) -> np.ndarray:
    factors = task_balance_factors(row_norms, class_ids, task_of_class)
    column_task = _class_tasks(class_ids, task_of_class)
    scale = np.asarray([factors[int(task)] for task in column_task], dtype=np.float64)
    return np.asarray(logits, dtype=np.float64) * scale[None, :]


def balanced_cil_macro_f1(
    member_logits: Sequence[np.ndarray],
    member_row_norms: Sequence[np.ndarray],
    labels: np.ndarray,
    class_ids: np.ndarray,
    task_of_class: Mapping[int, int],
) -> tuple[float, list[dict[int, float]]]:
    """CIL Macro-F1 after per-task head-norm balancing of every member."""

    labels = np.asarray(labels, dtype=np.int64)
    class_ids = np.asarray(class_ids, dtype=np.int64)
    members = [np.asarray(values, dtype=np.float64) for values in member_logits]
    _validate(members, labels, class_ids)
    if len(member_row_norms) != len(members):
        raise ValueError("Provide one head-row norm vector per member.")
    balanced = [balance_logits(values, norms, class_ids, task_of_class)
                for values, norms in zip(members, member_row_norms, strict=True)]
    predictions = cil_predictions(ensemble_probabilities(balanced), class_ids)
    factors = [task_balance_factors(norms, class_ids, task_of_class) for norms in member_row_norms]
    return macro_f1(labels, predictions, class_ids), factors


def task_confusion(
    labels: np.ndarray, predictions: np.ndarray, task_of_class: Mapping[int, int], tasks: Sequence[int],
) -> list[dict[str, object]]:
    """Long-format true-task x predicted-task counts with row shares."""

    true_task = np.asarray([int(task_of_class[int(raw)]) for raw in labels], dtype=np.int64)
    predicted_task = np.asarray([int(task_of_class[int(raw)]) for raw in predictions], dtype=np.int64)
    rows = []
    for source in tasks:
        source_mask = true_task == source
        total = int(source_mask.sum())
        for target in tasks:
            count = int((source_mask & (predicted_task == target)).sum())
            rows.append({"true_task": int(source), "predicted_task": int(target), "count": count,
                         "row_share": count / total if total else float("nan")})
    return rows


def predicted_task_share(
    predictions: np.ndarray, task_of_class: Mapping[int, int], tasks: Sequence[int],
) -> dict[int, float]:
    predicted_task = np.asarray([int(task_of_class[int(raw)]) for raw in predictions], dtype=np.int64)
    return {int(task): float((predicted_task == task).mean()) for task in tasks}


def old_new_f1(
    labels: np.ndarray, predictions: np.ndarray, class_ids: np.ndarray, new_classes: Sequence[int],
) -> dict[str, float | None]:
    """Per-class F1 on every seen class, then averaged inside each group."""

    scores = f1_score(labels, predictions, labels=list(class_ids), average=None, zero_division=0)
    new_mask = np.isin(class_ids, np.asarray(list(new_classes), dtype=np.int64))
    return {
        "new_macro_f1": float(scores[new_mask].mean()) if new_mask.any() else None,
        "old_macro_f1": float(scores[~new_mask].mean()) if (~new_mask).any() else None,
    }


def diagnose_predictions(
    labels: np.ndarray,
    cil: np.ndarray,
    til: np.ndarray,
    class_ids: np.ndarray,
    task_of_class: Mapping[int, int],
    *,
    new_task: int,
) -> dict[str, object]:
    """Diagnostics from already-chosen CIL and TIL predictions.

    Used when member outputs are combined by concatenation (out-of-fold
    validation), where each member can be reduced to predictions first.
    """

    labels = np.asarray(labels, dtype=np.int64)
    class_ids = np.asarray(class_ids, dtype=np.int64)
    tasks = sorted({int(task_of_class[int(raw)]) for raw in class_ids})
    new_classes = [int(raw) for raw in class_ids if int(task_of_class[int(raw)]) == new_task]
    return {
        "cil_macro_f1": macro_f1(labels, cil, class_ids),
        "til_macro_f1": macro_f1(labels, til, class_ids),
        "old_new": old_new_f1(labels, cil, class_ids, new_classes),
        "task_confusion": task_confusion(labels, cil, task_of_class, tasks),
        "predicted_task_share": predicted_task_share(cil, task_of_class, tasks),
    }


def diagnose_boundary(
    member_outputs: Sequence[np.ndarray],
    labels: np.ndarray,
    class_ids: np.ndarray,
    task_of_class: Mapping[int, int],
    *,
    new_task: int,
    kind: str = "logits",
    member_row_norms: Sequence[np.ndarray] | None = None,
) -> dict[str, object]:
    """All boundary diagnostics; ``balanced`` needs logits plus head-row norms."""

    labels = np.asarray(labels, dtype=np.int64)
    class_ids = np.asarray(class_ids, dtype=np.int64)
    members = [np.asarray(values, dtype=np.float64) for values in member_outputs]
    _validate(members, labels, class_ids)
    tasks = sorted({int(task_of_class[int(raw)]) for raw in class_ids})
    probabilities = ensemble_probabilities(members, kind=kind)
    cil = cil_predictions(probabilities, class_ids)
    til = til_predictions(probabilities, labels, class_ids, task_of_class)
    balanced_f1 = None
    factors = None
    if member_row_norms is not None:
        if kind != "logits":
            raise ValueError("Head balancing needs logits, not probabilities.")
        balanced_f1, factors = balanced_cil_macro_f1(members, member_row_norms, labels, class_ids, task_of_class)
    return {
        **diagnose_predictions(labels, cil, til, class_ids, task_of_class, new_task=new_task),
        "balanced_macro_f1": balanced_f1,
        "balance_factors_by_member": factors,
        "cil_predictions": cil,
    }


__all__ = [
    "balance_logits",
    "balanced_cil_macro_f1",
    "cil_predictions",
    "diagnose_boundary",
    "diagnose_predictions",
    "ensemble_probabilities",
    "macro_f1",
    "old_new_f1",
    "predicted_task_share",
    "task_balance_factors",
    "task_confusion",
    "til_predictions",
]
