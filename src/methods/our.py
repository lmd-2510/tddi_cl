"""OUR: validation-selected group and within-group prior adjustment on ER scores."""
from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
from sklearn.metrics import f1_score

from src.eval.ensemble_ue import OfflineEnsembleArtifact


POLICY = "er_group_conditional_prior_oof_v1"
# Old/new bias can change direction across tasks and backbones.
GROUP_STRENGTHS = (0.0, 0.5, -0.5, 1.0, -1.0)
WITHIN_STRENGTHS = (0.0, 0.5, 1.0)


def _prior_ratios(counts: np.ndarray, is_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor the uniform-class/prior ratio into group and conditional ratios."""
    groups = [is_new] if is_new.all() else [~is_new, is_new]
    group_ratio = np.ones(len(counts))
    within_ratio = np.ones(len(counts))
    for mask in groups:
        k = int(mask.sum())
        # ER draws half current and half past examples once memory is populated.
        group_ratio[mask] = (k / len(counts)) * len(groups)
        conditional_prior = (counts[mask] + 1) / (counts[mask].sum() + k)
        within_ratio[mask] = 1.0 / (k * conditional_prior)
    return group_ratio, within_ratio


def predict(probabilities: np.ndarray, raw_class_ids: Sequence[int], rule: dict,
            *, er_predictions: np.ndarray | None = None) -> np.ndarray:
    """Apply one frozen rule to seen-class probabilities, without ground truth."""
    classes = np.asarray(raw_class_ids)
    weights = np.asarray(rule["multipliers"], dtype=np.float64)
    if (not np.array_equal(classes, rule["raw_class_ids"]) or classes.ndim != 1
            or not classes.size or probabilities.ndim != 2 or probabilities.shape[1] != classes.size
            or weights.shape != classes.shape or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("OUR rule, class order and probability columns must match.")
    if np.all(weights == weights[0]):
        # The published ER winner preserves ties introduced by float32 storage
        # of the original float64 ensemble mean.
        if er_predictions is not None:
            if er_predictions.shape != (len(probabilities),):
                raise ValueError("ER decisions must align with the probability rows.")
            return er_predictions
        return classes[probabilities.argmax(axis=1)]
    result = np.empty(len(probabilities), dtype=classes.dtype)
    for start in range(0, len(result), 4096):
        rows = slice(start, start + 4096)
        result[rows] = classes[(probabilities[rows] * weights).argmax(axis=1)]
    return result


def class_f1(artifact: OfflineEnsembleArtifact, rule: dict) -> np.ndarray:
    predictions = predict(artifact.probabilities, artifact.raw_class_ids, rule,
                          er_predictions=artifact.predictions)
    return f1_score(artifact.labels, predictions, labels=artifact.raw_class_ids,
                    average=None, zero_division=0)


def fit_oof(oof: OfflineEnsembleArtifact, new_classes: Sequence[int]) -> dict:
    """Fit only on the current boundary's disjoint held-out predictions and labels."""
    if (oof.context.split != "oof" or oof.context.method != "er" or
            oof.context.ensemble_mode != "stratified_3fold" or not np.all(oof.prediction_count == 1)):
        raise ValueError("OUR selection requires ER out-of-fold predictions.")
    classes = oof.raw_class_ids
    is_new = np.isin(classes, new_classes)
    if (not len(new_classes) or is_new.sum() != len(new_classes)
            or (oof.context.task_id == 0) != bool(is_new.all())):
        raise ValueError("The arriving classes must match this seen-class boundary.")
    labels, frequencies = np.unique(oof.labels, return_counts=True)
    if not len(labels) or not np.isin(labels, classes).all():
        raise ValueError("OOF labels must belong to the seen class set.")
    histogram = dict(zip(labels.tolist(), frequencies.tolist()))
    counts = np.array([histogram.get(c, 0) for c in classes])
    group_ratio, within_ratio = _prior_ratios(counts, is_new)
    raw_ids = classes.tolist()
    candidates = []
    for group, within in product((0.0,) if is_new.all() else GROUP_STRENGTHS, WITHIN_STRENGTHS):
        rule = {"raw_class_ids": raw_ids, "multipliers": (group_ratio**group * within_ratio**within).tolist()}
        candidates.append({"group": group, "within": within, "oof_macro_f1": float(class_f1(oof, rule).mean())})

    # Prefer the smallest combined correction on a tie, including exact ER.
    ranked = sorted(candidates, key=lambda c: (-c["oof_macro_f1"], abs(c["group"]) + c["within"],
                                                abs(c["group"])))
    chosen = {
        "er": candidates[0],
        "group_only": next(c for c in ranked if c["within"] == 0),
        "within_only": next(c for c in ranked if c["group"] == 0),
        "our": ranked[0],
    }
    rules = {name: {**c, "raw_class_ids": raw_ids,
                    "multipliers": (group_ratio**c["group"] * within_ratio**c["within"]).tolist()}
             for name, c in chosen.items()}
    return {"selection_split": "oof", "raw_class_ids": raw_ids, "new_raw_class_ids": list(new_classes),
            "oof_counts": counts.tolist(), "candidates": candidates, "rules": rules}
