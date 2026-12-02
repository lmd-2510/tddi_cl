"""Model-merging diagnostics: the expert ladder and task-vector geometry.

Ladder at boundary ``t`` (all on the same test samples, same ensemble):

* a  expert, task ID known   -> TIL on stitched expert logits
* b  merged, task ID known   -> TIL on the merged model
* c  experts, no task ID     -> CIL on stitched expert logits (no weight merge)
* d  merged, no task ID      -> CIL on the merged model (the reported score)

"Stitched" logits put, in the column of every seen class, the logit that the
expert owning that class produces with its *own* backbone.  TIL on stitched
logits only reads the true task's block, which comes entirely from that
task's expert, so it is exactly "each sample routed to its own expert".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch


def stitch_expert_logits(
    expert_logits: Mapping[int, np.ndarray],
    expert_class_ids: Mapping[int, np.ndarray],
    class_ids: np.ndarray,
) -> np.ndarray:
    """Assemble an [N, C] matrix whose class columns come from their owning expert."""

    class_ids = np.asarray(class_ids, dtype=np.int64)
    position = {int(raw): index for index, raw in enumerate(class_ids)}
    rows = None
    stitched = None
    filled = np.zeros(len(class_ids), dtype=bool)
    for task, logits in expert_logits.items():
        logits = np.asarray(logits, dtype=np.float64)
        owned = np.asarray(expert_class_ids[task], dtype=np.int64)
        if logits.ndim != 2 or logits.shape[1] != len(owned):
            raise ValueError(f"Expert {task} logits do not match its owned classes.")
        if rows is None:
            rows = logits.shape[0]
            stitched = np.empty((rows, len(class_ids)), dtype=np.float64)
        elif logits.shape[0] != rows:
            raise ValueError("Expert logits must cover the same samples.")
        for column, raw in enumerate(owned):
            if int(raw) not in position:
                continue
            index = position[int(raw)]
            if filled[index]:
                raise ValueError(f"Class {int(raw)} is owned by more than one expert.")
            stitched[:, index] = logits[:, column]
            filled[index] = True
    if stitched is None or not filled.all():
        raise ValueError("Every evaluated class needs exactly one owning expert.")
    return stitched


def _delta(state: Mapping[str, torch.Tensor], base: Mapping[str, torch.Tensor], key: str) -> torch.Tensor:
    return (state[key].detach().double() - base[key].detach().double()).flatten()


def task_vector_geometry(
    base_state: Mapping[str, torch.Tensor],
    expert_states: Mapping[int, Mapping[str, torch.Tensor]],
    keys: Sequence[str],
) -> list[dict[str, object]]:
    """Long-format task-vector norms (relative to the base) and pairwise cosines.

    ``tau_t = expert_t - base`` on backbone parameters.  Rows with
    ``layer="all"`` use every key concatenated; other rows are per key.
    A zero task vector (e.g. task 0 when it *is* the base) gets no cosine.
    """

    if not keys:
        raise ValueError("Geometry needs at least one backbone key.")
    rows: list[dict[str, object]] = []
    tasks = sorted(expert_states)
    layers = [("all", list(keys))] + [(key, [key]) for key in keys]
    for layer, layer_keys in layers:
        base_vector = torch.cat([base_state[key].detach().double().flatten() for key in layer_keys])
        base_norm = float(torch.linalg.vector_norm(base_vector))
        vectors = {task: torch.cat([_delta(expert_states[task], base_state, key) for key in layer_keys])
                   for task in tasks}
        norms = {task: float(torch.linalg.vector_norm(vector)) for task, vector in vectors.items()}
        for task in tasks:
            rows.append({"layer": layer, "metric": "task_vector_norm", "task_i": task, "task_j": None,
                         "value": norms[task]})
            rows.append({"layer": layer, "metric": "relative_norm", "task_i": task, "task_j": None,
                         "value": norms[task] / base_norm if base_norm else float("nan")})
        for left_index, left in enumerate(tasks):
            for right in tasks[left_index + 1:]:
                if norms[left] == 0.0 or norms[right] == 0.0:
                    continue
                cosine = float(torch.dot(vectors[left], vectors[right]) / (norms[left] * norms[right]))
                rows.append({"layer": layer, "metric": "cosine", "task_i": left, "task_j": right,
                             "value": cosine})
    return rows


def head_row_norms(state: Mapping[str, torch.Tensor], head_weight_key: str, rows: Sequence[int]) -> np.ndarray:
    """L2 norm of the fixed-head weight rows, in the given global row order."""

    weight = state[head_weight_key].detach().double()
    if weight.ndim != 2:
        raise ValueError("Head weight must be a matrix.")
    index = torch.as_tensor(list(rows), dtype=torch.long)
    return torch.linalg.vector_norm(weight.index_select(0, index), dim=1).numpy()


def task_logit_statistics(
    logits: np.ndarray,
    labels: np.ndarray,
    class_ids: np.ndarray,
    task_of_class: Mapping[int, int],
) -> dict[int, dict[str, float]]:
    """Per-task logit statistics of one member on the seen-class logits.

    * ``mean_logit``: mean over every sample and every class of the task.
    * ``mean_max_logit``: mean over every sample of the task block's maximum.
    * ``own_max_logit``: on samples whose true task is ``t``, mean of the
      maximum logit inside block ``t``.
    * ``rival_max_logit``: on the same samples, mean of the maximum logit
      outside block ``t``; ``own - rival < 0`` means block ``t`` usually loses
      the argmax on its own samples.
    * ``rival_task_0_share``: share of those samples whose best rival class
      belongs to task 0.
    """

    logits = np.asarray(logits, dtype=np.float64)
    class_ids = np.asarray(class_ids, dtype=np.int64)
    column_task = np.asarray([int(task_of_class[int(raw)]) for raw in class_ids], dtype=np.int64)
    sample_task = np.asarray([int(task_of_class[int(raw)]) for raw in labels], dtype=np.int64)
    statistics: dict[int, dict[str, float]] = {}
    for task in np.unique(column_task):
        inside = column_task == task
        block = logits[:, inside]
        row = {"mean_logit": float(block.mean()), "mean_max_logit": float(block.max(axis=1).mean()),
               "own_max_logit": float("nan"), "rival_max_logit": float("nan"),
               "rival_task_0_share": float("nan")}
        own = sample_task == task
        if own.any() and (~inside).any():
            outside = np.where(inside[None, :], -np.inf, logits[own])
            rival_column = outside.argmax(axis=1)
            row.update(
                own_max_logit=float(logits[own][:, inside].max(axis=1).mean()),
                rival_max_logit=float(outside.max(axis=1).mean()),
                rival_task_0_share=float((column_task[rival_column] == 0).mean()),
            )
        elif own.any():
            row["own_max_logit"] = float(logits[own][:, inside].max(axis=1).mean())
        statistics[int(task)] = row
    return statistics


def head_row_biases(state: Mapping[str, torch.Tensor], head_bias_key: str | None, rows: Sequence[int]) -> np.ndarray:
    """Fixed-head bias of the given global rows (zeros when the head has no bias)."""

    if head_bias_key is None:
        return np.zeros(len(rows), dtype=np.float64)
    bias = state[head_bias_key].detach().double()
    return bias.index_select(0, torch.as_tensor(list(rows), dtype=torch.long)).numpy()


__all__ = [
    "head_row_biases",
    "head_row_norms",
    "stitch_expert_logits",
    "task_logit_statistics",
    "task_vector_geometry",
]
