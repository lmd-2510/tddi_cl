"""Stage 2b: richer post-hoc head calibration on the kept final-task logits.

Asks whether the one/two-parameter fixes of ``head_study`` have saturated.  Same
input (``<root>/results/<run>/head_logits/``), CPU only, no training.  Every
calibration changes each member's logits ``z`` before the softmax and is
applied identically to every method:

======================  ===========================================  ======  ================================
name                    adjusted logit of class c                    params  fitted by
======================  ===========================================  ======  ================================
baseline                z_c                                          0       —
tau_norm+logit_adjust   (z_c - b_c)/||w_c||^tn - ta log pi_c         2       grid, validation Macro-F1
task_affine_nll         a_t(c) * z_c + d_t(c)   (task 0 fixed)       14      class-balanced NLL, L-BFGS (BiC)
task_bias_f1            z_c + d_t(c)            (task 0 fixed)       7       coordinate ascent, Macro-F1
class_bias_f1           z_c + d_c                                    178     coordinate ascent, Macro-F1
======================  ===========================================  ======  ================================

BiC: Wu et al., CVPR 2019 (per-task affine correction fitted on held-out data).
The two ``*_bias_f1`` start from logit adjustment (tau chosen on the same data)
and then move one task / one class at a time to the shift that maximises
Macro-F1; ``class_bias_f1`` is the most flexible post-hoc head and mainly
measures the ceiling (it can overfit tail classes with a handful of samples).

Honest validation: the out-of-fold validation set is made of the three members'
held-out folds.  Each calibration is fitted on two folds and scored on the third
(``cv_validation_cil``: the three held-out parts concatenated), then refitted on
all three folds (``fit_validation_cil``, in-sample) and applied once to test
(mean of the three members' probabilities, as in the table).  A large gap
between ``fit`` and ``cv`` means overfitting.

Usage on the server (CPU only, roughly 1-3 hours for the three runs)::

    python -m src.eval.head_calibration
    python -m src.eval.head_calibration <root> --runs er --methods task_bias_f1 class_bias_f1
"""

from __future__ import annotations

import argparse
import json
import math
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.eval import head_study as hs
from src.eval.head_study import Member, Source, macro_f1, per_class_f1

OUTPUT_DIR = "head_calibration"
TAU_GRID = tuple(round(0.1 * i, 1) for i in range(16))           # 0.0 .. 1.5 for both axes
STEPS = (1.0, 0.5, 0.25, 0.1)                                    # coordinate-ascent step sizes
MOVES = (-3, -2, -1, 1, 2, 3)                                    # multiples of the step tried per unit
CHUNK = 100_000                                                  # rows per NLL chunk (memory)
METHOD_NAMES = ("baseline", "tau_norm+logit_adjust", "task_affine_nll", "task_bias_f1", "class_bias_f1")

Transform = Callable[[Member], np.ndarray]


def _log(message: str) -> None:
    print(f"[head_calibration] {message}", flush=True)


# --------------------------------------------------------------------------- prediction


def _identity(member: Member) -> np.ndarray:
    return member.logits


def predict(source: Source, members: list[Member], split: str, transform: Transform, *,
            oracle_task: bool = False) -> np.ndarray:
    """Validation: concatenate per-member argmax.  Test: argmax of mean member probabilities."""

    def restrict(member: Member, z: np.ndarray) -> np.ndarray:
        if not oracle_task:
            return z
        wrong = source.class_task[None, :] != source.class_task[member.label_index][:, None]
        return np.where(wrong, -np.inf, z)

    if split == "validation":
        return np.concatenate([restrict(m, transform(m)).argmax(axis=1) for m in members])
    probabilities = sum(hs._softmax(np.array(transform(m), dtype=np.float32, copy=True)) for m in members)
    return restrict(members[0], probabilities).argmax(axis=1)


def _labels(members: list[Member]) -> np.ndarray:
    return np.concatenate([m.label_index for m in members])


# --------------------------------------------------------------------------- calibrations


def fit_baseline(source, members):
    return _identity, {}, 0


def fit_tau_combo(source, members):
    labels, classes = _labels(members), len(source.class_ids)
    best = None
    for tau_norm in TAU_GRID:
        for tau_la in TAU_GRID:
            params = {"tau_norm": tau_norm, "tau_la": tau_la}
            score = macro_f1(labels, predict(source, members, "validation", lambda m: m.adjusted(**params)), classes)
            key = (score, -(tau_norm + tau_la))
            if best is None or key > best[0]:
                best = (key, params)
    params = best[1]
    return (lambda m: m.adjusted(**params)), params, 2


def _task_index(source: Source) -> tuple[np.ndarray, list[int]]:
    tasks = sorted(np.unique(source.class_task).tolist())
    return np.searchsorted(tasks, source.class_task), tasks


def fit_task_affine(source, members):
    """Per-task scale and shift (task 0 fixed) minimising class-balanced cross-entropy."""

    from scipy.optimize import minimize

    position, tasks = _task_index(source)
    free = len(tasks) - 1
    classes = len(source.class_ids)
    labels = _labels(members)
    counts = np.bincount(labels, minlength=classes).astype(np.float64)
    weights = 1.0 / counts[labels]
    weights /= weights.sum()
    logits = np.concatenate([m.logits for m in members])

    def expand(x):
        log_scale = np.concatenate([[0.0], x[:free]])
        shift = np.concatenate([[0.0], x[free:]])
        return np.exp(log_scale)[position], shift[position]

    def objective(x):
        scale, shift = expand(x)
        loss = 0.0
        grad_scale = np.zeros(classes)
        grad_shift = np.zeros(classes)
        for start in range(0, len(labels), CHUNK):
            z = logits[start:start + CHUNK].astype(np.float64)
            y = labels[start:start + CHUNK]
            w = weights[start:start + CHUNK]
            adjusted = z * scale + shift
            peak = adjusted.max(axis=1, keepdims=True)
            exp = np.exp(adjusted - peak)
            total = exp.sum(axis=1, keepdims=True)
            rows = np.arange(len(y))
            loss += float(np.sum(w * (np.log(total[:, 0]) + peak[:, 0] - adjusted[rows, y])))
            gradient = exp / total
            gradient[rows, y] -= 1.0
            gradient *= w[:, None]
            grad_scale += (gradient * z).sum(axis=0)
            grad_shift += gradient.sum(axis=0)
        per_task_scale = np.bincount(position, weights=grad_scale * scale, minlength=len(tasks))
        per_task_shift = np.bincount(position, weights=grad_shift, minlength=len(tasks))
        return loss, np.concatenate([per_task_scale[1:], per_task_shift[1:]])

    result = minimize(objective, np.zeros(2 * free), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    scale, shift = expand(result.x)
    scale32, shift32 = scale.astype(np.float32), shift.astype(np.float32)
    params = {"task_scale": {int(t): float(np.exp(v)) for t, v in zip(tasks[1:], result.x[:free])},
              "task_shift": {int(t): float(v) for t, v in zip(tasks[1:], result.x[free:])},
              "nll": float(result.fun), "converged": bool(result.success)}
    return (lambda m: m.logits * scale32 + shift32), params, 2 * free


def coordinate_ascent(scores: np.ndarray, labels: np.ndarray, groups: list[np.ndarray], *,
                      steps=STEPS, moves=MOVES) -> tuple[np.ndarray, float]:
    """Shift whole column groups of ``scores`` (in place) to maximise Macro-F1; return shifts and score.

    For one group, a shift ``d`` makes a sample predict the group's best column
    iff ``in_max + d > other_max``, so every candidate is scored without
    recomputing the full argmax.
    """

    rows = np.arange(len(labels))
    classes = scores.shape[1]
    shifts = np.zeros(classes)
    best = macro_f1(labels, scores.argmax(axis=1), classes)
    for step in steps:
        for columns in groups:
            block = scores[:, columns].copy()
            scores[:, columns] = -np.inf
            other_arg = scores.argmax(axis=1)
            other_max = scores[rows, other_arg]
            scores[:, columns] = block
            inner = block.argmax(axis=1)
            margin = other_max - block[rows, inner]
            inner_class = columns[inner]
            chosen = 0.0
            for move in moves:
                shift = move * step
                predictions = np.where(margin < shift, inner_class, other_arg)
                score = macro_f1(labels, predictions, classes)
                if score > best + 1e-12:
                    best, chosen = score, shift
            if chosen:
                scores[:, columns] += np.float32(chosen)
                shifts[columns] += chosen
    return shifts, best


def _fit_bias(source, members, groups):
    labels, classes = _labels(members), len(source.class_ids)
    # Start from logit adjustment with tau chosen on the same folds (tau = 0 allowed).
    taus = [(macro_f1(labels, predict(source, members, "validation", lambda m, t=t: m.adjusted(tau_la=t)), classes),
             -t, t) for t in hs.FINE_GRID]
    tau = max(taus)[2]
    log_prior = np.mean([m.log_prior for m in members], axis=0)
    initial = (-tau * log_prior).astype(np.float32)
    scores = np.concatenate([m.logits for m in members]) + initial
    shifts, _ = coordinate_ascent(scores, labels, groups)
    del scores
    bias = (initial + shifts).astype(np.float32)
    params = {"initial_tau_la": tau, "bias": {int(c): float(b) for c, b in zip(source.class_ids, bias)}}
    return (lambda m: m.logits + bias), params, len(groups)


def fit_task_bias(source, members):
    position, tasks = _task_index(source)
    return _fit_bias(source, members, [np.flatnonzero(position == i) for i in range(1, len(tasks))])


def fit_class_bias(source, members):
    return _fit_bias(source, members, [np.asarray([c]) for c in range(len(source.class_ids))])


FITTERS = {
    "baseline": fit_baseline,
    "tau_norm+logit_adjust": fit_tau_combo,
    "task_affine_nll": fit_task_affine,
    "task_bias_f1": fit_task_bias,
    "class_bias_f1": fit_class_bias,
}


# --------------------------------------------------------------------------- study


def calibrate(source: Source, methods: list[str], results: dict[str, list]) -> None:
    classes = len(source.class_ids)
    validation = source.members["validation"]
    test = source.members["test"]
    labels = {"validation": source.labels("validation"), "test": source.labels("test")}
    tasks = sorted(np.unique(source.class_task).tolist())
    baseline_test = macro_f1(labels["test"], predict(source, test, "test", _identity), classes)
    packaged = source.packaged.get("test")
    if packaged is not None and abs(baseline_test - packaged) > hs.FAIL_TOLERANCE:
        raise ValueError(f"{source.name}: baseline test CIL {baseline_test:.6f} differs from the packaged "
                         f"diagnostics {packaged:.6f}; the kept logits do not match the run.")

    for method in methods:
        started = time.time()
        fitter = FITTERS[method]
        held_out = []
        for k in range(len(validation)):
            fit_members = [m for j, m in enumerate(validation) if j != k]
            transform, _, _ = fitter(source, fit_members)
            held_out.append(predict(source, [validation[k]], "validation", transform))
        cv = macro_f1(labels["validation"], np.concatenate(held_out), classes)
        transform, params, count = fitter(source, validation)
        record = {"run": source.name, "method": method, "parameters": count, "cv_validation_cil": cv}
        for split, members in (("validation", validation), ("test", test)):
            predictions = predict(source, members, split, transform)
            scores = per_class_f1(labels[split], predictions, classes)
            name = "fit_validation" if split == "validation" else "test"
            record[f"{name}_cil"] = float(scores.mean())
            record[f"{name}_til"] = macro_f1(labels[split], predict(source, members, split, transform,
                                                                    oracle_task=True), classes)
            predicted_task = source.class_task[predictions]
            for task in tasks:
                own = source.class_task == task
                results["tasks"].append({
                    "run": source.name, "method": method, "split": split, "task": task,
                    "macro_f1": float(scores[own].mean()), "classes": int(own.sum()),
                    "true_share": float(np.mean(source.class_task[labels[split]] == task)),
                    "predicted_share": float(np.mean(predicted_task == task))})
            if split == "test":
                record["test_tail_f1_tasks_4_7"] = float(scores[source.class_task >= 4].mean())
        record["overfit_gap"] = record["fit_validation_cil"] - cv
        record["test_gain_vs_baseline"] = record["test_cil"] - baseline_test
        record["seconds"] = round(time.time() - started, 1)
        results["selected"].append(record)
        results["params"].append({"run": source.name, "method": method, **params})
        _log(f"{source.name}: {method} cv={cv:.4f} fit={record['fit_validation_cil']:.4f} "
             f"test={record['test_cil']:.4f} ({record['seconds']} s)")


def _write(out: Path, results: dict[str, list]) -> Path:
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    selected = pd.DataFrame(results["selected"])
    tasks = pd.DataFrame(results["tasks"])
    selected.to_csv(out / "selected.csv", index=False)
    tasks.to_csv(out / "task_f1_share.csv", index=False)
    (out / "params.json").write_text(json.dumps(results["params"], indent=1) + "\n", encoding="utf-8")

    def table(frame, columns):
        lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for row in frame[columns].itertuples(index=False):
            lines.append("| " + " | ".join(
                "—" if isinstance(v, float) and math.isnan(v) else f"{v:.4f}" if isinstance(v, float)
                else str(v) for v in row) + " |")
        return "\n".join(lines)

    test_tasks = tasks[tasks.split == "test"]
    task_f1 = test_tasks.pivot_table(index=["run", "method"], columns="task", values="macro_f1",
                                     sort=False).reset_index()
    task_f1.columns = [c if isinstance(c, str) else f"task_{c}" for c in task_f1.columns]
    share = test_tasks.pivot_table(index=["run", "method"], columns="task", values="predicted_share",
                                   sort=False).reset_index()
    share.columns = [c if isinstance(c, str) else f"task_{c}" for c in share.columns]
    task_columns = [c for c in task_f1.columns if c.startswith("task_")]
    lines = [
        "# Stage 2b — richer post-hoc head calibration (DDINet head-to-tail, seed 0, task 7)", "",
        "cv_validation_cil: fitted on two validation folds, scored on the third (honest). "
        "fit_validation_cil: fitted and scored on all validation (in-sample). Test: fitted on all validation, "
        "applied once.", "",
        "## Results", "",
        table(selected, ["run", "method", "parameters", "cv_validation_cil", "fit_validation_cil", "overfit_gap",
                         "test_cil", "test_gain_vs_baseline", "test_til", "test_tail_f1_tasks_4_7"]), "",
        "## Test Macro-F1 per task", "", table(task_f1, ["run", "method", *task_columns]), "",
        "## Test share of samples predicted into each task", "", table(share, ["run", "method", *task_columns]), "",
        "Fitted parameters: params.json. Both splits per task: task_f1_share.csv.",
    ]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive = out / "head_calibration_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for file in ("SUMMARY.md", "selected.csv", "task_f1_share.csv", "params.json"):
            zipped.write(out / file, file)
    return archive


def run(root: Path, *, runs: list[str] | None = None, methods: list[str] | None = None,
        out: Path | None = None) -> Path:
    root = Path(root).resolve()
    methods = list(methods or METHOD_NAMES)
    results: dict[str, list] = {"selected": [], "tasks": [], "params": []}
    for name, directory in hs.discover(root, runs):
        _log(f"loading {directory / hs.HEAD_LOGITS_DIR}")
        for source in hs.load_source(name, directory):
            calibrate(source, methods, results)
            del source
    archive = _write(Path(out) if out else root / OUTPUT_DIR, results)
    _log(f"done. Send this file: {archive}")
    return archive


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="?", default=hs.DEFAULT_ROOT)
    parser.add_argument("--runs", nargs="+", default=None, help="Run names under <root>/results (default: all).")
    parser.add_argument("--methods", nargs="+", choices=METHOD_NAMES, default=None, help="Default: all.")
    parser.add_argument("--out", type=Path, default=None, help="Default: <root>/head_calibration.")
    args = parser.parse_args(argv)
    return run(args.root, runs=args.runs, methods=args.methods, out=args.out)


if __name__ == "__main__":
    main()
