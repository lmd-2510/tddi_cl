"""Stage 2: post-hoc head fixes on the kept final-task logits.

Reads ``<root>/results/<run>/head_logits/`` written by ``diagnose_run
--keep-logits`` (the ``head_logits`` diagnostic wave) and needs no GPU, no data
and no checkpoint.  Every fix is applied to each member's logits ``z`` over the
178 seen classes before the softmax, identically for every method:

=======================  ===============================================  ==========================
name                     adjusted logit of class c                        source
=======================  ===============================================  ==========================
baseline                 z_c                                              reported table number
tau_norm                 (z_c - b_c) / ||w_c||^tau                        Kang et al., ICLR 2020
logit_adjust             z_c - tau * log pi_c                             Menon et al., ICLR 2021
task_prior_adjust        z_c - tau * log pi_task(c)                       between-task part of LA
tau_norm+logit_adjust    (z_c - b_c) / ||w_c||^tn - ta * log pi_c         both
=======================  ===============================================  ==========================

``w_c``/``b_c`` are the member's head row and bias, ``pi`` the class prior of
the member's own train folds, ``pi_task(c)`` the train share of the task that
owns class c.  ``task_prior_adjust`` shifts whole tasks only, so the order of
classes inside a task (and hence TIL) is unchanged.  ``tau = 0`` is the baseline
for every fix.

Selection is on validation only: out-of-fold predictions (each member predicts
its own held-out fold; folds are concatenated).  The parameter with the highest
validation CIL Macro-F1 is chosen (ties: the smallest parameters), and the test
score (mean of the three members' probabilities, as in the table) is reported
once at that point.  Test curves of the one-parameter fixes are also written,
for figures only; ``test_oracle`` columns are never a method result.

Usage on the server (CPU is enough, about half an hour for the three runs)::

    python -m src.eval.head_study                      # default head_logits root
    python -m src.eval.head_study <root> --runs er opcm_task0
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "outputs" / "diagnostic_head_logits_ddinet_head_to_tail_seed0"
HEAD_LOGITS_DIR = "head_logits"
OUTPUT_DIR = "head_study"
FINAL_TASK = 7
MEMBERS = (0, 1, 2)
SPLITS = ("validation", "test")

FINE_GRID = tuple(round(0.05 * i, 2) for i in range(41))        # 0.00 .. 2.00
COARSE_GRID = tuple(round(0.1 * i, 1) for i in range(21))       # 0.0 .. 2.0
PARAMETERS = ("tau_norm", "tau_la", "tau_task")
METHODS = {
    "baseline": {},
    "tau_norm": {"tau_norm": FINE_GRID},
    "logit_adjust": {"tau_la": FINE_GRID},
    "task_prior_adjust": {"tau_task": FINE_GRID},
    "tau_norm+logit_adjust": {"tau_norm": COARSE_GRID, "tau_la": COARSE_GRID},
}
# Baseline vs the packaged diagnostics: float16 logits may flip a handful of argmaxes.
WARN_TOLERANCE = 2e-3
FAIL_TOLERANCE = 1e-2


def _log(message: str) -> None:
    print(f"[head_study] {message}", flush=True)


# --------------------------------------------------------------------------- data


@dataclass
class Member:
    logits: np.ndarray            # (n, C) float32
    labels: np.ndarray            # (n,) raw class ids
    label_index: np.ndarray       # (n,) column of the true class
    sample_ids: np.ndarray
    bias: np.ndarray              # (C,)
    log_norm: np.ndarray          # (C,)
    log_prior: np.ndarray         # (C,)
    log_task_prior: np.ndarray    # (C,)

    def adjusted(self, tau_norm: float = 0.0, tau_la: float = 0.0, tau_task: float = 0.0) -> np.ndarray:
        z = self.logits
        if tau_norm:
            z = (z - self.bias) * np.exp(-tau_norm * self.log_norm).astype(np.float32)
        if tau_la:
            z = z - (tau_la * self.log_prior).astype(np.float32)
        if tau_task:
            z = z - (tau_task * self.log_task_prior).astype(np.float32)
        return z


@dataclass
class Source:
    name: str
    class_ids: np.ndarray
    class_task: np.ndarray
    members: dict[str, list[Member]]      # split -> members
    packaged: dict[str, float]            # split -> CIL from cil_til_balanced.csv (if present)

    def labels(self, split: str) -> np.ndarray:
        """True columns aligned with ``predict``: test is shared, validation folds are concatenated."""
        if split == "test":
            return self.members["test"][0].label_index
        return np.concatenate([m.label_index for m in self.members[split]])


def make_member(*, logits, labels, sample_ids, class_ids, norms, biases, counts,
                task_of_class: dict[int, int], where: str = "member"):
    """One member's final-task head inputs; ``counts`` are its train-fold class counts."""

    ids = np.asarray(class_ids, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.shape != (len(labels), len(ids)) or not np.isfinite(logits).all():
        raise ValueError(f"{where}: logits must be finite with shape (samples, classes).")
    norms = np.asarray(norms, dtype=np.float64)
    counts = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
    tasks = np.asarray([task_of_class[int(raw)] for raw in ids], dtype=np.int64)
    task_counts = {t: counts[tasks == t].sum() for t in np.unique(tasks)}
    member = Member(
        logits=logits, labels=labels, label_index=_column(labels, ids), sample_ids=np.asarray(sample_ids),
        bias=np.asarray(biases, dtype=np.float32), log_norm=np.log(np.maximum(norms, 1e-12)),
        log_prior=np.log(counts / counts.sum()),
        log_task_prior=np.log(np.asarray([task_counts[t] for t in tasks]) / counts.sum()))
    return member, ids, tasks


def _load_member(path: Path, class_ids: np.ndarray | None, task_of_class: dict[int, int]):
    with np.load(path, allow_pickle=False) as kept:
        ids = np.asarray(kept["class_ids"], dtype=np.int64)
        if class_ids is not None and not np.array_equal(ids, class_ids):
            raise ValueError(f"{path}: class ids differ from the other members.")
        return make_member(
            logits=kept["logits"], labels=kept["labels"], sample_ids=kept["sample_ids"], class_ids=ids,
            norms=kept["head_row_norm"], biases=kept["head_bias"], counts=kept["train_class_count"],
            task_of_class=task_of_class, where=str(path))


def _column(labels: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(class_ids)
    position = np.searchsorted(class_ids, labels, sorter=order)
    position = np.clip(position, 0, len(class_ids) - 1)
    index = order[position]
    if not np.array_equal(class_ids[index], labels):
        raise ValueError("Every label must be one of the seen classes.")
    return index


def load_source(name: str, directory: Path) -> list[Source]:
    """One source per arm stored under ``directory/head_logits``."""

    store = directory / HEAD_LOGITS_DIR
    meta = json.loads((store / "meta.json").read_text(encoding="utf-8"))
    if meta.get("kind") != "ddi_cil_head_logits_v1" or int(meta["task"]) != FINAL_TASK:
        raise ValueError(f"{store}: unexpected head-logit store {meta.get('kind')} task {meta.get('task')}.")
    task_of_class = {int(raw): int(task) for raw, task in meta["task_of_class"].items()}
    packaged = _packaged_cil(directory)
    sources = []
    for arm in meta["arms"]:
        class_ids = class_task = None
        members: dict[str, list[Member]] = {split: [] for split in SPLITS}
        for split in SPLITS:
            for member in MEMBERS:
                loaded, class_ids, class_task = _load_member(
                    store / arm / f"member_{member}_{split}.npz", class_ids, task_of_class)
                members[split].append(loaded)
        test_ids = members["test"][0].sample_ids
        test_labels = members["test"][0].labels
        if not all(np.array_equal(m.sample_ids, test_ids) and np.array_equal(m.labels, test_labels)
                   for m in members["test"]):
            raise ValueError(f"{store / arm}: members do not share the test samples.")
        validation_ids = np.concatenate([m.sample_ids for m in members["validation"]])
        if len(np.unique(validation_ids)) != len(validation_ids):
            raise ValueError(f"{store / arm}: validation folds overlap.")
        label = name if len(meta["arms"]) == 1 else f"{name}/{arm}"
        sources.append(Source(label, class_ids, class_task, members, packaged.get(arm, {})))
    return sources


def _packaged_cil(directory: Path) -> dict[str, dict[str, float]]:
    path = directory / "cil_til_balanced.csv"
    if not path.is_file():
        return {}
    import pandas as pd

    frame = pd.read_csv(path)
    frame = frame[frame.task == FINAL_TASK]
    result: dict[str, dict[str, float]] = {}
    for row in frame.itertuples():
        result.setdefault(str(row.arm), {})[str(row.split)] = float(row.cil_macro_f1)
    return result


# --------------------------------------------------------------------------- scoring


def per_class_f1(labels: np.ndarray, predictions: np.ndarray, classes: int) -> np.ndarray:
    """F1 of every class column; equals sklearn ``f1_score(average=None, zero_division=0)``."""

    hits = np.bincount(labels[labels == predictions], minlength=classes).astype(np.float64)
    denominator = np.bincount(labels, minlength=classes) + np.bincount(predictions, minlength=classes)
    return np.divide(2 * hits, denominator, out=np.zeros(classes), where=denominator > 0)


def macro_f1(labels: np.ndarray, predictions: np.ndarray, classes: int) -> float:
    return float(per_class_f1(labels, predictions, classes).mean())


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    return z


def predict(source: Source, split: str, params: dict[str, float], *, oracle_task: bool = False) -> np.ndarray:
    """Column predictions: validation concatenates members, test averages probabilities."""

    def restrict(member: Member, z: np.ndarray) -> np.ndarray:
        if not oracle_task:
            return z
        wrong = source.class_task[None, :] != source.class_task[member.label_index][:, None]
        return np.where(wrong, -np.inf, z)

    members = source.members[split]
    if split == "validation":
        return np.concatenate([restrict(m, m.adjusted(**params)).argmax(axis=1) for m in members])
    probabilities = sum(_softmax(np.array(m.adjusted(**params), dtype=np.float32, copy=True)) for m in members)
    return restrict(members[0], probabilities).argmax(axis=1)


def _grid(method: str):
    axes = METHODS[method]
    if not axes:
        yield {}
        return
    names = list(axes)
    for values in np.array(np.meshgrid(*[axes[n] for n in names], indexing="ij")).reshape(len(names), -1).T:
        yield {n: float(v) for n, v in zip(names, values)}


def _row(source: Source, method: str, params: dict[str, float]) -> dict:
    return {"run": source.name, "method": method, **{p: params.get(p, 0.0) for p in PARAMETERS}}


def study(source: Source, results: dict[str, list]) -> None:
    classes = len(source.class_ids)
    labels = {split: source.labels(split) for split in SPLITS}
    tasks = sorted(np.unique(source.class_task).tolist())

    baseline = {split: macro_f1(labels[split], predict(source, split, {}), classes) for split in SPLITS}
    for split in SPLITS:
        packaged = source.packaged.get(split)
        difference = None if packaged is None else abs(baseline[split] - packaged)
        if difference is not None and difference > FAIL_TOLERANCE:
            raise ValueError(f"{source.name} {split}: baseline CIL {baseline[split]:.6f} differs from the "
                             f"packaged diagnostics {packaged:.6f}; the kept logits do not match the run.")
        results["consistency"].append({
            "run": source.name, "split": split, "baseline_cil": baseline[split], "packaged_cil": packaged,
            "abs_difference": difference, "ok": difference is None or difference <= WARN_TOLERANCE})

    for method in METHODS:
        _log(f"{source.name}: {method}")
        curve = []
        for params in _grid(method):
            score = (baseline["validation"] if not params or not any(params.values())
                     else macro_f1(labels["validation"], predict(source, "validation", params), classes))
            curve.append((params, score))
            results["curves"].append({**_row(source, method, params), "split": "validation", "cil_macro_f1": score})
        one_parameter = len(METHODS[method]) == 1
        test_curve = []
        if one_parameter:
            for params, _ in curve:
                score = (baseline["test"] if not any(params.values())
                         else macro_f1(labels["test"], predict(source, "test", params), classes))
                test_curve.append(score)
                results["curves"].append({**_row(source, method, params), "split": "test", "cil_macro_f1": score})
        best = max(range(len(curve)), key=lambda i: (curve[i][1], -sum(curve[i][0].values()), -i))
        params, validation_score = curve[best]
        record = {**_row(source, method, params), "validation_cil": validation_score}
        for split in SPLITS:
            predictions = predict(source, split, params)
            scores = per_class_f1(labels[split], predictions, classes)
            til = predict(source, split, params, oracle_task=True)
            record[f"{split}_cil"] = float(scores.mean())
            record[f"{split}_til"] = macro_f1(labels[split], til, classes)
            predicted_task = source.class_task[predictions]
            for task in tasks:
                own = source.class_task == task
                results["tasks"].append({
                    **_row(source, method, params), "split": split, "task": task,
                    "macro_f1": float(scores[own].mean()), "classes": int(own.sum()),
                    "true_share": float(np.mean(source.class_task[labels[split]] == task)),
                    "predicted_share": float(np.mean(predicted_task == task))})
            new = source.class_task == FINAL_TASK
            record[f"{split}_new_task_f1"] = float(scores[new].mean())
            record[f"{split}_old_tasks_f1"] = float(scores[~new].mean())
        record["test_gain_vs_baseline"] = record["test_cil"] - baseline["test"]
        record["test_oracle_cil"] = max(test_curve) if test_curve else math.nan
        results["selected"].append(record)
        _log(f"{source.name}: {method} {params} validation={validation_score:.4f} test={record['test_cil']:.4f}")


# --------------------------------------------------------------------------- report


def _write(out: Path, results: dict[str, list]) -> Path:
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    frames = {name: pd.DataFrame(rows) for name, rows in results.items()}
    files = {"curves": "curves.csv", "selected": "selected.csv", "tasks": "task_f1_share.csv",
             "consistency": "consistency.csv"}
    for name, file in files.items():
        frames[name].to_csv(out / file, index=False)

    def table(frame, columns, digits=4):
        lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for row in frame[columns].itertuples(index=False):
            lines.append("| " + " | ".join(
                "—" if isinstance(v, float) and math.isnan(v) else f"{v:.{digits}f}" if isinstance(v, float)
                else str(v) for v in row) + " |")
        return "\n".join(lines)

    selected = frames["selected"]
    tasks = frames["tasks"]
    test_tasks = tasks[tasks.split == "test"]
    share = test_tasks.pivot_table(index=["run", "method"], columns="task", values="predicted_share",
                                   sort=False).reset_index()
    share.columns = [c if isinstance(c, str) else f"task_{c}" for c in share.columns]
    truth = test_tasks.drop_duplicates(["run", "task"]).pivot(index="run", columns="task", values="true_share")
    task_f1 = test_tasks.pivot_table(index=["run", "method"], columns="task", values="macro_f1",
                                     sort=False).reset_index()
    task_f1.columns = [c if isinstance(c, str) else f"task_{c}" for c in task_f1.columns]
    task_columns = [c for c in share.columns if c.startswith("task_")]
    lines = [
        "# Stage 2 — post-hoc head fixes (DDINet head-to-tail, seed 0, task 7)", "",
        "Parameters chosen on validation (out-of-fold), test reported once at that point. "
        "`tau = 0` is the reported baseline. `test_oracle_cil` = best test score on the grid "
        "(reference only, never a result).", "",
        "## Selected fix per run", "",
        table(selected, ["run", "method", "tau_norm", "tau_la", "tau_task", "validation_cil", "test_cil",
                         "test_gain_vs_baseline", "test_til", "test_new_task_f1", "test_oracle_cil"], 4), "",
        "## Test Macro-F1 per task at the selected point", "",
        table(task_f1, ["run", "method", *task_columns]), "",
        "## Test share of samples predicted into each task", "",
        "True share: " + ", ".join(f"task_{t}={v:.4f}" for t, v in truth.iloc[0].items()), "",
        table(share, ["run", "method", *task_columns]), "",
        "## Baseline vs packaged diagnostics", "",
        table(frames["consistency"].fillna(math.nan),
              ["run", "split", "baseline_cil", "packaged_cil", "abs_difference", "ok"], 6), "",
        "Full grids: curves.csv. Per-task scores and shares for both splits: task_f1_share.csv.",
    ]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    archive = out / "head_study_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for file in ("SUMMARY.md", *files.values()):
            zipped.write(out / file, file)
    return archive


def discover(root: Path, runs: list[str] | None) -> list[tuple[str, Path]]:
    results = root / "results"
    names = runs or sorted(p.name for p in results.iterdir() if (p / HEAD_LOGITS_DIR / "meta.json").is_file())
    if not names:
        raise FileNotFoundError(f"No results/<run>/{HEAD_LOGITS_DIR}/meta.json under {root}.")
    return [(name, results / name) for name in names]


def run(root: Path, *, runs: list[str] | None = None, out: Path | None = None) -> Path:
    root = Path(root).resolve()
    results: dict[str, list] = {"curves": [], "selected": [], "tasks": [], "consistency": []}
    for name, directory in discover(root, runs):
        _log(f"loading {directory / HEAD_LOGITS_DIR}")
        for source in load_source(name, directory):
            study(source, results)
            del source
    archive = _write(Path(out) if out else root / OUTPUT_DIR, results)
    _log(f"done. Send this file: {archive}")
    return archive


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="?", default=DEFAULT_ROOT)
    parser.add_argument("--runs", nargs="+", default=None, help="Run names under <root>/results (default: all).")
    parser.add_argument("--out", type=Path, default=None, help="Default: <root>/head_study.")
    args = parser.parse_args(argv)
    return run(args.root, runs=args.runs, out=args.out)


if __name__ == "__main__":
    main()
