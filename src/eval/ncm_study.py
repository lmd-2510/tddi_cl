"""Stage 2c: prototype (NCM) and linear-probe study on the kept final-model features.

Question: is the tail (tasks 4-7, ~2-9 test samples per class) lost because
the *head* is badly trained, or because the *features* do not separate those
classes?  The features of the final model are frozen; only the classifier on
top of them changes:

=======================  =================================================================  =======
name                     classifier over the 178 classes                                    oracle
=======================  =================================================================  =======
learned_head             the run's own head  (reproduces the table)                         no
ncm_cosine               cosine to the class prototype (mean of L2-normalised train         yes
                         features); Mensink et al. 2013, iCaRL 2017
ncm_centered             same after subtracting the train mean (SimpleShot CL2N, 2019)      yes
imprinted_tail           learned rows for tasks < T; rows of tasks >= T replaced by          yes
                         gamma * |w_task0| * prototype ("imprinted weights", Qi et al.
                         CVPR 2018); T and gamma chosen on validation
linear_probe_balanced    a new linear head fitted on the frozen train features with a       yes
                         class-balanced cross-entropy (Davari et al. CVPR 2022 probing);
                         weight decay chosen on validation
=======================  =================================================================  =======

*Oracle*: the prototypes / probe use the train data of every task with the
final backbone, which class-incremental learning does not allow at task 7.
These rows measure feature quality (like TIL measures task confusion) and are
never method results.

Combination as in the table: validation = each member predicts its own
held-out fold, folds concatenated (out-of-fold); test = the members'
scores averaged (probabilities for linear heads, cosines for NCM).

Usage::

    python -m src.eval.ncm_study <diagnostics_dir> [--name RUN]     # one run (has features/)
    python -m src.eval.ncm_study <batch_root>                         # every results/<run>/features
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.eval.head_study import _column, per_class_f1

FEATURES_DIR = "features"
FINAL_TASK = 7
MEMBERS = (0, 1, 2)
TAIL_FROM = 4                                   # tasks 4-7 = the tail reported separately
GAMMA_FACTORS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
WEIGHT_DECAYS = (1e-4, 1e-3, 1e-2)
PROBE_STEPS = 100
WARN_TOLERANCE = 2e-3
FAIL_TOLERANCE = 1e-2
FILES = ("ncm_selected.csv", "ncm_task_f1.csv", "ncm_consistency.csv", "NCM_SUMMARY.md")


def _log(message: str) -> None:
    print(f"[ncm_study] {message}", flush=True)


# --------------------------------------------------------------------------- data


@dataclass
class MemberData:
    x: dict          # split -> float32 tensor [n, d]
    y: dict          # split -> long tensor of class columns
    weight: object   # [C, d]
    bias: object     # [C]
    counts: object   # [C] train samples per class
    center: object = None
    prototype: object = None
    prototype_centered: object = None


@dataclass
class Source:
    name: str
    class_ids: np.ndarray
    class_task: np.ndarray
    members: list
    packaged: dict
    device: object

    def labels(self, split: str) -> np.ndarray:
        if split == "test":
            return self.members[0].y["test"].cpu().numpy()
        return np.concatenate([m.y["validation"].cpu().numpy() for m in self.members])


def _device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _prototypes(x, y, classes: int):
    import torch
    import torch.nn.functional as F

    total = torch.zeros(classes, x.shape[1], device=x.device).index_add_(0, y, F.normalize(x, dim=1))
    return F.normalize(total, dim=1)


def load_features(name: str, directory: Path, device) -> list[Source]:
    import torch

    store = directory / FEATURES_DIR
    meta = json.loads((store / "meta.json").read_text(encoding="utf-8"))
    if meta.get("kind") != "ddi_cil_features_v1" or int(meta["task"]) != FINAL_TASK:
        raise ValueError(f"{store}: unexpected feature store {meta.get('kind')} task {meta.get('task')}.")
    task_of_class = {int(raw): int(task) for raw, task in meta["task_of_class"].items()}
    packaged = _packaged_cil(directory)
    sources = []
    for arm in meta["arms"]:
        members, class_ids, test_ids = [], None, None
        validation_ids = []
        for member in MEMBERS:
            x, y = {}, {}
            for split in ("train", "validation", "test"):
                with np.load(store / arm / f"member_{member}_{split}.npz", allow_pickle=False) as kept:
                    ids = np.asarray(kept["class_ids"], dtype=np.int64)
                    if class_ids is None:
                        class_ids = ids
                    elif not np.array_equal(ids, class_ids):
                        raise ValueError(f"{store / arm}: members disagree on the class ids.")
                    x[split] = torch.as_tensor(np.asarray(kept["features"], dtype=np.float32), device=device)
                    y[split] = torch.as_tensor(_column(np.asarray(kept["labels"], dtype=np.int64), class_ids),
                                               device=device)
                    if split == "test":
                        sample = np.asarray(kept["sample_ids"])
                        if test_ids is not None and not np.array_equal(sample, test_ids):
                            raise ValueError(f"{store / arm}: members do not share the test samples.")
                        test_ids = sample
                    elif split == "validation":
                        validation_ids.extend(np.asarray(kept["sample_ids"]).tolist())
                    weight = torch.as_tensor(kept["head_weight"], dtype=torch.float32, device=device)
                    bias = torch.as_tensor(kept["head_bias"], dtype=torch.float32, device=device)
            classes = len(class_ids)
            data = MemberData(x=x, y=y, weight=weight, bias=bias,
                              counts=torch.bincount(y["train"], minlength=classes).float())
            data.center = x["train"].mean(dim=0)
            data.prototype = _prototypes(x["train"], y["train"], classes)
            data.prototype_centered = _prototypes(x["train"] - data.center, y["train"], classes)
            members.append(data)
        if len(set(validation_ids)) != len(validation_ids):
            raise ValueError(f"{store / arm}: validation folds overlap.")
        class_task = np.asarray([task_of_class[int(raw)] for raw in class_ids], dtype=np.int64)
        label = name if len(meta["arms"]) == 1 else f"{name}/{arm}"
        sources.append(Source(label, class_ids, class_task, members, packaged.get(arm, {}), device))
    return sources


def _packaged_cil(directory: Path) -> dict:
    path = directory / "cil_til_balanced.csv"
    if not path.is_file():
        return {}
    import pandas as pd

    frame = pd.read_csv(path)
    result: dict = {}
    for row in frame[frame.task == FINAL_TASK].itertuples():
        result.setdefault(str(row.arm), {})[str(row.split)] = float(row.cil_macro_f1)
    return result


# --------------------------------------------------------------------------- classifiers


class Classifier:
    """Per-member scores [n, C] on a split; ``combine`` = how test members are averaged."""

    combine = "softmax"

    def scores(self, member: MemberData, split: str):
        raise NotImplementedError


class LearnedHead(Classifier):
    def scores(self, member, split):
        return member.x[split] @ member.weight.T + member.bias


class NCM(Classifier):
    combine = "mean"

    def __init__(self, centered: bool):
        self.centered = centered

    def scores(self, member, split):
        import torch.nn.functional as F

        if self.centered:
            return F.normalize(member.x[split] - member.center, dim=1) @ member.prototype_centered.T
        return F.normalize(member.x[split], dim=1) @ member.prototype.T


class ImprintedTail(Classifier):
    def __init__(self, source: Source, first_task: int, gamma: float):
        import torch

        tail = torch.as_tensor(source.class_task >= first_task, device=source.device)
        task0 = torch.as_tensor(source.class_task == 0, device=source.device)
        self.rows = []
        for member in source.members:
            scale = gamma * member.weight[task0].norm(dim=1).mean()
            weight = torch.where(tail[:, None], scale * member.prototype, member.weight)
            bias = torch.where(tail, torch.zeros_like(member.bias), member.bias)
            self.rows.append((weight, bias))
        self.index = {id(m): i for i, m in enumerate(source.members)}

    def scores(self, member, split):
        weight, bias = self.rows[self.index[id(member)]]
        return member.x[split] @ weight.T + bias


class LinearProbe(Classifier):
    def __init__(self, source: Source, weight_decay: float):
        self.fitted = {id(m): self._fit(m, len(source.class_ids), weight_decay) for m in source.members}

    @staticmethod
    def _fit(member, classes, weight_decay):
        import torch
        import torch.nn.functional as F

        x, y = member.x["train"], member.y["train"]
        mean, std = x.mean(dim=0), x.std(dim=0).clamp_min(1e-6)
        z = (x - mean) / std
        class_weight = (len(y) / (classes * member.counts.clamp_min(1.0)))
        weight = torch.zeros(classes, z.shape[1], device=z.device, requires_grad=True)
        bias = torch.zeros(classes, device=z.device, requires_grad=True)
        optimizer = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=PROBE_STEPS, history_size=20,
                                      line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(z @ weight.T + bias, y, weight=class_weight) + weight_decay * weight.pow(2).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return mean, std, weight.detach(), bias.detach()

    def scores(self, member, split):
        mean, std, weight, bias = self.fitted[id(member)]
        return ((member.x[split] - mean) / std) @ weight.T + bias


# --------------------------------------------------------------------------- evaluation


def predict(source: Source, classifier: Classifier, split: str, *, oracle_task: bool = False) -> np.ndarray:
    import torch

    task = torch.as_tensor(source.class_task, device=source.device)

    def restrict(scores, labels):
        if not oracle_task:
            return scores
        return scores.masked_fill(task[None, :] != task[labels][:, None], float("-inf"))

    with torch.no_grad():
        if split == "validation":
            return torch.cat([restrict(classifier.scores(m, "validation"), m.y["validation"]).argmax(dim=1)
                              for m in source.members]).cpu().numpy()
        parts = [classifier.scores(m, "test") for m in source.members]
        combined = (sum(torch.softmax(p, dim=1) for p in parts) if classifier.combine == "softmax"
                    else sum(parts)) / len(parts)
        return restrict(combined, source.members[0].y["test"]).argmax(dim=1).cpu().numpy()


def _score(source, classifier, split):
    labels = source.labels(split)
    return float(per_class_f1(labels, predict(source, classifier, split), len(source.class_ids)).mean())


def _candidates(source: Source):
    """(method, oracle, params, classifier) in evaluation order; grids are lists to choose from."""

    yield "learned_head", False, [({}, lambda: LearnedHead())]
    yield "ncm_cosine", True, [({}, lambda: NCM(centered=False))]
    yield "ncm_centered", True, [({}, lambda: NCM(centered=True))]
    tasks = sorted(set(source.class_task.tolist()))
    yield "imprinted_tail", True, [
        ({"first_task": t, "gamma": g}, (lambda t=t, g=g: ImprintedTail(source, t, g)))
        for t in tasks[1:] for g in GAMMA_FACTORS]
    yield "linear_probe_balanced", True, [
        ({"weight_decay": wd}, (lambda wd=wd: LinearProbe(source, wd))) for wd in WEIGHT_DECAYS]


def study(source: Source, results: dict) -> None:
    classes = len(source.class_ids)
    tasks = sorted(set(source.class_task.tolist()))
    labels = {split: source.labels(split) for split in ("validation", "test")}
    for method, oracle, grid in _candidates(source):
        best = None
        for params, build in grid:
            classifier = build()
            score = _score(source, classifier, "validation")
            if best is None or score > best[0] + 1e-12:
                best = (score, params, classifier)
        validation_score, params, classifier = best
        record = {"run": source.name, "method": method, "oracle": oracle, "params": json.dumps(params),
                  "grid_points": len(grid), "validation_cil": validation_score}
        for split in ("validation", "test"):
            predictions = predict(source, classifier, split)
            scores = per_class_f1(labels[split], predictions, classes)
            til = predict(source, classifier, split, oracle_task=True)
            record[f"{split}_cil"] = float(scores.mean())
            record[f"{split}_til"] = float(per_class_f1(labels[split], til, classes).mean())
            record[f"{split}_tail_f1"] = float(scores[source.class_task >= TAIL_FROM].mean())
            predicted_task = source.class_task[predictions]
            for task in tasks:
                own = source.class_task == task
                results["tasks"].append({
                    "run": source.name, "method": method, "split": split, "task": task,
                    "macro_f1": float(scores[own].mean()), "classes": int(own.sum()),
                    "predicted_share": float(np.mean(predicted_task == task)),
                    "true_share": float(np.mean(source.class_task[labels[split]] == task))})
        results["selected"].append(record)
        _log(f"{source.name}: {method} {params} validation={validation_score:.4f} test={record['test_cil']:.4f} "
             f"tail={record['test_tail_f1']:.4f}")
        if method == "learned_head":
            for split in ("validation", "test"):
                packaged = source.packaged.get(split)
                difference = None if packaged is None else abs(record[f"{split}_cil"] - packaged)
                if difference is not None and difference > FAIL_TOLERANCE:
                    raise ValueError(f"{source.name} {split}: learned head on the kept features gives "
                                     f"{record[f'{split}_cil']:.6f}, the run {packaged:.6f}; features do not match.")
                results["consistency"].append({
                    "run": source.name, "split": split, "learned_head_cil": record[f"{split}_cil"],
                    "packaged_cil": packaged, "abs_difference": difference,
                    "ok": difference is None or difference <= WARN_TOLERANCE})


# --------------------------------------------------------------------------- report


def _table(frame, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame[columns].itertuples(index=False):
        lines.append("| " + " | ".join(
            "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}" if isinstance(v, float)
            else str(v) for v in row) + " |")
    return "\n".join(lines)


def write(out: Path, results: dict) -> None:
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    selected = pd.DataFrame(results["selected"])
    tasks = pd.DataFrame(results["tasks"])
    consistency = pd.DataFrame(results["consistency"],
                               columns=["run", "split", "learned_head_cil", "packaged_cil", "abs_difference", "ok"])
    selected.to_csv(out / FILES[0], index=False)
    tasks.to_csv(out / FILES[1], index=False)
    consistency.to_csv(out / FILES[2], index=False)
    test = tasks[tasks.split == "test"]
    per_task = test.pivot_table(index=["run", "method"], columns="task", values="macro_f1", sort=False).reset_index()
    per_task.columns = [c if isinstance(c, str) else f"task_{c}" for c in per_task.columns]
    lines = [
        "# Stage 2c — prototype (NCM) / linear-probe study on final-model features", "",
        "Features of the final model are frozen; only the classifier changes. `oracle=True` rows use every task's "
        "train data (not allowed in CIL): they measure feature quality, never a method result. Parameters chosen "
        f"on validation (out-of-fold), test reported once. Tail = tasks {TAIL_FROM}-{FINAL_TASK}.", "",
        "## Results", "",
        _table(selected, ["run", "method", "oracle", "params", "validation_cil", "test_cil", "test_til",
                          "test_tail_f1"]), "",
        "## Test Macro-F1 per task", "",
        _table(per_task, ["run", "method", *[c for c in per_task.columns if c.startswith("task_")]]), "",
        "## Learned head on kept features vs the run", "",
        _table(consistency, ["run", "split", "learned_head_cil", "packaged_cil", "abs_difference", "ok"])
        if not consistency.empty else "_(no packaged diagnostics next to the features)_", "",
    ]
    (out / FILES[3]).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(path: Path, *, name: str | None = None, out: Path | None = None, device: str = "auto") -> Path:
    path = Path(path).resolve()
    target = _device(device)
    results = {"selected": [], "tasks": [], "consistency": []}
    if (path / FEATURES_DIR / "meta.json").is_file():
        jobs = [(name or path.name, path)]
        out = Path(out) if out else path
    else:
        jobs = sorted((d.name, d) for d in (path / "results").iterdir() if (d / FEATURES_DIR / "meta.json").is_file())
        if not jobs:
            raise FileNotFoundError(f"No {FEATURES_DIR}/meta.json in {path} or its results/<run>/.")
        out = Path(out) if out else path / "ncm_study"
    _log(f"device={target}")
    for job_name, directory in jobs:
        _log(f"loading {directory / FEATURES_DIR}")
        for source in load_features(job_name, directory, target):
            study(source, results)
            del source
    write(out, results)
    _log(f"done: {out / FILES[3]}")
    return out


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="A directory with features/ or a batch root with results/<run>/.")
    parser.add_argument("--name", default=None, help="Run label (single directory).")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    return run(args.path, name=args.name, out=args.out, device=args.device)


if __name__ == "__main__":
    main()
