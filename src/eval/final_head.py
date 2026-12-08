"""Final-task head fix (tau-norm + logit adjustment) computed in memory.

Used by the full-table batch right after a run finishes, before the run's
directory is deleted: nothing here writes logits to disk.

The fix and its selection are exactly stage 2 of ``src.eval.head_study``:
each member's logits ``z`` over the 178 classes become
``(z - b) / ||w||^tn - ta * log pi`` (``w``/``b`` the head row and bias, ``pi``
the member's train-fold class prior), ``(tn, ta)`` is chosen on validation
(out-of-fold: every member predicts its own held-out fold) on the 0..2 grid in
steps of 0.1 (ties: the smaller parameters), and the test score (mean of the
three members' probabilities) is reported once at that point.  ``tn = ta = 0``
is the raw head and must reproduce the run's own reported Macro-F1.

Two layouts:

* CL runs: logits from ``member_predictions/task_7/{validation,test}.npz``,
  head rows from the final ``best_model.pt``.
* Merging runs: logits recomputed from ``merged/task_7/model.pt`` with the
  training arguments of each member (all backbones, TDDI included); test
  probabilities must match the run's saved ``test_predictions.npz``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.eval import head_study as hs

FINAL_TASK = 7
MEMBERS = (0, 1, 2)
SPLITS = ("validation", "test")
METHOD = "tau_norm+logit_adjust"
PROBABILITY_TOLERANCE = 1e-4


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _log(message: str) -> None:
    print(f"[final_head] {message}", flush=True)


def build_source(name: str, members: dict[str, list[tuple]]) -> hs.Source:
    """``members[split]`` = list of ``make_member`` results, one per member, in member order."""

    class_ids, class_task = members["test"][0][1], members["test"][0][2]
    for split in SPLITS:
        if len(members[split]) != len(MEMBERS):
            raise ValueError(f"{name}: {split} needs {len(MEMBERS)} members.")
        if any(not np.array_equal(ids, class_ids) for _, ids, _ in members[split]):
            raise ValueError(f"{name}: members disagree on the seen classes.")
    test = [m for m, _, _ in members["test"]]
    if not all(np.array_equal(m.sample_ids, test[0].sample_ids) and np.array_equal(m.labels, test[0].labels)
               for m in test):
        raise ValueError(f"{name}: members do not share the test samples.")
    validation = [m for m, _, _ in members["validation"]]
    ids = np.concatenate([m.sample_ids for m in validation])
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name}: validation folds overlap.")
    return hs.Source(name, class_ids, class_task, {"test": test, "validation": validation}, {})


# --------------------------------------------------------------------------- CL


def cl_source(output: Path, name: str = "run") -> hs.Source:
    from src.data.ddi_dataset import prepare_development_fold_context
    from src.eval import diagnose_run as dr
    from src.eval.merging_diagnostics import head_row_biases, head_row_norms
    from src.eval.predictions import load_member_prediction_artifact

    roots = [Path(output) / f"member_{m}" for m in MEMBERS]
    configs = [_read_json(root / "run_config.json") for root in roots]
    resolved = configs[0]["resolved"]
    for member, config in enumerate(configs):
        if (config["resolved"]["validation_fold"] != member
                or config["resolved"]["task_file_sha256"] != resolved["task_file_sha256"]):
            raise ValueError(f"Unexpected CL member configuration: member {member}.")
    task_of_class = {int(raw): int(task["task_id"]) for task in resolved["task_spec"]["tasks"]
                     for raw in task["classes"]}
    head_row = {int(raw): index for index, raw in enumerate(resolved["global_raw_class_order"])}
    args = dr._arguments(configs[0])
    context = prepare_development_fold_context(
        args.fold_assignments, args.fold_manifest,
        source_paths={"train": args.train, "validation": args.validation, "test": args.test})
    members: dict[str, list] = {split: [] for split in SPLITS}
    for member, root in enumerate(roots):
        state = dr._load_state(dr._cl_best_model(root, FINAL_TASK))
        weight_key, bias_key = dr._cl_head_keys(state, len(head_row))
        counts = None
        for split in SPLITS:
            artifact = load_member_prediction_artifact(root / "member_predictions" / f"task_{FINAL_TASK}" / f"{split}.npz")
            class_ids = np.asarray(artifact.raw_class_ids, dtype=np.int64)
            rows = [head_row[int(raw)] for raw in class_ids]
            if counts is None:
                counts = dr._train_class_counts(context, member, class_ids)
            members[split].append(hs.make_member(
                logits=artifact.logits, labels=artifact.labels, sample_ids=artifact.sample_ids, class_ids=class_ids,
                norms=head_row_norms(state, weight_key, rows), biases=head_row_biases(state, bias_key, rows),
                counts=counts, task_of_class=task_of_class, where=f"{name} member {member} {split}"))
        _log(f"{name}: CL member {member} loaded")
    return build_source(name, members)


# --------------------------------------------------------------------------- merging


def _member_config(args, run_config: dict) -> dict:
    return {
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items() if not key.startswith("_")},
        "task_file_sha256": run_config["task_file_sha256"],
        "preprocessing_sha256": run_config["preprocessing_sha256"],
    }


def merging_source(output: Path, member_args: list, device: str, name: str = "run") -> hs.Source:
    """``member_args[m]``: the parsed training arguments of member ``m`` (as the batch built them)."""

    from src.eval import diagnose_run as dr
    from src.eval.merging_diagnostics import head_row_biases, head_row_norms

    members: dict[str, list] = {split: [] for split in SPLITS}
    for member, args in enumerate(member_args):
        root = Path(output) / f"member_{member}"
        run_config = _read_json(root / "run_config.json")
        if int(run_config["member_id"]) != member or int(args.member_id) != member:
            raise ValueError(f"{name}: member {member} configuration mismatch.")
        env = dr.prepare_member(_member_config(args, run_config), device)
        rows, class_ids = dr._seen(env, FINAL_TASK)
        state = dr._load_state(root / "merged" / f"task_{FINAL_TASK}" / "model.pt")
        norms = head_row_norms(state, env.head_weight_key, rows)
        biases = head_row_biases(state, env.head_bias_key, rows)
        counts = dr._train_class_counts(env.context, member, class_ids)
        for split in SPLITS:
            values, labels, ids = dr.load_arrays(env, split)
            keep = np.isin(labels, class_ids)
            logits = dr.forward_logits(env, state, values[keep], device)[:, rows]
            labels, ids = labels[keep], ids[keep]
            del values
            if split == "test":
                with np.load(root / "merged" / f"task_{FINAL_TASK}" / "test_predictions.npz", allow_pickle=False) as saved:
                    if not (np.array_equal(saved["sample_id"], ids) and np.array_equal(saved["labels"], labels)
                            and np.array_equal(saved["class_ids"], class_ids)):
                        raise ValueError(f"{name} member {member}: recomputed test samples differ from the run.")
                    difference = float(np.abs(dr._softmax(logits) - saved["probabilities"]).max())
                if difference > PROBABILITY_TOLERANCE:
                    raise ValueError(f"{name} member {member}: recomputed test probabilities differ from the run "
                                     f"by {difference:.2e}.")
            members[split].append(hs.make_member(
                logits=logits, labels=labels, sample_ids=ids, class_ids=class_ids, norms=norms, biases=biases,
                counts=counts, task_of_class=env.task_of_class, where=f"{name} member {member} {split}"))
        _log(f"{name}: merging member {member} loaded")
    return build_source(name, members)


# --------------------------------------------------------------------------- selection


FREQUENCY_BUCKETS = 5


def frequency_buckets(source: hs.Source, labels: np.ndarray, predictions: dict[str, np.ndarray],
                      buckets: int = FREQUENCY_BUCKETS) -> list[dict]:
    """Test prediction share and Macro-F1 per class-frequency group (1 = most frequent classes).

    Classes are ordered by the members' mean train-fold prior and split into equal-size groups.
    ``predicted_share / true_share`` far above 1 for the rare groups means the head over-predicts
    rare classes (over-correction); far below 1 means it favours frequent classes.
    """

    classes = len(source.class_ids)
    prior = np.mean([member.log_prior for member in source.members["test"]], axis=0)
    order = np.argsort(-prior, kind="stable")
    total = len(labels)
    true_count = np.bincount(labels, minlength=classes)
    stats = {name: (np.bincount(pred, minlength=classes), hs.per_class_f1(labels, pred, classes))
             for name, pred in predictions.items()}
    rows = []
    for index, group in enumerate(np.array_split(order, buckets), start=1):
        row = {"bucket": index, "classes": int(len(group)), "true_share": float(true_count[group].sum() / total)}
        for name, (count, f1) in stats.items():
            row[f"{name}_predicted_share"] = float(count[group].sum() / total)
            row[f"{name}_macro_f1"] = float(f1[group].mean())
        rows.append(row)
    return rows


def select(source: hs.Source) -> dict:
    """Raw scores, the validation-chosen (tau_norm, tau_la) and the test score there."""

    classes = len(source.class_ids)
    labels = {split: source.labels(split) for split in SPLITS}
    raw = {split: hs.macro_f1(labels[split], hs.predict(source, split, {}), classes) for split in SPLITS}
    curve = []
    for params in hs._grid(METHOD):
        score = (raw["validation"] if not any(params.values())
                 else hs.macro_f1(labels["validation"], hs.predict(source, "validation", params), classes))
        curve.append((params, score))
    best = max(range(len(curve)), key=lambda i: (curve[i][1], -sum(curve[i][0].values()), -i))
    params, validation = curve[best]
    head_predictions = hs.predict(source, "test", params)
    scores = hs.per_class_f1(labels["test"], head_predictions, classes)
    new = source.class_task == FINAL_TASK
    result = {
        "head_method": METHOD,
        "tau_norm": float(params["tau_norm"]), "tau_la": float(params["tau_la"]),
        "raw_validation_macro_f1": raw["validation"], "raw_test_macro_f1": raw["test"],
        "head_validation_macro_f1": float(validation), "head_test_macro_f1": float(scores.mean()),
        "head_test_new_task_f1": float(scores[new].mean()), "head_test_old_tasks_f1": float(scores[~new].mean()),
        "test_frequency_buckets": frequency_buckets(
            source, labels["test"], {"raw": hs.predict(source, "test", {}), "head": head_predictions}),
    }
    _log(f"{source.name}: tau_norm={result['tau_norm']} tau_la={result['tau_la']} "
         f"raw_test={raw['test']:.6f} head_test={result['head_test_macro_f1']:.6f}")
    return result
