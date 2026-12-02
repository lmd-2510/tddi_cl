"""Post-hoc CIL diagnostics for a finished model-merging output directory.

Usage (on the training machine, from the repository root)::

    python -m src.eval.diagnose_run <output_root> [--device auto] [--out DIR]

Supported layouts:

* the paired OUR comparison root (``opcm/``, ``average/``, ``our/``, ``audit/``);
* a plain DDINet/MFP merging root (``member_0..2/`` with ``run_config.json``).

The command only reads the output root.  It rebuilds each member's test
inputs from the arguments saved in ``run_config.json`` and writes CSV files,
``SUMMARY.md`` and a small ZIP into ``<output_root>/diagnostics`` (or
``--out``).  CIL/TIL and task confusion use the saved test probabilities, so
CIL equals the packaged score.  Head balancing and the expert ladder recompute
logits from the saved checkpoints; the recomputed probabilities are checked
against the saved ones.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.class_mapping import build_global_class_map, invert_class_map
from src.data.ddi_dataset import load_feature_columns, prepare_development_fold_context
from src.data.ddinet_fingerprints import DDINetFingerprintConfig, load_ddinet_fingerprint_cache
from src.data.fold_preprocessing import load_fold_preprocessing
from src.data.morgan_fingerprints import MorganFingerprintConfig, load_morgan_fingerprint_cache
from src.data.stratified_folds import fold_file_sha256
from src.eval import cil_diagnostics as diagnostics
from src.eval.merging_diagnostics import (
    head_row_biases,
    head_row_norms,
    stitch_expert_logits,
    task_logit_statistics,
    task_vector_geometry,
)
from src.methods.model_merging import TASK_ARITHMETIC_METHOD, TIES_METHOD, inspect_neural_merge_scope
from src.models.ddinet_member import DDINET_PAIR_INPUT_DIM
from src.models.mfp_siamese_member import MFP_SIAMESE_PAIR_DIM
from src.training import model_merging_training as training
from src.training import train_cil as engine
from src.training.fold_training import validate_fold_task_spec


MEMBERS = (0, 1, 2)
PATH_ARGUMENTS = (
    "train", "validation", "test", "feature_cols", "task_file", "outdir", "fold_assignments",
    "fold_manifest", "fold_preprocessing", "resume_fold_checkpoint", "task_cache_root",
    "source_shard_cache_root", "ddinet_fingerprint_cache", "mfp_fingerprint_cache",
)
PROBABILITY_TOLERANCE = 1e-4
PAIRED_BASE_FILES = ("task0_base_reference.pt", "shared_initialization.pt")


@dataclass(frozen=True)
class Arm:
    name: str
    member_roots: tuple[Path, ...]


@dataclass(frozen=True)
class Layout:
    kind: str
    arms: tuple[Arm, ...]
    expert_roots: tuple[Path, ...]
    packaged: dict[tuple[str, int], float]
    base_files: tuple[Path | None, ...]


def _log(message: str) -> None:
    print(f"[DIAGNOSE] {message}", flush=True)


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=True)["model_state"]


def detect_layout(root: Path) -> Layout:
    if (root / "opcm" / "member_0" / "run_config.json").is_file() and (root / "audit").is_dir():
        expert_roots = tuple(root / "opcm" / f"member_{m}" for m in MEMBERS)
        arms = tuple(Arm(name, tuple(root / name / f"member_{m}" for m in MEMBERS))
                     for name in ("opcm", "average", "our"))
        packaged = {}
        table = root / "macro_f1_comparison.csv"
        if table.is_file():
            for row in pd.read_csv(table).itertuples():
                packaged[(str(row.method), int(row.task))] = float(row.macro_f1)
        base_files = []
        for member_root in expert_roots:
            found = [member_root / "experts" / name for name in PAIRED_BASE_FILES
                     if (member_root / "experts" / name).is_file()]
            base_files.append(found[0] if found else None)
        return Layout("paired", arms, expert_roots, packaged, tuple(base_files))
    if (root / "member_0" / "run_config.json").is_file():
        expert_roots = tuple(root / f"member_{m}" for m in MEMBERS)
        first_config = json.loads((expert_roots[0] / "run_config.json").read_text(encoding="utf-8"))
        method = first_config["method"]
        task0_base = first_config.get("merging_base") == "task0"
        packaged = {}
        table = root / "ensemble_metrics.csv"
        if table.is_file():
            for row in pd.read_csv(table).itertuples():
                packaged[(method, int(row.task_id))] = float(row.macro_f1)
        # Task Arithmetic/TIES and every task-0-base run keep their base on disk
        # (the task-0 expert); paper OPCM/MagMax do not save their random
        # initialization.
        has_base = method in {TASK_ARITHMETIC_METHOD, TIES_METHOD} or task0_base
        base_files = tuple(
            member_root / "experts" / "task_0.pt" if has_base else None for member_root in expert_roots
        )
        return Layout("merging", (Arm(method, expert_roots),), expert_roots, packaged, base_files)
    raise ValueError(f"Unrecognized output layout: {root}")


def _arguments(config: dict) -> argparse.Namespace:
    arguments = config.get("arguments")
    if arguments is None:
        raise ValueError("run_config.json has no saved arguments; post-hoc diagnostics need a DDINet or MFP run.")
    namespace = argparse.Namespace(**arguments)
    for key in PATH_ARGUMENTS:
        value = getattr(namespace, key, None)
        if value is not None:
            setattr(namespace, key, Path(value))
    return namespace


@dataclass
class MemberData:
    global_map: dict[int, int]
    inverse: dict[int, int]
    rows_by_task: dict[int, list[int]]
    task_of_class: dict[int, int]
    values: np.ndarray
    labels: np.ndarray
    sample_ids: np.ndarray
    model: torch.nn.Module
    head_weight_key: str
    head_bias_key: str | None
    backbone_keys: tuple[str, ...]
    batch_size: int


def load_member(config: dict, device: str) -> MemberData:
    """Rebuild one member's test inputs exactly as run_model_merging_member did."""

    args = _arguments(config)
    ddinet = args.variant == "ddinet_multiclass_cil"
    mfp = args.variant == "mfp_siamese_member"
    if not (ddinet or mfp):
        raise ValueError(f"Post-hoc diagnostics support DDINet and MFP-Siamese, got {args.variant}.")
    if mfp:
        args._merging_fingerprint_cache = load_morgan_fingerprint_cache(
            args.mfp_fingerprint_cache, expected_config=MorganFingerprintConfig(n_bits=2048, consumer="mfp_siamese"))
    else:
        args._merging_fingerprint_cache = load_ddinet_fingerprint_cache(
            args.ddinet_fingerprint_cache, expected_config=DDINetFingerprintConfig())
    if fold_file_sha256(args.task_file) != config["task_file_sha256"]:
        raise ValueError("The task file changed since this run.")
    columns = load_feature_columns(args.feature_cols)
    context = prepare_development_fold_context(
        args.fold_assignments, args.fold_manifest,
        source_paths={"train": args.train, "validation": args.validation, "test": args.test},
    )
    tasks = validate_fold_task_spec(engine.load_task_spec(args.task_file), context)
    global_map = build_global_class_map(raw for task in tasks for raw in task["classes"])
    prep = load_fold_preprocessing(
        args.fold_preprocessing, context=context, task_file=args.task_file, feature_columns=columns,
        member_id=args.member_id, validation_fold=args.member_id, policy=args.preprocessing_policy,
        experiment_seed=args.seed, expected_sha256=config["preprocessing_sha256"],
    )
    args._merging_task_id = 0
    values, labels, metadata = training._load_task_arrays(
        args, context=context, prep=prep, columns=columns, task_classes=list(global_map), role="test",
    )
    model = engine.expand_model_for_seen_classes(
        None, None, global_map, variant=args.variant,
        input_dim=MFP_SIAMESE_PAIR_DIM if mfp else DDINET_PAIR_INPUT_DIM,
        dropout=args.dropout, activation=args.activation, norm=args.norm,
        method=args.method if ddinet else None, active_class_indices=list(range(len(global_map))),
    ).to(device)
    scope = inspect_neural_merge_scope(model)
    rows_by_task = {int(task["task_id"]): sorted(global_map[c] for c in task["classes"]) for task in tasks}
    task_of_class = {int(raw): int(task["task_id"]) for task in tasks for raw in task["classes"]}
    return MemberData(
        global_map=global_map, inverse=invert_class_map(global_map), rows_by_task=rows_by_task,
        task_of_class=task_of_class, values=values, labels=np.asarray(labels, dtype=np.int64),
        sample_ids=np.asarray(metadata["sample_id"]), model=model,
        head_weight_key=scope.head_weight_key, head_bias_key=scope.head_bias_key,
        backbone_keys=scope.backbone_parameter_keys,
        batch_size=int(args.evaluation_batch_size),
    )


def forward_logits(data: MemberData, state: dict[str, torch.Tensor], device: str) -> np.ndarray:
    """Raw fixed-head logits [N, all classes] for every test sample."""

    data.model.load_state_dict(state, strict=True)
    data.model.eval()
    loader = DataLoader(engine.build_tensor_dataset(data.values, np.zeros(len(data.labels), dtype=np.int64)),
                        batch_size=data.batch_size, shuffle=False, drop_last=False)
    outputs = []
    with torch.no_grad():
        for features, _ in loader:
            outputs.append(data.model(features.to(device)).double().cpu().numpy())
    return np.concatenate(outputs)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def _add(store: dict, key, value: np.ndarray) -> None:
    store[key] = value if key not in store else store[key] + value


def run(root: Path, out: Path, device: str) -> Path:
    layout = detect_layout(root)
    if out.exists():
        raise FileExistsError(f"Diagnostics output already exists; never overwrite: {out}")
    device = engine.resolve_device(device)
    tasks = range(8)
    probability_sum: dict[tuple[str, int], np.ndarray] = {}
    balanced_sum: dict[tuple[str, int], np.ndarray] = {}
    balanced_members: dict[tuple[str, int], int] = {}
    stitched_sum: dict[int, np.ndarray] = {}
    consistency_rows, head_rows, geometry_rows = [], [], []
    reference = None
    for member in MEMBERS:
        config = json.loads((layout.expert_roots[member] / "run_config.json").read_text(encoding="utf-8"))
        if int(config["member_id"]) != member:
            raise ValueError(f"run_config.json of member {member} has member_id={config['member_id']}.")
        _log(f"member={member} loading test inputs")
        data = load_member(config, device)
        if reference is None:
            # Keep only the light, member-independent fields; never the inputs.
            reference = argparse.Namespace(
                labels=data.labels, sample_ids=data.sample_ids, rows_by_task=data.rows_by_task,
                inverse=data.inverse, task_of_class=data.task_of_class,
            )
        elif not (np.array_equal(reference.sample_ids, data.sample_ids)
                  and np.array_equal(reference.labels, data.labels)):
            raise ValueError("Members disagree on the test samples.")

        experts = {t: _load_state(layout.expert_roots[member] / "experts" / f"task_{t}.pt") for t in tasks}
        expert_logits = {t: forward_logits(data, experts[t], device)[:, data.rows_by_task[t]] for t in tasks}
        expert_classes = {t: np.asarray([data.inverse[r] for r in data.rows_by_task[t]], dtype=np.int64)
                          for t in tasks}
        if layout.base_files[member] is not None:
            base = _load_state(layout.base_files[member])
            for row in task_vector_geometry(base, experts, data.backbone_keys):
                geometry_rows.append({"member": member, "base": layout.base_files[member].name, **row})
        _log(f"member={member} experts evaluated")

        for boundary in tasks:
            seen_rows = sorted(r for t in range(boundary + 1) for r in data.rows_by_task[t])
            class_ids = np.asarray([data.inverse[r] for r in seen_rows], dtype=np.int64)
            keep = np.isin(data.labels, class_ids)
            stitched = stitch_expert_logits(
                {t: expert_logits[t][keep] for t in range(boundary + 1)}, expert_classes, class_ids)
            _add(stitched_sum, boundary, _softmax(stitched))
            for arm in layout.arms:
                task_dir = arm.member_roots[member] / "merged" / f"task_{boundary}"
                with np.load(task_dir / "test_predictions.npz", allow_pickle=False) as saved:
                    if not (np.array_equal(saved["sample_id"], data.sample_ids[keep])
                            and np.array_equal(saved["labels"], data.labels[keep])
                            and np.array_equal(saved["class_ids"], class_ids)):
                        raise ValueError(f"Saved predictions are not aligned: {task_dir}")
                    probabilities = np.asarray(saved["probabilities"], dtype=np.float64)
                _add(probability_sum, (arm.name, boundary), probabilities)
                if not (task_dir / "model.pt").is_file():
                    continue
                state = _load_state(task_dir / "model.pt")
                logits = forward_logits(data, state, device)[keep][:, seen_rows]
                difference = float(np.abs(_softmax(logits) - probabilities).max())
                consistency_rows.append({"check": "recomputed_vs_saved_probability", "arm": arm.name,
                                         "member": member, "task": boundary, "max_abs_difference": difference,
                                         "ok": difference <= PROBABILITY_TOLERANCE})
                norms = head_row_norms(state, data.head_weight_key, seen_rows)
                biases = head_row_biases(state, data.head_bias_key, seen_rows)
                factors = diagnostics.task_balance_factors(norms, class_ids, data.task_of_class)
                logit_stats = task_logit_statistics(logits, data.labels[keep], class_ids, data.task_of_class)
                for task in range(boundary + 1):
                    mask = np.asarray([data.task_of_class[int(c)] == task for c in class_ids])
                    head_rows.append({"arm": arm.name, "member": member, "boundary": boundary, "task": task,
                                      "mean_head_row_norm": float(norms[mask].mean()),
                                      "mean_head_bias": float(biases[mask].mean()),
                                      "balance_factor": factors[task], **logit_stats[task]})
                balanced = diagnostics.balance_logits(logits, norms, class_ids, data.task_of_class)
                _add(balanced_sum, (arm.name, boundary), _softmax(balanced))
                balanced_members[(arm.name, boundary)] = balanced_members.get((arm.name, boundary), 0) + 1
        _log(f"member={member} done")
        del data, experts, expert_logits

    assert reference is not None
    summary_rows, old_new_rows, confusion_rows, ladder_rows = [], [], [], []
    for boundary in tasks:
        seen_rows = sorted(r for t in range(boundary + 1) for r in reference.rows_by_task[t])
        class_ids = np.asarray([reference.inverse[r] for r in seen_rows], dtype=np.int64)
        labels = reference.labels[np.isin(reference.labels, class_ids)]
        stitched = stitched_sum[boundary] / len(MEMBERS)
        expert_til = diagnostics.macro_f1(
            labels, diagnostics.til_predictions(stitched, labels, class_ids, reference.task_of_class), class_ids)
        expert_cil = diagnostics.macro_f1(labels, diagnostics.cil_predictions(stitched, class_ids), class_ids)
        for arm in layout.arms:
            probabilities = probability_sum[(arm.name, boundary)] / len(MEMBERS)
            result = diagnostics.diagnose_boundary(
                [probabilities], labels, class_ids, reference.task_of_class, new_task=boundary, kind="probabilities")
            balanced = None
            if balanced_members.get((arm.name, boundary)) == len(MEMBERS):
                predictions = diagnostics.cil_predictions(balanced_sum[(arm.name, boundary)], class_ids)
                balanced = diagnostics.macro_f1(labels, predictions, class_ids)
            cil, til = result["cil_macro_f1"], result["til_macro_f1"]
            summary_rows.append({
                "arm": arm.name, "task": boundary, "seen_classes": len(class_ids), "test_samples": len(labels),
                "cil_macro_f1": cil, "til_macro_f1": til, "balanced_macro_f1": balanced,
                "til_minus_cil": til - cil, "balanced_minus_cil": None if balanced is None else balanced - cil,
            })
            old_new_rows.append({"arm": arm.name, "task": boundary, **result["old_new"]})
            for row in result["task_confusion"]:
                confusion_rows.append({"arm": arm.name, "task": boundary, **row})
            ladder_rows.append({
                "arm": arm.name, "task": boundary,
                "a_expert_til": expert_til, "b_merged_til": til, "c_experts_cil": expert_cil, "d_merged_cil": cil,
                "a_minus_b_weight_merge_loss": expert_til - til, "a_minus_c_head_competition_loss": expert_til - expert_cil,
            })
            packaged = layout.packaged.get((arm.name, boundary))
            if packaged is not None:
                consistency_rows.append({"check": "cil_vs_packaged_macro_f1", "arm": arm.name, "member": None,
                                         "task": boundary, "max_abs_difference": abs(cil - packaged),
                                         "ok": abs(cil - packaged) <= 1e-9})

    out.mkdir(parents=True)
    frames = {
        "cil_til_balanced.csv": pd.DataFrame(summary_rows),
        "old_new_f1.csv": pd.DataFrame(old_new_rows),
        "task_confusion.csv": pd.DataFrame(confusion_rows),
        "merging_ladder.csv": pd.DataFrame(ladder_rows),
        "task_head_norms.csv": pd.DataFrame(head_rows),
        "task_vector_geometry.csv": pd.DataFrame(geometry_rows),
        "consistency_check.csv": pd.DataFrame(consistency_rows).astype({"member": "Int64"}),
    }
    for name, frame in frames.items():
        frame.to_csv(out / name, index=False)
    (out / "SUMMARY.md").write_text(_summary(root, layout, frames), encoding="utf-8")
    archive = out / f"{root.name}_diagnostics.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name in [*frames, "SUMMARY.md"]:
            zipped.write(out / name, name)
    _log(f"wrote {out}")
    _log(f"zip {archive}")
    return archive


def _markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(none)_\n"

    def cell(value) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "—"
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _summary(root: Path, layout: Layout, frames: dict[str, pd.DataFrame]) -> str:
    final = 7
    summary = frames["cil_til_balanced.csv"]
    ladder = frames["merging_ladder.csv"]
    confusion = frames["task_confusion.csv"]
    consistency = frames["consistency_check.csv"]
    geometry = frames["task_vector_geometry.csv"]
    parts = [f"# Diagnostics: {root.name}\n", f"Layout: `{layout.kind}`. Ensemble of members 0, 1, 2. Task {final} = 178 classes.\n"]
    failed = int((~consistency["ok"].astype(bool)).sum()) if not consistency.empty else 0
    parts.append(f"## Consistency\n\n{len(consistency)} checks, {failed} failed. "
                 "Read failures before trusting anything below.\n")
    parts.append("## CIL / TIL / head-balanced Macro-F1 at the final task\n")
    parts.append(_markdown(summary[summary.task == final].drop(columns=["task"])))
    parts.append("\n## Expert ladder at the final task\n\n"
                 "a expert+task ID, b merged+task ID, c experts without task ID (no merge), d merged without task ID.\n\n")
    parts.append(_markdown(ladder[ladder.task == final][
        ["arm", "a_expert_til", "b_merged_til", "c_experts_cil", "d_merged_cil"]]))
    parts.append("\n## Share of test samples predicted into each task (final task, CIL)\n\n")
    final_confusion = confusion[confusion.task == final]
    if not final_confusion.empty:
        shares = (final_confusion.groupby(["arm", "predicted_task"])["count"].sum()
                  / final_confusion.groupby("arm")["count"].sum()).unstack("predicted_task")
        shares.columns = [f"task_{int(column)}" for column in shares.columns]
        parts.append(_markdown(shares.reset_index()))
    head = frames["task_head_norms.csv"]
    parts.append("\n## Head at the final task (mean over members)\n\n"
                 "own/rival: on samples of task t, mean max logit inside vs outside block t. "
                 "own < rival means task t loses its own samples; rival_task_0_share is how often "
                 "the winning rival belongs to task 0.\n\n")
    final_head = head[head.boundary == final] if not head.empty else head
    if final_head.empty:
        parts.append("_(no final checkpoint)_\n")
    else:
        columns = ["mean_head_row_norm", "mean_head_bias", "own_max_logit", "rival_max_logit", "rival_task_0_share"]
        parts.append(_markdown(final_head.groupby(["arm", "task"])[columns].mean().reset_index()))
    parts.append("\n## Task-vector geometry (all backbone parameters, mean over members)\n\n")
    if geometry.empty:
        parts.append("Not available: this run did not save its merge base.\n")
    else:
        overall = geometry[geometry.layer == "all"]
        relative = overall[overall.metric == "relative_norm"].groupby("task_i")["value"].mean()
        cosine = overall[overall.metric == "cosine"]["value"]
        parts.append(_markdown(pd.DataFrame({"task": relative.index.astype(int),
                                             "relative_norm": relative.values})))
        if not cosine.empty:
            parts.append(f"\nPairwise cosine over members: mean {cosine.mean():.4f}, "
                         f"min {cosine.min():.4f}, max {cosine.max():.4f}.\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    return run(root, args.out or root / "diagnostics", args.device)


if __name__ == "__main__":
    main(sys.argv[1:])
