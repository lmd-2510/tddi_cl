"""Post-hoc CIL diagnostics for a finished output directory.

Usage (on the training machine, from the repository root)::

    python -m src.eval.diagnose_run <output_root> [--device auto] [--out DIR] [--keep-logits] [--keep-features]

``--keep-logits`` also writes the final task's logits (float16), head-row
norms/biases and train-fold class counts to ``<out>/head_logits/`` for
post-hoc head studies; they are not part of the diagnostics ZIP.

``--keep-features`` writes the final model's penultimate features (the input
of the fixed head, float16) of every member's train folds, validation fold and
the test set, with the 178 head rows, to ``<out>/features/`` for prototype
(NCM) and linear-probe studies.  Logits rebuilt from the kept features must
match the run's own saved outputs, otherwise the export fails.

Supported layouts:

* ``cl``: a frozen-fold CL run (``member_0..2/`` with ``member_predictions/``);
  everything is read from the exported member logits and ``best_model.pt``.
* ``merging``: a DDINet/MFP model-merging run (``member_0..2/`` with
  ``experts/`` and ``merged/``); test probabilities are read, logits are
  recomputed from the saved checkpoints.
* ``paired``: the OUR comparison root (``opcm/``, ``average/``, ``our/``).

Two splits, combined the same way as the main pipeline:

* ``test``: the three members share the test set; probabilities are averaged.
* ``validation``: each member scores its own held-out fold; the three folds
  are concatenated (out-of-fold).  Use this split to choose a head fix.

The command only reads the output root and writes CSV files, ``SUMMARY.md``
and a small ZIP into ``<output_root>/diagnostics`` (or ``--out``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import pickle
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
from src.eval.predictions import load_member_prediction_artifact
from src.methods.model_merging import TASK_ARITHMETIC_METHOD, TIES_METHOD, inspect_neural_merge_scope
from src.models.ddinet_member import DDINET_PAIR_INPUT_DIM
from src.models.mfp_siamese_member import MFP_SIAMESE_PAIR_DIM
from src.training import model_merging_training as training
from src.training import train_cil as engine
from src.training.fold_training import validate_fold_task_spec


MEMBERS = (0, 1, 2)
TASKS = tuple(range(8))
FINAL_TASK = TASKS[-1]
HEAD_LOGITS_DIR = "head_logits"
FEATURES_DIR = "features"
FEATURE_SPLITS = ("train", "validation", "test")
FEATURE_LOGIT_TOLERANCE = 1e-3
SPLITS = ("validation", "test")
PATH_ARGUMENTS = (
    "train", "validation", "test", "feature_cols", "task_file", "outdir", "fold_assignments",
    "fold_manifest", "fold_preprocessing", "resume_fold_checkpoint", "task_cache_root",
    "source_shard_cache_root", "ddinet_fingerprint_cache", "mfp_fingerprint_cache",
)
PROBABILITY_TOLERANCE = 1e-4
PAIRED_BASE_FILES = ("task0_base_reference.pt", "shared_initialization.pt")


def _log(message: str) -> None:
    print(f"[DIAGNOSE] {message}", flush=True)


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)["model_state"]
    except pickle.UnpicklingError:
        # Experts written by merging_resume.ResumableExpertTrainer also carry
        # Python/NumPy RNG state, which weights_only refuses.  These files are
        # produced by this repository's own pipeline inside the run being
        # diagnosed, so a full load is acceptable here.
        return torch.load(path, map_location="cpu", weights_only=False)["model_state"]


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- layout


@dataclass(frozen=True)
class Arm:
    name: str
    member_roots: tuple[Path, ...]


@dataclass(frozen=True)
class Layout:
    kind: str
    arms: tuple[Arm, ...]
    member_roots: tuple[Path, ...]
    packaged: dict[tuple[str, int], float]
    base_files: tuple[Path | None, ...]


def detect_layout(root: Path) -> Layout:
    if (root / "opcm" / "member_0" / "run_config.json").is_file() and (root / "audit").is_dir():
        member_roots = tuple(root / "opcm" / f"member_{m}" for m in MEMBERS)
        arms = tuple(Arm(name, tuple(root / name / f"member_{m}" for m in MEMBERS))
                     for name in ("opcm", "average", "our"))
        packaged = {}
        if (root / "macro_f1_comparison.csv").is_file():
            for row in pd.read_csv(root / "macro_f1_comparison.csv").itertuples():
                packaged[(str(row.method), int(row.task))] = float(row.macro_f1)
        base_files = []
        for member_root in member_roots:
            found = [member_root / "experts" / name for name in PAIRED_BASE_FILES
                     if (member_root / "experts" / name).is_file()]
            base_files.append(found[0] if found else None)
        return Layout("paired", arms, member_roots, packaged, tuple(base_files))
    config_path = root / "member_0" / "run_config.json"
    if not config_path.is_file():
        raise ValueError(f"Unrecognized output layout: {root}")
    member_roots = tuple(root / f"member_{m}" for m in MEMBERS)
    first = _read_json(config_path)
    if "resolved" in first and (root / "member_0" / "member_predictions").is_dir():
        method = first["resolved"]["method"]
        packaged = {}
        for task in TASKS:
            report = root / "offline_evaluation" / f"task_{task}" / "test_threshold_report.json"
            if report.is_file():
                packaged[(method, task)] = float(_read_json(report)["full_set"]["macro_f1"])
        return Layout("cl", (Arm(method, member_roots),), member_roots, packaged, (None,) * len(MEMBERS))
    method = first["method"]
    packaged = {}
    if (root / "ensemble_metrics.csv").is_file():
        for row in pd.read_csv(root / "ensemble_metrics.csv").itertuples():
            packaged[(method, int(row.task_id))] = float(row.macro_f1)
    # Task Arithmetic/TIES and task-0-base runs keep their base on disk (the
    # task-0 expert); paper OPCM/MagMax do not save their random initialization.
    has_base = method in {TASK_ARITHMETIC_METHOD, TIES_METHOD} or first.get("merging_base") == "task0"
    base_files = tuple(member_root / "experts" / "task_0.pt" if has_base else None for member_root in member_roots)
    return Layout("merging", (Arm(method, member_roots),), member_roots, packaged, base_files)


# --------------------------------------------------------------------------- results


@dataclass
class Results:
    summary: list = field(default_factory=list)
    old_new: list = field(default_factory=list)
    confusion: list = field(default_factory=list)
    ladder: list = field(default_factory=list)
    head: list = field(default_factory=list)
    geometry: list = field(default_factory=list)
    consistency: list = field(default_factory=list)

    def boundary(self, split, arm, task, labels, class_ids, task_of_class, cil, til, balanced_cil=None):
        result = diagnostics.diagnose_predictions(labels, cil, til, class_ids, task_of_class, new_task=task)
        balanced = None if balanced_cil is None else diagnostics.macro_f1(labels, balanced_cil, class_ids)
        cil_f1, til_f1 = result["cil_macro_f1"], result["til_macro_f1"]
        self.summary.append({
            "split": split, "arm": arm, "task": task, "seen_classes": len(class_ids), "samples": len(labels),
            "cil_macro_f1": cil_f1, "til_macro_f1": til_f1, "balanced_macro_f1": balanced,
            "til_minus_cil": til_f1 - cil_f1, "balanced_minus_cil": None if balanced is None else balanced - cil_f1,
        })
        self.old_new.append({"split": split, "arm": arm, "task": task, **result["old_new"]})
        for row in result["task_confusion"]:
            self.confusion.append({"split": split, "arm": arm, "task": task, **row})
        return cil_f1, til_f1

    def head_rows(self, split, arm, member, task, logits, labels, class_ids, task_of_class, norms, biases):
        factors = diagnostics.task_balance_factors(norms, class_ids, task_of_class)
        stats = task_logit_statistics(logits, labels, class_ids, task_of_class)
        column_task = np.asarray([task_of_class[int(c)] for c in class_ids])
        for block in range(task + 1):
            mask = column_task == block
            self.head.append({"split": split, "arm": arm, "member": member, "boundary": task, "task": block,
                              "mean_head_row_norm": float(norms[mask].mean()),
                              "mean_head_bias": float(biases[mask].mean()),
                              "balance_factor": factors[block], **stats[block]})

    def check(self, check, arm, member, task, split, difference, tolerance):
        self.consistency.append({"check": check, "split": split, "arm": arm, "member": member, "task": task,
                                 "max_abs_difference": difference, "ok": difference <= tolerance})


class HeadLogitStore:
    """Keep final-task logits and head statistics for post-hoc head studies.

    One compressed file per (arm, member, split) under ``head_logits/<arm>/``:
    float16 logits over the seen classes, labels, sample ids, class ids, the
    L2 norm and bias of every head row, and the member's train-fold class
    counts (for logit adjustment).  Test files share samples across members
    (combine by averaging probabilities); validation files hold each member's
    own fold (combine by concatenation).
    """

    def __init__(self, directory: Path | None, layout: str):
        self.directory = directory
        self.layout = layout
        self.task_of_class: dict[int, int] = {}
        self.files: list[str] = []

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    def save(self, arm, member, split, *, logits, labels, sample_ids, class_ids, norms, biases, counts):
        if not self.enabled:
            return
        path = self.directory / arm / f"member_{member}_{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, logits=np.asarray(logits, dtype=np.float16), labels=np.asarray(labels, dtype=np.int64),
            sample_ids=np.asarray(sample_ids).astype(np.str_), class_ids=np.asarray(class_ids, dtype=np.int64),
            head_row_norm=np.asarray(norms, dtype=np.float64), head_bias=np.asarray(biases, dtype=np.float64),
            train_class_count=np.asarray(counts, dtype=np.int64),
        )
        self.files.append(path.relative_to(self.directory).as_posix())

    def finish(self, arms):
        if not self.enabled:
            return
        (self.directory / "meta.json").write_text(json.dumps({
            "kind": "ddi_cil_head_logits_v1", "layout": self.layout, "task": FINAL_TASK, "arms": list(arms),
            "members": list(MEMBERS), "files": sorted(self.files),
            "task_of_class": {str(raw): task for raw, task in sorted(self.task_of_class.items())},
            "combine": {"test": "mean_of_member_probabilities", "validation": "concatenate_out_of_fold"},
            "logits_dtype": "float16",
        }, indent=2) + "\n", encoding="utf-8")


def _train_class_counts(context, member: int, class_ids: np.ndarray) -> np.ndarray:
    """Label counts of the member's train folds (no descriptor columns read)."""

    from src.data.ddi_dataset import load_development_fold_identity

    labels, _ = load_development_fold_identity(context, role="train", member_id=member, validation_fold=member)
    values, counts = np.unique(np.asarray(labels, dtype=np.int64), return_counts=True)
    lookup = dict(zip(values.tolist(), counts.tolist()))
    return np.asarray([lookup.get(int(raw), 0) for raw in class_ids], dtype=np.int64)


def _predict(probabilities, labels, class_ids, task_of_class):
    return (diagnostics.cil_predictions(probabilities, class_ids),
            diagnostics.til_predictions(probabilities, labels, class_ids, task_of_class))


def _balanced_probabilities(logits, norms, class_ids, task_of_class):
    return _softmax(diagnostics.balance_logits(logits, norms, class_ids, task_of_class))


class OutOfFold:
    """Concatenate per-member predictions of one (arm, task) on disjoint folds."""

    def __init__(self):
        self.parts = defaultdict(list)

    def add(self, key, **arrays):
        self.parts[key].append(arrays)

    def combined(self, key):
        parts = self.parts[key]
        return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


# --------------------------------------------------------------------------- merging runs


def _arguments(config: dict) -> argparse.Namespace:
    arguments = config.get("arguments")
    if arguments is None:
        raise ValueError("run_config.json has no saved arguments; merging diagnostics need a DDINet or MFP run.")
    namespace = argparse.Namespace(**arguments)
    for key in PATH_ARGUMENTS:
        value = getattr(namespace, key, None)
        if value is not None:
            setattr(namespace, key, Path(value))
    return namespace


@dataclass
class MemberEnv:
    args: argparse.Namespace
    context: object
    prep: object
    columns: list
    global_map: dict[int, int]
    inverse: dict[int, int]
    rows_by_task: dict[int, list[int]]
    task_of_class: dict[int, int]
    model: torch.nn.Module
    head_weight_key: str
    head_bias_key: str | None
    backbone_keys: tuple[str, ...]
    batch_size: int


def prepare_member(config: dict, device: str) -> MemberEnv:
    """Rebuild one member's data context and model exactly as training did.

    Merging runs (DDINet/MFP) and, for feature export, frozen-fold CL runs
    (whose run_config keeps the hashes under ``resolved``).
    """

    args = _arguments(config)
    cl = "resolved" in config
    if cl:
        config = {**config, "task_file_sha256": config["resolved"]["task_file_sha256"],
                  "preprocessing_sha256": config["resolved"]["preprocessing_sha256"]}
    ddinet = args.variant == "ddinet_multiclass_cil"
    mfp = args.variant == "mfp_siamese_member"
    if not (ddinet or mfp or cl):
        raise ValueError(f"Merging diagnostics support DDINet and MFP-Siamese, got {args.variant}.")
    if mfp:
        args._merging_fingerprint_cache = load_morgan_fingerprint_cache(
            args.mfp_fingerprint_cache, expected_config=MorganFingerprintConfig(n_bits=2048, consumer="mfp_siamese"))
    elif ddinet:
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
    # Same builder and arguments as fold_training (CL) / model_merging_training.
    model = engine.expand_model_for_seen_classes(
        None, None, global_map, variant=args.variant,
        input_dim=MFP_SIAMESE_PAIR_DIM if mfp else DDINET_PAIR_INPUT_DIM if ddinet else len(columns),
        dropout=args.dropout, activation=args.activation, norm=args.norm,
        method=args.method if (ddinet or cl) else None, active_class_indices=list(range(len(global_map))),
    ).to(device)
    scope = inspect_neural_merge_scope(model)
    return MemberEnv(
        args=args, context=context, prep=prep, columns=columns, global_map=global_map,
        inverse=invert_class_map(global_map),
        rows_by_task={int(t["task_id"]): sorted(global_map[c] for c in t["classes"]) for t in tasks},
        task_of_class={int(raw): int(t["task_id"]) for t in tasks for raw in t["classes"]},
        model=model, head_weight_key=scope.head_weight_key, head_bias_key=scope.head_bias_key,
        backbone_keys=scope.backbone_parameter_keys, batch_size=int(args.evaluation_batch_size),
    )


def load_arrays(env: MemberEnv, role: str):
    env.args._merging_task_id = 0
    values, labels, metadata = training._load_task_arrays(
        env.args, context=env.context, prep=env.prep, columns=env.columns,
        task_classes=list(env.global_map), role=role,
    )
    return values, np.asarray(labels, dtype=np.int64), np.asarray(metadata["sample_id"])


def forward_logits(env: MemberEnv, state: dict[str, torch.Tensor], values: np.ndarray, device: str) -> np.ndarray:
    """Raw fixed-head logits [N, all classes]."""

    env.model.load_state_dict(state, strict=True)
    env.model.eval()
    loader = DataLoader(engine.build_tensor_dataset(values, np.zeros(len(values), dtype=np.int64)),
                        batch_size=env.batch_size, shuffle=False, drop_last=False)
    outputs = []
    with torch.no_grad():
        for features, _ in loader:
            outputs.append(env.model(features.to(device)).float().cpu().numpy())
    return np.concatenate(outputs)


def _seen(env: MemberEnv, task: int):
    rows = sorted(r for t in range(task + 1) for r in env.rows_by_task[t])
    return rows, np.asarray([env.inverse[r] for r in rows], dtype=np.int64)


def _expert_logits(env, experts, values, device):
    """Each expert's logits on its own task block, for every sample."""

    return {t: forward_logits(env, experts[t], values, device)[:, env.rows_by_task[t]] for t in TASKS}


def _expert_classes(env):
    return {t: np.asarray([env.inverse[r] for r in env.rows_by_task[t]], dtype=np.int64) for t in TASKS}


def run_merging(layout: Layout, device: str, results: Results, store: HeadLogitStore) -> None:
    configs = [_read_json(root / "run_config.json") for root in layout.member_roots]
    for member, config in enumerate(configs):
        if int(config["member_id"]) != member:
            raise ValueError(f"run_config.json of member {member} has member_id={config['member_id']}.")
    envs = [prepare_member(config, device) for config in configs]
    reference = envs[0]
    task_of_class = reference.task_of_class
    store.task_of_class = task_of_class
    final_class_ids = _seen(reference, FINAL_TASK)[1]
    train_counts = ([_train_class_counts(env.context, member, final_class_ids) for member, env in enumerate(envs)]
                    if store.enabled else None)
    experts = [{t: _load_state(root / "experts" / f"task_{t}.pt") for t in TASKS} for root in layout.member_roots]
    for member, base_file in enumerate(layout.base_files):
        if base_file is not None:
            for row in task_vector_geometry(_load_state(base_file), experts[member], envs[member].backbone_keys):
                results.geometry.append({"member": member, "base": base_file.name, **row})

    # ---- test: members share the inputs (raw-identity fingerprints); average probabilities.
    if any(env.args.preprocessing_policy != "raw_identity" for env in envs):
        raise ValueError("Merging diagnostics expect raw-identity inputs shared by all members.")
    _log("test: loading shared inputs")
    test_values, test_labels, test_ids = load_arrays(reference, "test")
    expert_test = [_expert_logits(envs[m], experts[m], test_values, device) for m in MEMBERS]
    expert_classes = _expert_classes(reference)
    for task in TASKS:
        rows, class_ids = _seen(reference, task)
        keep = np.isin(test_labels, class_ids)
        labels = test_labels[keep]
        stitched = sum(_softmax(stitch_expert_logits({t: expert_test[m][t][keep] for t in range(task + 1)},
                                                     expert_classes, class_ids)) for m in MEMBERS) / len(MEMBERS)
        expert_cil, expert_til = _predict(stitched, labels, class_ids, task_of_class)
        expert_scores = (diagnostics.macro_f1(labels, expert_til, class_ids),
                         diagnostics.macro_f1(labels, expert_cil, class_ids))
        for arm in layout.arms:
            probabilities, balanced = [], []
            for member in MEMBERS:
                task_dir = arm.member_roots[member] / "merged" / f"task_{task}"
                saved = None
                if (task_dir / "test_predictions.npz").is_file():
                    with np.load(task_dir / "test_predictions.npz", allow_pickle=False) as npz:
                        if not (np.array_equal(npz["sample_id"], test_ids[keep])
                                and np.array_equal(npz["labels"], labels)
                                and np.array_equal(npz["class_ids"], class_ids)):
                            raise ValueError(f"Saved predictions are not aligned: {task_dir}")
                        saved = np.asarray(npz["probabilities"], dtype=np.float64)
                if (task_dir / "model.pt").is_file():
                    state = _load_state(task_dir / "model.pt")
                    logits = forward_logits(envs[member], state, test_values[keep], device)[:, rows]
                    recomputed = _softmax(logits)
                    if saved is not None:
                        results.check("recomputed_vs_saved_probability", arm.name, member, task, "test",
                                      float(np.abs(recomputed - saved).max()), PROBABILITY_TOLERANCE)
                    norms = head_row_norms(state, envs[member].head_weight_key, rows)
                    biases = head_row_biases(state, envs[member].head_bias_key, rows)
                    results.head_rows("test", arm.name, member, task, logits, labels, class_ids, task_of_class,
                                      norms, biases)
                    balanced.append(_balanced_probabilities(logits, norms, class_ids, task_of_class))
                    if task == FINAL_TASK:
                        store.save(arm.name, member, "test", logits=logits, labels=labels,
                                   sample_ids=test_ids[keep], class_ids=class_ids, norms=norms, biases=biases,
                                   counts=train_counts[member] if train_counts else None)
                    saved = recomputed if saved is None else saved
                if saved is not None:
                    probabilities.append(saved)
            if len(probabilities) != len(MEMBERS):
                continue
            cil, til = _predict(np.mean(probabilities, axis=0), labels, class_ids, task_of_class)
            balanced_cil = None
            if len(balanced) == len(MEMBERS):
                balanced_cil = diagnostics.cil_predictions(np.mean(balanced, axis=0), class_ids)
            cil_f1, til_f1 = results.boundary("test", arm.name, task, labels, class_ids, task_of_class,
                                              cil, til, balanced_cil)
            results.ladder.append(_ladder_row("test", arm.name, task, expert_scores, til_f1, cil_f1))
            packaged = layout.packaged.get((arm.name, task))
            if packaged is not None:
                results.check("cil_vs_packaged_macro_f1", arm.name, None, task, "test", abs(cil_f1 - packaged), 1e-9)
        _log(f"test: task {task} done")
    del test_values, expert_test

    # ---- validation: each member scores its own fold; concatenate (out-of-fold).
    folds = OutOfFold()
    seen_ids: set = set()
    for member in MEMBERS:
        env = envs[member]
        _log(f"validation: member {member}")
        values, fold_labels, fold_ids = load_arrays(env, "validation")
        if seen_ids & set(fold_ids.tolist()):
            raise ValueError("Validation folds overlap between members.")
        seen_ids.update(fold_ids.tolist())
        expert_val = _expert_logits(env, experts[member], values, device)
        for task in TASKS:
            rows, class_ids = _seen(env, task)
            keep = np.isin(fold_labels, class_ids)
            labels = fold_labels[keep]
            stitched = _softmax(stitch_expert_logits({t: expert_val[t][keep] for t in range(task + 1)},
                                                     expert_classes, class_ids))
            expert_cil, expert_til = _predict(stitched, labels, class_ids, task_of_class)
            folds.add(("__experts__", task), labels=labels, cil=expert_cil, til=expert_til)
            for arm in layout.arms:
                task_dir = arm.member_roots[member] / "merged" / f"task_{task}"
                if not (task_dir / "model.pt").is_file():
                    continue
                state = _load_state(task_dir / "model.pt")
                logits = forward_logits(env, state, values[keep], device)[:, rows]
                cil, til = _predict(_softmax(logits), labels, class_ids, task_of_class)
                norms = head_row_norms(state, env.head_weight_key, rows)
                biases = head_row_biases(state, env.head_bias_key, rows)
                results.head_rows("validation", arm.name, member, task, logits, labels, class_ids, task_of_class,
                                  norms, biases)
                if task == FINAL_TASK:
                    store.save(arm.name, member, "validation", logits=logits, labels=labels,
                               sample_ids=fold_ids[keep], class_ids=class_ids, norms=norms, biases=biases,
                               counts=train_counts[member] if train_counts else None)
                balanced_cil = diagnostics.cil_predictions(
                    _balanced_probabilities(logits, norms, class_ids, task_of_class), class_ids)
                folds.add((arm.name, task), labels=labels, cil=cil, til=til, balanced=balanced_cil)
        del values, expert_val
    for task in TASKS:
        _, class_ids = _seen(reference, task)
        experts_oof = folds.combined(("__experts__", task))
        expert_scores = (diagnostics.macro_f1(experts_oof["labels"], experts_oof["til"], class_ids),
                         diagnostics.macro_f1(experts_oof["labels"], experts_oof["cil"], class_ids))
        for arm in layout.arms:
            if len(folds.parts[(arm.name, task)]) != len(MEMBERS):
                continue
            oof = folds.combined((arm.name, task))
            cil_f1, til_f1 = results.boundary("validation", arm.name, task, oof["labels"], class_ids, task_of_class,
                                              oof["cil"], oof["til"], oof["balanced"])
            results.ladder.append(_ladder_row("validation", arm.name, task, expert_scores, til_f1, cil_f1))
    store.finish([arm.name for arm in layout.arms])


def _ladder_row(split, arm, task, expert_scores, merged_til, merged_cil):
    expert_til, expert_cil = expert_scores
    return {"split": split, "arm": arm, "task": task,
            "a_expert_til": expert_til, "b_merged_til": merged_til,
            "c_experts_cil": expert_cil, "d_merged_cil": merged_cil,
            "a_minus_b_weight_merge_loss": expert_til - merged_til,
            "a_minus_c_head_competition_loss": expert_til - expert_cil}


# --------------------------------------------------------------------------- CL runs


def _cl_head_keys(state: dict[str, torch.Tensor], class_count: int) -> tuple[str, str | None]:
    """The fixed head is the only 2-D weight with one row per global class."""

    candidates = [key for key, value in state.items()
                  if key.endswith("weight") and value.ndim == 2 and value.shape[0] == class_count]
    if len(candidates) != 1:
        raise ValueError(f"Cannot identify the fixed head among {candidates}.")
    weight = candidates[0]
    bias = weight[: -len("weight")] + "bias"
    return weight, bias if bias in state else None


def _cl_best_model(member_root: Path, task: int) -> Path:
    """The task's best_model.pt.

    fold_training writes a task into attempts/ only when task_<t>/ already
    exists from an interrupted run, so an attempt is the later, completed one.
    """

    attempts = sorted((member_root / "attempts").glob(f"task_{task}_*/best_model.pt"))
    if len(attempts) > 1:
        raise FileNotFoundError(f"Ambiguous best_model.pt for task {task} under {member_root}: {attempts}.")
    if attempts:
        return attempts[0]
    path = member_root / f"task_{task}" / "best_model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}.")
    return path


def run_cl(layout: Layout, results: Results, store: HeadLogitStore) -> None:
    arm = layout.arms[0].name
    configs = [_read_json(root / "run_config.json") for root in layout.member_roots]
    resolved = configs[0]["resolved"]
    for member, config in enumerate(configs):
        if config["resolved"]["validation_fold"] != member or config["resolved"]["method"] != arm:
            raise ValueError(f"Unexpected CL member configuration: member {member}.")
        if config["resolved"]["task_file_sha256"] != resolved["task_file_sha256"]:
            raise ValueError("CL members disagree on the task file.")
    task_of_class = {int(raw): int(task["task_id"]) for task in resolved["task_spec"]["tasks"]
                     for raw in task["classes"]}
    head_row = {int(raw): index for index, raw in enumerate(resolved["global_raw_class_order"])}
    store.task_of_class = task_of_class
    context = None
    if store.enabled:
        args = _arguments(configs[0])
        if any(_arguments(config).fold_assignments != args.fold_assignments for config in configs):
            raise ValueError("CL members disagree on the fold assignments.")
        context = prepare_development_fold_context(
            args.fold_assignments, args.fold_manifest,
            source_paths={"train": args.train, "validation": args.validation, "test": args.test},
        )
    for split in SPLITS:
        for task in TASKS:
            members = []
            for member, root in enumerate(layout.member_roots):
                artifact = load_member_prediction_artifact(root / "member_predictions" / f"task_{task}" / f"{split}.npz")
                state = _load_state(_cl_best_model(root, task))
                weight_key, bias_key = _cl_head_keys(state, len(head_row))
                class_ids = np.asarray(artifact.raw_class_ids, dtype=np.int64)
                rows = [head_row[int(raw)] for raw in class_ids]
                logits = np.asarray(artifact.logits, dtype=np.float64)
                probabilities = np.asarray(artifact.probabilities, dtype=np.float64)
                labels = np.asarray(artifact.labels, dtype=np.int64)
                results.check("logits_vs_saved_probability", arm, member, task, split,
                              float(np.abs(_softmax(logits) - probabilities).max()), PROBABILITY_TOLERANCE)
                norms = head_row_norms(state, weight_key, rows)
                biases = head_row_biases(state, bias_key, rows)
                results.head_rows(split, arm, member, task, logits, labels, class_ids, task_of_class, norms, biases)
                if task == FINAL_TASK and store.enabled:
                    store.save(arm, member, split, logits=logits, labels=labels, sample_ids=artifact.sample_ids,
                               class_ids=class_ids, norms=norms, biases=biases,
                               counts=_train_class_counts(context, member, class_ids))
                members.append({"labels": labels, "ids": np.asarray(artifact.sample_ids), "class_ids": class_ids,
                                "probabilities": probabilities,
                                "balanced": _balanced_probabilities(logits, norms, class_ids, task_of_class)})
            class_ids = members[0]["class_ids"]
            if any(not np.array_equal(m["class_ids"], class_ids) for m in members):
                raise ValueError(f"CL members disagree on seen classes at task {task}.")
            if split == "test":
                if any(not (np.array_equal(m["ids"], members[0]["ids"])
                            and np.array_equal(m["labels"], members[0]["labels"])) for m in members):
                    raise ValueError(f"CL test predictions are not aligned at task {task}.")
                labels = members[0]["labels"]
                cil, til = _predict(np.mean([m["probabilities"] for m in members], axis=0),
                                    labels, class_ids, task_of_class)
                balanced = diagnostics.cil_predictions(np.mean([m["balanced"] for m in members], axis=0), class_ids)
            else:
                ids = np.concatenate([m["ids"] for m in members])
                if len(np.unique(ids)) != len(ids):
                    raise ValueError("CL validation folds overlap between members.")
                labels = np.concatenate([m["labels"] for m in members])
                parts = [_predict(m["probabilities"], m["labels"], class_ids, task_of_class) for m in members]
                cil = np.concatenate([part[0] for part in parts])
                til = np.concatenate([part[1] for part in parts])
                balanced = np.concatenate([diagnostics.cil_predictions(m["balanced"], class_ids) for m in members])
            cil_f1, _ = results.boundary(split, arm, task, labels, class_ids, task_of_class, cil, til, balanced)
            packaged = layout.packaged.get((arm, task))
            if split == "test" and packaged is not None:
                results.check("cil_vs_packaged_macro_f1", arm, None, task, "test", abs(cil_f1 - packaged), 1e-9)
        _log(f"{split}: done")
    store.finish([arm])


# --------------------------------------------------------------------------- feature export


def forward_features(env: MemberEnv, state: dict[str, torch.Tensor], values: np.ndarray, device: str):
    """Penultimate features (the fixed head's input) and raw logits [N, all classes]."""

    env.model.load_state_dict(state, strict=True)
    env.model.eval()
    captured = []
    hook = env.model.classifier_head.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
    loader = DataLoader(engine.build_tensor_dataset(values, np.zeros(len(values), dtype=np.int64)),
                        batch_size=env.batch_size, shuffle=False, drop_last=False)
    features, logits = [], []
    try:
        with torch.no_grad():
            for batch, _ in loader:
                captured.clear()
                logits.append(env.model(batch.to(device)).float().cpu().numpy())
                if len(captured) != 1:
                    raise RuntimeError("The fixed head must be called exactly once per forward pass.")
                features.append(captured[0].float().cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(features), np.concatenate(logits)


def _reference_logits(layout: Layout, member_root: Path, split: str):
    """The run's own saved final-task output: (kind, sample ids, values) or None."""

    if layout.kind == "cl" and split in SPLITS:
        artifact = load_member_prediction_artifact(
            member_root / "member_predictions" / f"task_{FINAL_TASK}" / f"{split}.npz")
        return "logits", np.asarray(artifact.sample_ids), np.asarray(artifact.logits, dtype=np.float64)
    path = member_root / "merged" / f"task_{FINAL_TASK}" / "test_predictions.npz"
    if layout.kind == "merging" and split == "test" and path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            return ("probabilities", np.asarray(saved["sample_id"]),
                    np.asarray(saved["probabilities"], dtype=np.float64))
    return None


def export_features(layout: Layout, device: str, directory: Path, results: Results) -> None:
    """Write final-model features of train/validation/test for every member (float16)."""

    files, task_of_class, dims = [], None, set()
    for arm in layout.arms:
        for member, member_root in enumerate(arm.member_roots):
            env = prepare_member(_read_json(member_root / "run_config.json"), device)
            task_of_class = env.task_of_class
            rows, class_ids = _seen(env, FINAL_TASK)
            state = _load_state(_cl_best_model(member_root, FINAL_TASK) if layout.kind == "cl"
                                else member_root / "merged" / f"task_{FINAL_TASK}" / "model.pt")
            weight = state[env.head_weight_key].float().numpy()[rows]
            bias = (state[env.head_bias_key].float().numpy()[rows] if env.head_bias_key in state
                    else np.zeros(len(rows), dtype=np.float32))
            for split in FEATURE_SPLITS:
                _log(f"features: {arm.name} member {member} {split}")
                values, labels, ids = load_arrays(env, split)
                keep = np.isin(labels, class_ids)
                features, logits = forward_features(env, state, values[keep], device)
                labels, ids, logits = labels[keep], ids[keep], logits[:, rows]
                del values
                rebuilt = features.astype(np.float64) @ weight.T.astype(np.float64) + bias
                results.check("features_vs_forward_logits", arm.name, member, FINAL_TASK, split,
                              float(np.abs(rebuilt - logits).max()), FEATURE_LOGIT_TOLERANCE)
                reference = _reference_logits(layout, member_root, split)
                if reference is not None:
                    kind, reference_ids, saved = reference
                    position = {sample: index for index, sample in enumerate(ids.tolist())}
                    if len(reference_ids) != len(ids) or any(s not in position for s in reference_ids.tolist()):
                        raise ValueError(f"{arm.name} member {member} {split}: exported samples differ from the run.")
                    order = np.asarray([position[s] for s in reference_ids.tolist()])
                    mine = logits[order] if kind == "logits" else _softmax(logits[order])
                    tolerance = FEATURE_LOGIT_TOLERANCE if kind == "logits" else PROBABILITY_TOLERANCE
                    results.check(f"features_vs_saved_{kind}", arm.name, member, FINAL_TASK, split,
                                  float(np.abs(mine - saved).max()), tolerance)
                failed = [row for row in results.consistency
                          if row["check"].startswith("features_") and not row["ok"]]
                if failed:
                    raise ValueError(f"Feature export does not reproduce the run's outputs: {failed[-1]}")
                path = directory / arm.name / f"member_{member}_{split}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path, features=features.astype(np.float16), labels=labels.astype(np.int64),
                    sample_ids=ids.astype(np.str_), class_ids=class_ids,
                    head_weight=weight.astype(np.float32), head_bias=bias.astype(np.float32))
                files.append(path.relative_to(directory).as_posix())
                dims.add(int(features.shape[1]))
    (directory / "meta.json").write_text(json.dumps({
        "kind": "ddi_cil_features_v1", "layout": layout.kind, "task": FINAL_TASK,
        "arms": [arm.name for arm in layout.arms], "members": list(MEMBERS), "splits": list(FEATURE_SPLITS),
        "feature_dim": sorted(dims), "features_dtype": "float16", "files": sorted(files),
        "task_of_class": {str(raw): task for raw, task in sorted(task_of_class.items())},
        "note": ("Final model of each member. train = the member's own train folds, all 178 classes (an oracle "
                 "for CIL: earlier tasks' data is not available at task 7); validation = its held-out fold; "
                 "test is shared by the three members."),
    }, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- driver


def run(root: Path, out: Path, device: str, *, keep_logits: bool = False, keep_features: bool = False) -> Path:
    layout = detect_layout(root)
    if keep_features and layout.kind == "paired":
        raise ValueError("--keep-features supports CL and merging output roots.")
    if out.exists():
        raise FileExistsError(f"Diagnostics output already exists; never overwrite: {out}")
    out.mkdir(parents=True)
    results = Results()
    store = HeadLogitStore(out / HEAD_LOGITS_DIR if keep_logits else None, layout.kind)
    _log(f"layout={layout.kind} arms={[arm.name for arm in layout.arms]} keep_logits={keep_logits}")
    if layout.kind == "cl":
        run_cl(layout, results, store)
    else:
        run_merging(layout, engine.resolve_device(device), results, store)
    if keep_features:
        export_features(layout, engine.resolve_device(device), out / FEATURES_DIR, results)
    frames = {
        "cil_til_balanced.csv": pd.DataFrame(results.summary),
        "old_new_f1.csv": pd.DataFrame(results.old_new),
        "task_confusion.csv": pd.DataFrame(results.confusion),
        "merging_ladder.csv": pd.DataFrame(results.ladder),
        "task_head_norms.csv": pd.DataFrame(results.head),
        "task_vector_geometry.csv": pd.DataFrame(results.geometry),
        "consistency_check.csv": pd.DataFrame(results.consistency).astype({"member": "Int64"}),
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

    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _summary(root: Path, layout: Layout, frames: dict[str, pd.DataFrame]) -> str:
    final = TASKS[-1]
    summary = frames["cil_til_balanced.csv"]
    ladder = frames["merging_ladder.csv"]
    confusion = frames["task_confusion.csv"]
    consistency = frames["consistency_check.csv"]
    geometry = frames["task_vector_geometry.csv"]
    head = frames["task_head_norms.csv"]
    failed = int((~consistency["ok"].astype(bool)).sum()) if not consistency.empty else 0
    parts = [
        f"# Diagnostics: {root.name}\n",
        f"Layout: `{layout.kind}`. Task {final} = 178 classes. Test: mean of the three members' probabilities. "
        "Validation: the three held-out folds concatenated (out-of-fold); choose head fixes on validation only.\n",
        f"## Consistency\n\n{len(consistency)} checks, {failed} failed. Read failures before trusting anything below.\n",
    ]
    for split in SPLITS:
        parts.append(f"\n# Split: {split}\n")
        rows = summary[(summary.split == split) & (summary.task == final)] if not summary.empty else summary
        parts.append("## CIL / TIL / head-balanced Macro-F1 at the final task\n")
        parts.append(_markdown(rows.drop(columns=["split", "task"]) if not rows.empty else rows))
        if not ladder.empty:
            rows = ladder[(ladder.split == split) & (ladder.task == final)]
            parts.append("\n## Expert ladder at the final task\n\n"
                         "a expert+task ID, b merged+task ID, c experts without task ID (no merge), "
                         "d merged without task ID.\n\n")
            parts.append(_markdown(rows[["arm", "a_expert_til", "b_merged_til", "c_experts_cil", "d_merged_cil"]]))
        rows = confusion[(confusion.split == split) & (confusion.task == final)] if not confusion.empty else confusion
        if not rows.empty:
            shares = (rows.groupby(["arm", "predicted_task"])["count"].sum()
                      / rows.groupby("arm")["count"].sum()).unstack("predicted_task")
            shares.columns = [f"task_{int(column)}" for column in shares.columns]
            parts.append("\n## Share of samples predicted into each task (final task, CIL)\n\n")
            parts.append(_markdown(shares.reset_index()))
        rows = head[(head.split == split) & (head.boundary == final)] if not head.empty else head
        parts.append("\n## Head at the final task (mean over members)\n\n"
                     "own/rival: on samples of task t, mean max logit inside vs outside block t. own < rival means "
                     "task t loses its own samples; rival_task_0_share is how often the winning rival is task 0.\n\n")
        if rows.empty:
            parts.append("_(no final checkpoint)_\n")
        else:
            columns = ["mean_head_row_norm", "mean_head_bias", "own_max_logit", "rival_max_logit", "rival_task_0_share"]
            parts.append(_markdown(rows.groupby(["arm", "task"])[columns].mean().reset_index()))
    parts.append("\n## Task-vector geometry (all backbone parameters, mean over members)\n\n")
    if geometry.empty:
        parts.append("Not available for this run.\n")
    else:
        overall = geometry[geometry.layer == "all"]
        relative = overall[overall.metric == "relative_norm"].groupby("task_i")["value"].mean()
        cosine = overall[overall.metric == "cosine"]["value"]
        parts.append(_markdown(pd.DataFrame({"task": relative.index.astype(int), "relative_norm": relative.values})))
        if not cosine.empty:
            parts.append(f"\nPairwise cosine over members: mean {cosine.mean():.4f}, "
                         f"min {cosine.min():.4f}, max {cosine.max():.4f}.\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--keep-logits", action="store_true",
                        help=f"Also write final-task logits and head statistics to <out>/{HEAD_LOGITS_DIR}/.")
    parser.add_argument("--keep-features", action="store_true",
                        help=f"Also write final-model penultimate features to <out>/{FEATURES_DIR}/.")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    return run(root, args.out or root / "diagnostics", args.device, keep_logits=args.keep_logits,
               keep_features=args.keep_features)


if __name__ == "__main__":
    main(sys.argv[1:])
