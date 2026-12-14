"""RCM: Restart-from-merged + Covariance-weighted Merging (TDDI, two runs: head-to-tail + shuffled).

Main chain, per frozen-fold member (3 members, ensemble like every other run):

* expert ``E_t`` is fine-tuned from the merged model ``M_{t-1}`` (task 0 from the random
  initialization); the fixed-head rows of task ``t`` are trained, older rows stay untouched;
* every backbone ``nn.Linear`` (bias folded in by appending 1 to the input) is merged with

      W_t = W_{t-1} + (W_E - W_{t-1}) C_t (S + C_t + lambda I)^-1

  where ``C_t`` is the trace-normalized input Gram matrix of task ``t`` on ``E_t``
  (``tr C_t = d``), ``S`` is the sum of the old tasks' matrices (each recomputed on the merged
  ``M_k`` after its merge, then the task data are discarded) and
  ``lambda = 1e-3 tr(S + C_t) / d``.  Limits: ``S = 0`` -> plain fine-tuning; isotropic
  ``C`` -> running average 1/(t+1); disjoint input subspaces -> both tasks kept;
* other backbone tensors (LayerNorm) take the running average ``1/(t+1)``; the head is the
  expert's (its old rows equal ``M_{t-1}``'s).

Side branches, evaluated at every boundary from the same main-chain experts and never fed back:
``nomerge`` (``E_t``, plain sequential fine-tuning), ``avg`` (``M_{t-1} + (E_t - M_{t-1})/(t+1)``,
CoMA-style) and ``fisher`` (diagonal-Fisher weighting, CoFiMA-style).  H1 diagnostics per boundary:
relative distance ``|E_t - M_{t-1}| / |M_{t-1}|`` and the linear path ``M_{t-1} -> E_t``
(test Macro-F1 on seen classes, validation cross-entropy of task ``t``).

The final head of every branch is the same post-hoc tau-norm + logit adjustment as the 54-run
table (``src.eval.final_head``).  Use: ``bash scripts/run_rcm.sh {check|start|resume|status|follow}``.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
from pathlib import Path
import sys
import uuid
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.training import full_table as table  # noqa: E402
from src.training.shuffled_comparison import (  # noqa: E402
    atomic_text, file_hash, read_json, remove_owned_directory, run_process, write_json,
)

PROTOCOLS = ("head_to_tail", "shuffled")
BRANCHES = ("rcm", "nomerge", "avg", "fisher")
BRANCH_LABELS = {"rcm": "RCM (covariance, main chain)", "nomerge": "No merge (E_t, sequential FT)",
                 "avg": "Running average 1/(t+1) (CoMA-style)", "fisher": "Diagonal Fisher (CoFiMA-style)"}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
LAMBDA_REL = 1e-3
FISHER_BATCH = 64
FISHER_MAX_BATCHES = 256
COV_BATCH = 1024
FINAL_TASK = 7
TASKS = 8
DEFAULT_ROOT = PROJECT_ROOT / "outputs/rcm_tddi_seed0"
RAW_CHECK_TOLERANCE = 1e-2
# TDDI, new head, from the 54-run table (outputs/full_table_newhead_seed0): reference bars only.
REFERENCE = {
    "head_to_tail": {"OPCM": 0.590216, "MagMax": 0.521785, "TIES": 0.540206, "ER": 0.500563},
    "shuffled": {"OPCM": 0.043281, "MagMax": 0.243413, "TIES": 0.048721, "ER": 0.492372},
}
_TRAINING_METHOD = "task_arithmetic"   # only used to build the template recipe / member arguments


def _log(message):
    print(f"[RCM] {message}", flush=True)


# --------------------------------------------------------------------------- merge math


def linear_layer_names(model):
    """Backbone ``nn.Linear`` modules (the classifier head excluded)."""

    head = model.classifier_head
    names = [name for name, module in model.named_modules()
             if isinstance(module, torch.nn.Linear) and module is not head]
    for name in names:
        if dict(model.named_modules())[name].bias is None:
            raise ValueError(f"RCM folds the bias into the input; {name} has no bias.")
    return names


def head_keys(model):
    head = model.classifier_head
    prefix = next(name for name, module in model.named_modules() if module is head)
    return {f"{prefix}.weight", *((f"{prefix}.bias",) if head.bias is not None else ())}


@torch.no_grad()
def input_covariances(model, values, names, *, device, batch_size=COV_BATCH):
    """Trace-normalized Gram matrix ``d X~^T X~ / tr(X~^T X~)`` of each layer's input, ``X~ = [X, 1]``.

    Eval mode (no dropout).  Returned in float64 on the CPU.
    """

    modules = dict(model.named_modules())
    sums = {}

    def hook(name):
        def accumulate(module, inputs):
            x = inputs[0].detach().float()
            x = torch.cat([x, torch.ones(len(x), 1, device=x.device, dtype=x.dtype)], dim=1)
            gram = (x.T @ x).double()
            if name in sums:
                sums[name].add_(gram)
            else:
                sums[name] = gram
        return accumulate

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    model.eval()
    try:
        for start in range(0, len(values), batch_size):
            model(torch.as_tensor(values[start:start + batch_size], dtype=torch.float32, device=device))
    finally:
        for handle in handles:
            handle.remove()
    return {name: (gram * (gram.shape[0] / torch.trace(gram))).cpu() for name, gram in sums.items()}


def covariance_merge(old, expert, c_new, s_old=None, *, lambda_rel=LAMBDA_REL, device="cpu"):
    """``old + (expert - old) C (S + C + lambda I)^-1`` for augmented weights ``[W, b]`` (out x d).

    Returns the merged weights (float32, CPU) and ``|kept update| / |expert update|``.
    """

    old64 = old.to(device=device, dtype=torch.float64)
    delta = expert.to(device=device, dtype=torch.float64) - old64
    c = c_new.to(device=device, dtype=torch.float64)
    a = c.clone() if s_old is None else c + s_old.to(device=device, dtype=torch.float64)
    d = a.shape[0]
    a.diagonal().add_(lambda_rel * float(torch.trace(a)) / d)
    projected = torch.linalg.solve(a, c @ delta.T).T          # delta C A^-1 (A, C symmetric)
    denominator = float(torch.linalg.vector_norm(delta))
    ratio = float(torch.linalg.vector_norm(projected)) / denominator if denominator > 0 else 0.0
    return (old64 + projected).float().cpu(), ratio


def rcm_merge(previous, expert, c_new, s_old, *, linear_names, heads, task_id, device, lambda_rel=LAMBDA_REL):
    merged, retained, done = {}, {}, set()
    for name in linear_names:
        w, b = f"{name}.weight", f"{name}.bias"
        old = torch.cat([previous[w], previous[b][:, None]], dim=1)
        new = torch.cat([expert[w], expert[b][:, None]], dim=1)
        result, retained[name] = covariance_merge(old, new, c_new[name], None if s_old is None else s_old[name],
                                                  lambda_rel=lambda_rel, device=device)
        merged[w], merged[b] = result[:, :-1].contiguous(), result[:, -1].contiguous()
        done |= {w, b}
    for key, value in expert.items():
        if key in done:
            continue
        if key in heads or not value.is_floating_point():
            merged[key] = value.clone()
        else:
            merged[key] = previous[key] + (value - previous[key]) / (task_id + 1)
    return merged, retained


def average_merge(previous, expert, *, heads, task_id):
    return {key: value.clone() if key in heads or not value.is_floating_point()
            else previous[key] + (value - previous[key]) / (task_id + 1) for key, value in expert.items()}


def fisher_merge(previous, expert, fisher_old, fisher_new, *, heads, eps=1e-8):
    """Elementwise ``old + F_new / (F_old + F_new) (expert - old)``; head rows from the expert."""

    merged = {}
    for key, value in expert.items():
        if key in heads or key not in fisher_new:
            merged[key] = value.clone()
        else:
            weight = fisher_new[key] / (fisher_old[key] + fisher_new[key] + eps)
            merged[key] = previous[key] + weight * (value - previous[key])
    return merged


def interpolate(previous, expert, alpha, *, heads):
    return {key: value.clone() if key in heads or not value.is_floating_point()
            else previous[key] + alpha * (value - previous[key]) for key, value in expert.items()}


def relative_distance(previous, expert, keys):
    difference = sum(float(torch.sum((expert[k].double() - previous[k].double()) ** 2)) for k in keys)
    base = sum(float(torch.sum(previous[k].double() ** 2)) for k in keys)
    return math.sqrt(difference / base) if base > 0 else float("nan")


def _targets(labels, rows, global_map):
    position = {row: index for index, row in enumerate(rows)}
    return torch.as_tensor([position[global_map[int(label)]] for label in labels], dtype=torch.long)


def diagonal_fisher(model, values, labels, *, rows, global_map, keys, device, seed,
                    batch_size=FISHER_BATCH, max_batches=FISHER_MAX_BATCHES):
    """Empirical diagonal Fisher (mini-batch squared gradients, eval mode), normalized to mean 1."""

    generator = np.random.default_rng(seed)
    order = generator.permutation(len(labels))[: batch_size * max_batches]
    targets = _targets(labels, rows, global_map)
    parameters = dict(model.named_parameters())
    fisher = {key: torch.zeros_like(parameters[key], device="cpu") for key in keys}
    model.eval()
    batches = 0
    for start in range(0, len(order), batch_size):
        index = np.sort(order[start:start + batch_size])
        model.zero_grad(set_to_none=True)
        logits = model(torch.as_tensor(values[index], dtype=torch.float32, device=device))[:, rows]
        F.cross_entropy(logits, targets[index].to(device)).backward()
        for key in keys:
            fisher[key] += parameters[key].grad.detach().cpu() ** 2
        batches += 1
    model.zero_grad(set_to_none=True)
    total = sum(float(value.sum()) for value in fisher.values())
    count = sum(value.numel() for value in fisher.values())
    scale = count / total if total > 0 else 1.0
    return {key: value * scale for key, value in fisher.items()}


@torch.no_grad()
def validation_cross_entropy(model, values, labels, *, rows, global_map, device, batch_size):
    targets = _targets(labels, rows, global_map)
    model.eval()
    total = 0.0
    for start in range(0, len(values), batch_size):
        logits = model(torch.as_tensor(values[start:start + batch_size], dtype=torch.float32, device=device))[:, rows]
        total += float(F.cross_entropy(logits, targets[start:start + batch_size].to(device), reduction="sum"))
    return total / len(values)


# --------------------------------------------------------------------------- one member


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_member(args, *, engine, output):
    """Main chain + side branches of one member; resumable at every task boundary."""

    from src.data.class_mapping import build_global_class_map
    from src.data.ddi_dataset import load_feature_columns, prepare_development_fold_context
    from src.data.fold_preprocessing import load_fold_preprocessing
    from src.data.stratified_folds import fold_file_sha256
    from src.training import model_merging_training as merging
    from src.training.fold_training import validate_fold_task_spec
    from src.training.merging_resume import ResumableExpertTrainer
    from src.training.replay_checkpoint import capture_rng_state, restore_rng_state
    from src.utils.seed import resolve_seed_configuration, set_configured_seeds

    member = int(args.member_id)
    chain = Path(output) / "chain" / f"member_{member}"
    chain.mkdir(parents=True, exist_ok=True)
    device = engine.resolve_device(args.device)
    columns = load_feature_columns(args.feature_cols)
    context = prepare_development_fold_context(
        args.fold_assignments, args.fold_manifest,
        source_paths={"train": args.train, "validation": args.validation, "test": args.test})
    task_spec = engine.load_task_spec(args.task_file)
    tasks = validate_fold_task_spec(task_spec, context)
    if len(tasks) != TASKS:
        raise ValueError(f"RCM expects {TASKS} tasks, got {len(tasks)}.")
    global_map = build_global_class_map(raw for task in tasks for raw in task["classes"])
    prep_hash = fold_file_sha256(args.fold_preprocessing)
    prep = load_fold_preprocessing(
        args.fold_preprocessing, context=context, task_file=args.task_file, feature_columns=columns,
        member_id=member, validation_fold=member, policy=args.preprocessing_policy,
        experiment_seed=args.seed, expected_sha256=prep_hash)
    source = getattr(args, "source_shard_cache_root", None)
    source_root = Path(source).resolve() if source is not None and Path(source).is_dir() else None
    rows_by_task = {int(task["task_id"]): [global_map[c] for c in task["classes"]] for task in tasks}
    for branch in BRANCHES:
        write_json(Path(output) / branch / f"member_{member}" / "run_config.json", {
            "method": branch, "member_id": member, "protocol": task_spec["protocol"],
            "method_policy": "rcm_restart_from_merged_covariance_v1" if branch == "rcm"
            else f"rcm_side_branch_{branch}_eval_only_v1",
            "task_layout": [len(task["classes"]) for task in tasks],
            "head_policy": "task_owned_fixed_head_rows_v1", "lambda_rel": LAMBDA_REL,
            "experiment_seed": args.seed, "fold_seed": args.fold_seed,
            "preprocessing_policy": args.preprocessing_policy, "preprocessing_sha256": prep_hash,
            "task_file_sha256": fold_file_sha256(args.task_file)})

    def build(active_rows):
        return engine.expand_model_for_seen_classes(
            None, None, global_map, variant=args.variant, input_dim=len(columns), dropout=args.dropout,
            activation=args.activation, norm=args.norm, method=None, active_class_indices=active_rows).to(device)

    probe = build(list(range(len(global_map))))
    names, heads = linear_layer_names(probe), head_keys(probe)
    backbone = [key for key, _ in probe.named_parameters() if key not in heads]
    del probe

    state_path = chain / "state.pt"
    diagnostics_path = chain / "diagnostics.json"
    if state_path.is_file():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        start, merged, s_old, f_old = saved["boundary"] + 1, saved["merged"], saved["S"], saved["F_old"]
        restore_rng_state(saved["rng"])
        diagnostics = read_json(diagnostics_path)
        _log(f"member={member} resume after boundary={saved['boundary']}")
    else:
        set_configured_seeds(resolve_seed_configuration(args.seed, member))
        start, merged, s_old, f_old, diagnostics = 0, None, None, None, {"boundaries": []}
    trainer = ResumableExpertTrainer(merging._train_expert, chain)
    (chain / "experts").mkdir(exist_ok=True)

    args._merging_task_id = 0
    test_values, test_labels, test_metadata = merging._load_task_arrays(
        args, context=context, prep=prep, columns=columns, task_classes=list(global_map), role="test")
    sample_ids = np.asarray(test_metadata["sample_id"])

    def evaluate(model, state, seen_rows):
        wanted = set(seen_rows)
        seen_raw = [raw for raw, row in global_map.items() if row in wanted]
        keep = np.isin(test_labels, np.asarray(seen_raw, dtype=np.int64))
        model.load_state_dict(state, strict=True)
        metric, outputs = merging._evaluate(
            engine, model, test_values[keep], test_labels[keep], global_map=global_map,
            active_rows=sorted(seen_rows), device=device, batch_size=args.evaluation_batch_size)
        return metric, outputs, keep

    for t in range(start, TASKS):
        task = tasks[t]
        owned = rows_by_task[t]
        seen = [row for k in range(t + 1) for row in rows_by_task[k]]
        args._merging_task_id = t
        train_values, train_labels, _ = merging._load_task_arrays(
            args, context=context, prep=prep, columns=columns, task_classes=task["classes"], role="train",
            source_shard_root=source_root)
        validation_values, validation_labels, _ = merging._load_task_arrays(
            args, context=context, prep=prep, columns=columns, task_classes=task["classes"], role="validation",
            source_shard_root=source_root)
        _, expert, epochs = trainer(
            args, task_id=t, engine=engine, initial_state=merged,
            train_values=train_values, train_labels=train_labels,
            validation_values=validation_values, validation_labels=validation_labels,
            global_map=global_map, owned_rows=owned, device=device)
        expert = {key: value.detach().cpu() for key, value in expert.items()}
        trainer.save({"model_state": expert, "task_id": t, "owned_rows": owned}, chain / "experts" / f"task_{t}.pt")
        model = build(sorted(seen))
        record = {"task_id": t, "expert_epochs": len(epochs),
                  "expert_best_val_macro_f1": max(row["val_macro_f1"] for row in epochs) if epochs else None}
        if t == 0:
            states = {branch: expert for branch in BRANCHES}
        else:
            record["relative_distance"] = relative_distance(merged, expert, backbone)
            path = []
            for alpha in ALPHAS:
                point = interpolate(merged, expert, alpha, heads=heads)
                metric, _, _ = evaluate(model, point, seen)
                path.append({"alpha": alpha, "test_macro_f1_seen": float(metric["macro_f1"]),
                             "validation_ce_task": validation_cross_entropy(
                                 model, validation_values, validation_labels, rows=owned, global_map=global_map,
                                 device=device, batch_size=args.evaluation_batch_size)})
            record["interpolation"] = path
            model.load_state_dict(expert, strict=True)
            c_new = input_covariances(model, train_values, names, device=device)
            rcm_state, retained = rcm_merge(merged, expert, c_new, s_old, linear_names=names, heads=heads,
                                            task_id=t, device=device)
            del c_new
            record["retained_update_ratio"] = retained
            f_new = diagonal_fisher(model, train_values, train_labels, rows=owned, global_map=global_map,
                                    keys=backbone, device=device, seed=int(args.seed) * 1000 + member * 10 + t)
            states = {"rcm": rcm_state, "nomerge": expert,
                      "avg": average_merge(merged, expert, heads=heads, task_id=t),
                      "fisher": fisher_merge(merged, expert, f_old, f_new, heads=heads)}
            del f_new
        record["test_macro_f1"] = {}
        for branch in BRANCHES:
            metric, outputs, keep = evaluate(model, states[branch], seen)
            record["test_macro_f1"][branch] = float(metric["macro_f1"])
            directory = Path(output) / branch / f"member_{member}" / "merged" / f"task_{t}"
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / "test_predictions.npz", sample_id=sample_ids[keep],
                                labels=outputs.labels, predictions=outputs.predictions,
                                probabilities=outputs.probabilities, class_ids=outputs.class_ids)
            if t == FINAL_TASK:
                _atomic_torch_save({"model_state": states[branch], "task_id": t}, directory / "model.pt")
        merged = states["rcm"]
        # The merged model's own statistics of task t become the "old" memory; task data are dropped.
        model.load_state_dict(merged, strict=True)
        c_merged = input_covariances(model, train_values, names, device=device)
        s_old = c_merged if s_old is None else {name: s_old[name] + c_merged[name] for name in names}
        f_merged = diagonal_fisher(model, train_values, train_labels, rows=owned, global_map=global_map,
                                   keys=backbone, device=device, seed=int(args.seed) * 1000 + member * 10 + t + 500)
        f_old = f_merged if f_old is None else {key: f_old[key] + f_merged[key] for key in backbone}
        del model, train_values, validation_values, c_merged, f_merged
        diagnostics["boundaries"] = [row for row in diagnostics["boundaries"] if row["task_id"] != t] + [record]
        write_json(diagnostics_path, diagnostics)
        _atomic_torch_save({"boundary": t, "merged": merged, "S": s_old, "F_old": f_old,
                            "rng": capture_rng_state()}, state_path)
        for old_expert in (chain / "experts").glob("task_*.pt"):
            old_expert.unlink()
        _log(f"member={member} boundary={t} " + " ".join(
            f"{branch}={value:.4f}" for branch, value in record["test_macro_f1"].items())
             + (f" rel_dist={record['relative_distance']:.4f}" if t else ""))
    state_path.unlink(missing_ok=True)
    write_json(chain / "done.json", {"member_id": member, "final_task": FINAL_TASK})
    _log(f"member={member} complete")


# --------------------------------------------------------------------------- one protocol (subprocess)


def member_arguments(engine, config, member, source_root):
    args = table._merging_member_args(engine, config, _TRAINING_METHOD, member, source_root)
    args.method = "rcm"
    return args


def run_protocol(root, protocol):
    from src.eval import final_head
    from src.training import train_cil as engine
    from src.training.fold_ensemble3_full import load_full_config
    from src.training.model_merging_ensemble import build_ensemble

    table.configure_environment(protocol)
    home = Path(root) / "work" / protocol
    output = home / "output"
    recipe = table.table_recipe(protocol, "tddi", _TRAINING_METHOD, output)
    recipe_path = home / "recipe.json"
    if recipe_path.exists() and read_json(recipe_path) != recipe:
        raise ValueError("Saved RCM recipe differs from the requested run.")
    write_json(recipe_path, recipe)
    config = load_full_config(recipe_path, overrides=table.config_overrides(_TRAINING_METHOD, output))
    source = table.asset_paths(protocol)["source"]
    member_args = []
    for member in range(3):
        args = member_arguments(engine, config, member, source)
        member_args.append(args)
        if (output / "chain" / f"member_{member}" / "done.json").is_file():
            _log(f"{protocol} member={member} already complete")
            continue
        run_member(args, engine=engine, output=output)
    device = engine.resolve_device(member_args[0].device)
    branches = {}
    for branch in BRANCHES:
        build_ensemble(output / branch, method=branch)
        summary = read_json(output / branch / "ensemble_summary.json")
        if summary["final_task"] != FINAL_TASK or summary["members"] != [0, 1, 2]:
            raise ValueError(f"Incomplete {branch} ensemble.")
        raw = float(summary["final_macro_f1"])
        with (output / branch / "ensemble_metrics.csv").open(encoding="utf-8") as handle:
            per_task = [float(row["macro_f1"]) for row in csv.DictReader(handle)]
        fixed = final_head.select(final_head.merging_source(output / branch, member_args, device,
                                                            name=f"{protocol}_{branch}"))
        difference = abs(fixed["raw_test_macro_f1"] - raw)
        if difference > RAW_CHECK_TOLERANCE:
            raise ValueError(f"{branch}: recomputed raw head {fixed['raw_test_macro_f1']:.6f} != run {raw:.6f}.")
        branches[branch] = {**fixed, "raw_test_macro_f1": raw, "raw_check_abs_difference": difference,
                            "ensemble_macro_f1_by_task": per_task}
        _log(f"{protocol} {branch}: head={fixed['head_test_macro_f1']:.6f} raw={raw:.6f}")
    diagnostics = {m: read_json(output / "chain" / f"member_{m}" / "diagnostics.json")["boundaries"] for m in range(3)}
    write_json(home / "result.json", {"protocol": protocol, "task_id": FINAL_TASK, "branches": branches,
                                      "diagnostics": {str(m): rows for m, rows in diagnostics.items()}})


# --------------------------------------------------------------------------- assets


def prepare_protocol(root, protocol):
    """Build missing TDDI assets of one protocol (source shards + task-0 preprocessing) and validate them."""

    from src.data.ddi_dataset import load_feature_columns, prepare_development_fold_context
    from src.data.fold_preprocessing import load_fold_preprocessing, prepare_fold_preprocessing, save_fold_preprocessing
    from src.data.source_shard_cache import build_source_shard_cache, validate_source_shard_cache
    from src.data.task_protocols import validate_full_task_spec

    inputs, paths, tasks = table.input_paths(), table.asset_paths(protocol), table.task_file(protocol)
    _log(f"prepare {protocol}: validating source files and folds")
    context = prepare_development_fold_context(
        inputs["fold_assignments"], inputs["fold_manifest"],
        source_paths={key: inputs[key] for key in ("train", "validation", "test")}, expected_metadata={"fold_seed": 42})
    columns = load_feature_columns(inputs["feature_cols"])
    spec = read_json(tasks)
    validate_full_task_spec(spec)
    if spec["protocol"] != protocol:
        raise ValueError(f"{tasks} is not the {protocol} protocol.")
    staging_parent = PROJECT_ROOT / "study_assets/.rcm_prepare"
    staging_parent.mkdir(parents=True, exist_ok=True)
    if not (paths["source"] / "manifest.json").is_file():
        _log(f"prepare {protocol}: building source shards")
        staging = staging_parent / f"{protocol}_source"
        remove_owned_directory(staging, staging_parent)
        build_source_shard_cache(
            root=staging, assignments=inputs["fold_assignments"], fold_manifest=inputs["fold_manifest"],
            train=inputs["train"], validation=inputs["validation"], test=inputs["test"],
            task_file=tasks, feature_columns=columns)
        staging.rename(paths["source"])
    validate_source_shard_cache(
        paths["source"], task_file=tasks, feature_columns=columns,
        fold_manifest_sha256=context.manifest_sha256, assignment_sha256=context.manifest["assignment_sha256"],
        source_paths={key: inputs[key] for key in ("train", "validation")})
    for member in range(3):
        destination = paths["tddi"] / f"member_{member}"
        if not (destination / "fold_preprocessing.json").is_file():
            _log(f"prepare {protocol}: TDDI preprocessing member={member}")
            staging = staging_parent / f"{paths['tddi'].name}_{member}"
            remove_owned_directory(staging, staging_parent)
            save_fold_preprocessing(prepare_fold_preprocessing(
                context, task_file=tasks, feature_columns=columns, member_id=member, validation_fold=member,
                policy="task0_standard_frozen", experiment_seed=0), staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            staging.rename(destination)
        load_fold_preprocessing(
            destination / "fold_preprocessing.json", context=context, task_file=tasks, feature_columns=columns,
            member_id=member, validation_fold=member, policy="task0_standard_frozen", experiment_seed=0)
    signature = {"task_file": file_hash(tasks), "fold_manifest": context.manifest_sha256,
                 "source": file_hash(paths["source"] / "manifest.json"),
                 "preprocessing": [file_hash(paths["tddi"] / f"member_{m}/fold_preprocessing.json") for m in range(3)]}
    signature_path = Path(root) / f"assets_{protocol}.json"
    if signature_path.exists() and read_json(signature_path) != signature:
        raise ValueError(f"Prepared {protocol} data/cache signature differs from this run.")
    write_json(signature_path, signature)
    _log(f"prepare {protocol}: assets ready")


# --------------------------------------------------------------------------- results


RESULT_FIELDS = ("protocol", "branch", "head_test_macro_f1", "raw_test_macro_f1", "tau_norm", "tau_la",
                 "head_validation_macro_f1", "raw_validation_macro_f1", "head_test_new_task_f1",
                 "head_test_old_tasks_f1", "raw_check_abs_difference")
BOUNDARY_FIELDS = ("protocol", "branch", "task_id", "ensemble_raw_macro_f1", "member_mean_raw_macro_f1")
H1_FIELDS = ("protocol", "member", "task_id", "relative_distance",
             *(f"path_test_f1_a{a}" for a in ALPHAS), *(f"path_val_ce_a{a}" for a in ALPHAS),
             "retained_layer_first", "retained_layer_last")


def _csv(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def render_results(root, state):
    root = Path(root)
    results, boundaries, h1 = [], [], []
    for protocol in PROTOCOLS:
        result = state["results"].get(protocol)
        if result is None:
            continue
        diagnostics = result["diagnostics"]
        for branch in BRANCHES:
            row = result["branches"][branch]
            results.append({"protocol": protocol, "branch": branch, **row})
            for task_id, value in enumerate(row["ensemble_macro_f1_by_task"]):
                members = [next(r for r in diagnostics[str(m)] if r["task_id"] == task_id)["test_macro_f1"][branch]
                           for m in range(3)]
                boundaries.append({"protocol": protocol, "branch": branch, "task_id": task_id,
                                   "ensemble_raw_macro_f1": value, "member_mean_raw_macro_f1": float(np.mean(members))})
        for member in range(3):
            for record in diagnostics[str(member)]:
                if record["task_id"] == 0:
                    continue
                retained = list(record["retained_update_ratio"].values())
                h1.append({"protocol": protocol, "member": member, "task_id": record["task_id"],
                           "relative_distance": record["relative_distance"],
                           **{f"path_test_f1_a{p['alpha']}": p["test_macro_f1_seen"] for p in record["interpolation"]},
                           **{f"path_val_ce_a{p['alpha']}": p["validation_ce_task"] for p in record["interpolation"]},
                           "retained_layer_first": retained[0], "retained_layer_last": retained[-1]})
    atomic_text(root / "rcm_results.csv", _csv(results, RESULT_FIELDS))
    atomic_text(root / "rcm_boundaries.csv", _csv(boundaries, BOUNDARY_FIELDS))
    atomic_text(root / "rcm_h1.csv", _csv(h1, H1_FIELDS))

    def cell(protocol, branch, field="head_test_macro_f1"):
        result = state["results"].get(protocol)
        return "—" if result is None else f"{result['branches'][branch][field]:.6f}"

    lines = [
        "# RCM — TDDI, 3-member ensemble, final test Macro-F1 at task 7 (178 classes)", "",
        f"Progress: {len(state['results'])}/{len(PROTOCOLS)} protocols. New head = tau-norm + logit adjustment "
        "chosen on validation (out-of-fold), test reported once — same as the 54-run table. Side branches use "
        "the main chain's experts and are evaluated only (never fed back).", "",
        "| Branch | Head-to-Tail (new head) | Shuffled (new head) | Head-to-Tail raw | Shuffled raw |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for branch in BRANCHES:
        lines.append(f"| {BRANCH_LABELS[branch]} | {cell('head_to_tail', branch)} | {cell('shuffled', branch)} | "
                     f"{cell('head_to_tail', branch, 'raw_test_macro_f1')} | {cell('shuffled', branch, 'raw_test_macro_f1')} |")
    for name in REFERENCE["head_to_tail"]:
        lines.append(f"| reference: {name} (54-run table) | {REFERENCE['head_to_tail'][name]:.6f} | "
                     f"{REFERENCE['shuffled'][name]:.6f} | | |")
    lines += ["", "Goal: RCM > OPCM on head-to-tail (0.590) and RCM >= MagMax on shuffled (0.243).", "",
              "Per-boundary ensemble raw Macro-F1: rcm_boundaries.csv. H1 (distance E_t vs M_{t-1}, linear path "
              "test Macro-F1 / task validation CE at alpha 0..1, kept share of the expert update per layer): rcm_h1.csv."]
    atomic_text(root / "RCM_RESULTS.md", "\n".join(lines) + "\n")
    archive = root / "rcm_review.zip"
    temporary = archive.with_name(f".{archive.name}.{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name in ("RCM_RESULTS.md", "rcm_results.csv", "rcm_boundaries.csv", "rcm_h1.csv", "state.json"):
                if (root / name).is_file():
                    zipped.write(root / name, name)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)


def plan():
    return {"kind": "rcm_tddi_two_runs_v1", "protocols": list(PROTOCOLS), "branches": list(BRANCHES),
            "alphas": list(ALPHAS), "lambda_rel": LAMBDA_REL, "seed": 0, "fold_seed": 42,
            "head": "tau_norm+logit_adjust_validation_oof_grid_0_2_step_0.1",
            "task_file_sha256": {p: file_hash(table.task_file(p)) for p in PROTOCOLS},
            "template_sha256": file_hash(table.template_path("tddi", _TRAINING_METHOD))}


def execute_protocol(root, protocol):
    home = Path(root) / "work" / protocol
    if not (home / "result.json").exists():
        run_process([sys.executable, str(Path(__file__).resolve()), "_protocol", "--root", str(root),
                     "--protocol", protocol], home / "monitor/main.log")
    result = read_json(home / "result.json")
    if result.get("protocol") != protocol or result.get("task_id") != FINAL_TASK:
        raise ValueError("RCM result identity mismatch.")
    return result


def run_batch(root, *, execute=None, prepare=None):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    execute = execute_protocol if execute is None else execute
    prepare = (lambda root, protocol: prepare_protocol(root, protocol)) if prepare is None else prepare
    state_path = root / "state.json"
    expected = plan()
    state = read_json(state_path) if state_path.exists() else {"plan": expected, "results": {}}
    if state["plan"] != expected:
        raise ValueError("RCM plan differs from saved progress.")
    state.update(status="running", current=None, error=None)
    write_json(state_path, state)
    try:
        for protocol in PROTOCOLS:
            home = root / "work" / protocol
            if protocol not in state["results"]:
                prepare(root, protocol)
                state.update(current=protocol)
                write_json(state_path, state)
                _log(f"[RUN] {protocol}; log={home / 'monitor/main.log'}")
                result = execute(root, protocol)
                for branch in BRANCHES:
                    table.check_result(result["branches"][branch], f"{protocol}_{branch}")
                state["results"][protocol] = result
                write_json(state_path, state)
            render_results(root, state)
            if read_json(state_path)["results"].get(protocol) != state["results"][protocol]:
                raise RuntimeError("Persisted result differs; cleanup aborted.")
            # Small files (predictions, logs, diagnostics) stay; checkpoints and chain state go.
            for heavy in (home / "output").rglob("*.pt") if home.is_dir() else ():
                heavy.unlink()
        state.update(status="complete", current=None, error=None)
        write_json(state_path, state)
        render_results(root, state)
        _log(f"[COMPLETE] {root / 'RCM_RESULTS.md'}; send {root / 'rcm_review.zip'}")
    except BaseException as error:
        state.update(status="failed", error=str(error))
        write_json(state_path, state)
        _log(f"[STOP] {state.get('current')}: {error}; use resume after fixing")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "check", "run", "status", "_protocol"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--protocol", choices=PROTOCOLS)
    parser.add_argument("--min-available-gb", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=table.MAX_RETRIES)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.action == "status":
        state = read_json(root / "state.json")
        print(f"status={state['status']} completed={len(state['results'])}/{len(PROTOCOLS)} current={state['current']}")
        if state.get("error"):
            print(state["error"])
        if state["current"]:
            home = root / "work" / state["current"]
            print(f"[RUN LOG] {home / 'monitor/main.log'}")
            for member in range(3):
                chain = home / "output/chain" / f"member_{member}"
                done = (chain / "done.json").is_file()
                last = read_json(chain / "diagnostics.json")["boundaries"][-1]["task_id"] \
                    if (chain / "diagnostics.json").is_file() else None
                print(f"member={member} {'complete' if done else f'last_boundary={last}'}")
        print(root / "RCM_RESULTS.md")
    elif args.action == "_protocol":
        if args.protocol is None:
            parser.error("_protocol requires --protocol")
        run_protocol(root, args.protocol)
    elif args.action in {"prepare", "check"}:
        root.mkdir(parents=True, exist_ok=True)
        for protocol in PROTOCOLS:
            prepare_protocol(root, protocol)
        if args.action == "check":
            from src.training import train_cil as engine
            from src.training.fold_ensemble3_full import load_full_config

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            for protocol in PROTOCOLS:
                output = root / "work" / protocol / "output"
                path = root / f"check_recipe_{protocol}.json"
                write_json(path, table.table_recipe(protocol, "tddi", _TRAINING_METHOD, output))
                config = load_full_config(path, overrides=table.config_overrides(_TRAINING_METHOD, output))
                for member in range(3):
                    member_arguments(engine, config, member, table.asset_paths(protocol)["source"])
                path.unlink()
            free, total = torch.cuda.mem_get_info()
            _log(f"[CHECK] recipes, TDDI assets of both protocols and CUDA ok "
                 f"(GPU free {free / 2**30:.1f}/{total / 2**30:.1f} GB); no training started")
    else:
        def guarded(root, protocol):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            table.wait_for_memory(args.min_available_gb)
            return execute_protocol(root, protocol)

        table.run_with_auto_resume(root, run=lambda root: run_batch(root, execute=guarded),
                                   min_gb=args.min_available_gb, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
