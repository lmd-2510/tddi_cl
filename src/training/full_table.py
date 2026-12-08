"""Full Macro-F1 table: 2 protocols x 3 backbones x 9 methods = 54 serial runs, new head.

Every run trains three frozen-fold members exactly like the comparison
launchers (OPCM and MagMax use the task-0 base, the non-paper variant), then
applies the post-hoc tau-norm + logit-adjustment head to the final task in
memory (``src.eval.final_head``): ``(tau_norm, tau_la)`` chosen on
validation (out-of-fold), test reported once.  Only the small result is kept;
the run's directory (checkpoints, predictions) is deleted before the next run.

Order = the table's columns: head-to-tail TDDI (EWC .. MagMax), DDINet, MFP,
then shuffled seed 0 TDDI, DDINet, MFP.  A raw score that differs from the old
table never stops the batch; it is only recorded in ``macro_f1.csv``.

Before each run the batch waits until 15 GB of RAM is available; a failed run (e.g. an OOM
kill) is resumed automatically from its saved checkpoints: kills without limit, other errors up to 3 times.

Server use: ``bash scripts/run_full_table.sh {check|start|resume|status|follow}``.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.shuffled_comparison import (  # noqa: E402
    atomic_text, file_hash, read_json, remove_owned_directory, run_process, write_json,
)

PROTOCOLS = ("head_to_tail", "shuffled")
PROTOCOL_LABELS = {"head_to_tail": "Head-to-Tail", "shuffled": "Shuffled"}
BACKBONES = ("tddi", "ddinet", "mfp")
BACKBONE_LABELS = {"tddi": "TDDI", "ddinet": "DDINet", "mfp": "MFP-Siamese"}
METHODS = ("ewc", "agem", "er", "ider", "upcl", "task_arithmetic", "ties", "opcm", "magmax")
METHOD_LABELS = dict(zip(METHODS, ("EWC", "A-GEM", "ER", "IDER", "UPCL", "Task Arithmetic", "TIES", "OPCM", "MagMax")))
MERGING = frozenset(METHODS[5:])
TASK0_BASE = frozenset({"opcm", "magmax"})
COMBOS = tuple((p, b, m) for p in PROTOCOLS for b in BACKBONES for m in METHODS)
DEFAULT_ROOT = PROJECT_ROOT / "outputs/full_table_newhead_seed0"
RAW_CHECK_TOLERANCE = 1e-2   # tau = 0 must reproduce the run's own score (float32 recompute for merging)

# The previous table (docs/MACRO_F1_METHOD_BACKBONE_COMPARISON.md: raw head, paper OPCM/MagMax).
# Reference only: written next to the raw score in macro_f1.csv, never used to stop.
OLD_TABLE = {
    "head_to_tail": {
        "tddi": (0.377209, 0.388085, 0.500563, 0.376521, 0.219061, 0.208722, 0.231388, 0.082172, 0.132647),
        "ddinet": (0.223290, 0.256433, 0.521134, 0.301342, 0.284112, 0.202022, 0.203080, 0.003996, 0.217054),
        "mfp": (0.409632, 0.431913, 0.653147, 0.400303, 0.332705, 0.339694, 0.310899, 0.012269, 0.298611),
    },
    "shuffled": {
        "tddi": (0.015363, 0.189032, 0.487344, 0.481552, 0.235938, 0.018655, 0.048721, 0.002054, 0.248607),
        "ddinet": (0.022178, 0.057794, 0.609275, 0.530032, 0.273834, 0.001456, 0.001916, 0.001392, 0.001394),
        "mfp": (0.041710, 0.095649, 0.673832, 0.549570, 0.237323, 0.003260, 0.004906, 0.014910, 0.009006),
    },
}


def key_of(protocol, backbone, method):
    return f"{protocol}_{backbone}_{method}"


def task_file(protocol):
    name = "head_to_tail_tasks.json" if protocol == "head_to_tail" else "shuffled_seed0_tasks.json"
    return PROJECT_ROOT / "study_assets/task_protocols" / name


def asset_paths(protocol):
    assets = PROJECT_ROOT / "study_assets"
    shared = {"ddinet_fp": assets / "ddinet_fingerprint_cache_morgan1024", "mfp_fp": assets / "mfp_fingerprint_cache_morgan2048"}
    if protocol == "head_to_tail":
        # The same assets the head-to-tail launchers use.
        return {**shared,
                "source": assets / "source_shard_cache_ordered_seed0_fold42",
                "common": assets / "common_task_cache_ordered_seed0_fold42",
                "tddi": assets / "preprocessing_ordered_seed0_fold42",
                "ddinet": assets / "preprocessing_ddinet_seed0_fold42",
                "mfp": assets / "preprocessing_mfp_seed0_fold42"}
    raw = assets / "preprocessing_shuffled_raw_seed0_fold42"
    return {**shared,
            "source": assets / "source_shard_cache_shuffled_seed0_fold42",
            "common": assets / "common_task_cache_shuffled_seed0_fold42",
            "tddi": assets / "preprocessing_shuffled_seed0_fold42", "ddinet": raw, "mfp": raw}


def preprocessing_policy(backbone):
    return "task0_standard_frozen" if backbone == "tddi" else "raw_identity"


def input_paths():
    assets = PROJECT_ROOT / "study_assets"
    return {
        **{name: PROJECT_ROOT / "data" / f"{name}_extracted.parquet" for name in ("train", "validation", "test")},
        "feature_cols": assets / "data_schema/feature_columns.json",
        "fold_assignments": assets / "stratified_3fold_seed42/fold_assignments.parquet",
        "fold_manifest": assets / "stratified_3fold_seed42/fold_manifest.json",
    }


def configure_environment(protocol):
    paths = asset_paths(protocol)
    for name, key in (("CIL_SOURCE_SHARD_CACHE_ROOT", "source"), ("CIL_COMMON_TASK_CACHE_ROOT", "common"),
                      ("CIL_DDINET_FINGERPRINT_CACHE", "ddinet_fp"), ("CIL_MFP_FINGERPRINT_CACHE", "mfp_fp")):
        os.environ[name] = str(paths[key])


def template_path(backbone, method):
    if backbone == "mfp":
        return PROJECT_ROOT / f"configs/ordered_mfp_{method if method not in MERGING else 'er'}.json"
    return PROJECT_ROOT / ("configs/ordered_ddinet_ewc.json" if backbone == "ddinet" else "configs/ordered_baseline.json")


def table_recipe(protocol, backbone, method, output):
    recipe = read_json(template_path(backbone, method))
    tasks = task_file(protocol)
    identity = {"id": "ORDERED", "name": "head_to_tail"} if protocol == "head_to_tail" else {"id": "SHUFFLED", "name": "shuffled"}
    recipe["protocol"] = {**recipe["protocol"], **identity, "task_file": str(tasks), "sha256": file_hash(tasks)}
    recipe["inputs"] = {key: str(value) for key, value in input_paths().items()}
    if recipe["preprocessing"]["policy"] != preprocessing_policy(backbone):
        raise ValueError(f"Template preprocessing policy changed for {backbone}.")
    recipe["preprocessing"]["artifact_template"] = str(asset_paths(protocol)[backbone] / "member_{member_id}/fold_preprocessing.json")
    recipe["output_root"] = str(output)
    return recipe


def config_overrides(method, output):
    return {"method": method if method not in MERGING else "er", "output_root": str(output)}


# --------------------------------------------------------------------------- assets


def prepare_protocol(root, protocol):
    """Build missing shared assets of one protocol (staged, then renamed) and validate all of them."""

    from src.data.ddi_dataset import load_feature_columns, prepare_development_fold_context
    from src.data.fold_preprocessing import load_fold_preprocessing, prepare_fold_preprocessing, save_fold_preprocessing
    from src.data.morgan_fingerprints import MorganFingerprintConfig, load_morgan_fingerprint_cache
    from src.data.source_shard_cache import build_source_shard_cache, validate_source_shard_cache
    from src.data.task_protocols import validate_full_task_spec

    inputs, paths, tasks = input_paths(), asset_paths(protocol), task_file(protocol)
    print(f"[PREPARE] {protocol}: validating source files and stratified folds", flush=True)
    context = prepare_development_fold_context(
        inputs["fold_assignments"], inputs["fold_manifest"],
        source_paths={key: inputs[key] for key in ("train", "validation", "test")},
        expected_metadata={"fold_seed": 42})
    columns = load_feature_columns(inputs["feature_cols"])
    spec = read_json(tasks)
    validate_full_task_spec(spec)
    if spec["protocol"] != protocol:
        raise ValueError(f"{tasks} is not the {protocol} protocol.")
    staging_parent = PROJECT_ROOT / "study_assets/.full_table_prepare"
    staging_parent.mkdir(parents=True, exist_ok=True)
    if not (paths["source"] / "manifest.json").is_file():
        print(f"[PREPARE] {protocol}: building source shards", flush=True)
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
    for directory, policy in sorted({(paths[b], preprocessing_policy(b)) for b in BACKBONES}):
        for member in range(3):
            destination = directory / f"member_{member}"
            if not (destination / "fold_preprocessing.json").is_file():
                print(f"[PREPARE] {protocol}: {policy} member={member} -> {directory.name}", flush=True)
                staging = staging_parent / f"{directory.name}_{member}"
                remove_owned_directory(staging, staging_parent)
                artifact = prepare_fold_preprocessing(
                    context, task_file=tasks, feature_columns=columns,
                    member_id=member, validation_fold=member, policy=policy, experiment_seed=0)
                save_fold_preprocessing(artifact, staging)
                destination.parent.mkdir(parents=True, exist_ok=True)
                staging.rename(destination)
            load_fold_preprocessing(
                destination / "fold_preprocessing.json", context=context, task_file=tasks, feature_columns=columns,
                member_id=member, validation_fold=member, policy=policy, experiment_seed=0)
    for name, bits, consumer, script in (("ddinet_fp", 1024, "ddinet", "ddinet"), ("mfp_fp", 2048, "mfp_siamese", "mfp")):
        if not (paths[name] / "manifest.json").is_file():
            subprocess.run([
                sys.executable, str(PROJECT_ROOT / f"scripts/build_{script}_fingerprint_cache.py"),
                "--train", str(inputs["train"]), "--validation", str(inputs["validation"]),
                "--test", str(inputs["test"]), "--outdir", str(paths[name]),
            ], cwd=PROJECT_ROOT, check=True)
        load_morgan_fingerprint_cache(paths[name], expected_config=MorganFingerprintConfig(n_bits=bits, consumer=consumer))
    signature = {
        "task_file": file_hash(tasks), "fold_manifest": context.manifest_sha256,
        "assets": {key: file_hash(paths[key] / "manifest.json") for key in ("source", "ddinet_fp", "mfp_fp")},
        "preprocessing": {f"{b}_{m}": file_hash(paths[b] / f"member_{m}/fold_preprocessing.json")
                          for b in BACKBONES for m in range(3)},
    }
    signature_path = root / f"assets_{protocol}.json"
    if signature_path.exists() and read_json(signature_path) != signature:
        raise ValueError(f"Prepared {protocol} data/cache signature differs from this batch.")
    write_json(signature_path, signature)
    print(f"[PREPARE] {protocol} assets ready", flush=True)


def prepare_assets(root, protocols=PROTOCOLS):
    for protocol in protocols:
        prepare_protocol(root, protocol)


# --------------------------------------------------------------------------- results


CSV_FIELDS = ("protocol", "backbone", "method", "head_test_macro_f1", "raw_test_macro_f1", "old_table_raw",
              "raw_minus_old", "head_minus_raw", "tau_norm", "tau_la", "head_validation_macro_f1",
              "raw_validation_macro_f1", "head_test_new_task_f1", "head_test_old_tasks_f1", "raw_check_abs_difference")


# Test prediction share / Macro-F1 per class-frequency group (1 = most frequent), raw head and new head.
BUCKET_FIELDS = ("protocol", "backbone", "method", "bucket", "classes", "true_share", "raw_predicted_share",
                 "head_predicted_share", "raw_macro_f1", "head_macro_f1")


def render_results(root, state):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
    writer.writeheader()
    columns = [(p, b) for p in PROTOCOLS for b in BACKBONES]
    done = len(state["results"])
    lines = [
        "# Macro-F1 — new head (tau-norm + logit adjustment), all methods", "",
        f"Progress: {done}/{len(COMBOS)} runs. Final test Macro-F1 of the three-member ensemble at task 7, "
        "178 classes. Head: post-hoc tau-norm + logit adjustment, (tau_norm, tau_la) chosen on validation "
        "(out-of-fold), test reported once. OPCM and MagMax use the task-0 base. "
        "Raw-head scores and the chosen taus are in macro_f1.csv.", "",
        "| Method | " + " | ".join(f"{PROTOCOL_LABELS[p]} {BACKBONE_LABELS[b]}" for p, b in columns) + " |",
        "| --- |" + " ---: |" * len(columns),
    ]
    for method in METHODS:
        cells = []
        for protocol, backbone in columns:
            result = state["results"].get(key_of(protocol, backbone, method))
            cells.append("—" if result is None else f"{result['head_test_macro_f1']:.6f}")
        lines.append(f"| {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
    for protocol, backbone, method in COMBOS:
        result = state["results"].get(key_of(protocol, backbone, method))
        if result is None:
            continue
        old = OLD_TABLE[protocol][backbone][METHODS.index(method)]
        writer.writerow({
            "protocol": protocol, "backbone": backbone, "method": method,
            "old_table_raw": old, "raw_minus_old": result["raw_test_macro_f1"] - old,
            "head_minus_raw": result["head_test_macro_f1"] - result["raw_test_macro_f1"],
            **{field: result[field] for field in CSV_FIELDS if field in result},
        })
    atomic_text(root / "macro_f1.csv", stream.getvalue())
    atomic_text(root / "MACRO_F1_NEW_HEAD.md", "\n".join(lines) + "\n")
    buckets = io.StringIO(newline="")
    bucket_writer = csv.DictWriter(buckets, fieldnames=BUCKET_FIELDS, extrasaction="ignore")
    bucket_writer.writeheader()
    for protocol, backbone, method in COMBOS:
        result = state["results"].get(key_of(protocol, backbone, method))
        for row in (result or {}).get("test_frequency_buckets", []):
            bucket_writer.writerow({"protocol": protocol, "backbone": backbone, "method": method, **row})
    atomic_text(root / "frequency_buckets.csv", buckets.getvalue())
    archive = root / "full_table_review.zip"
    temporary = archive.with_name(f".{archive.name}.{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name in ("MACRO_F1_NEW_HEAD.md", "macro_f1.csv", "frequency_buckets.csv", "state.json"):
                if (root / name).is_file():
                    zipped.write(root / name, name)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)


def check_result(result, key):
    for field in ("head_test_macro_f1", "raw_test_macro_f1", "head_validation_macro_f1", "raw_validation_macro_f1"):
        value = result.get(field)
        if not isinstance(value, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {field} for {key}: {value}")
    return result


# --------------------------------------------------------------------------- batch


def execute_combo(root, protocol, backbone, method):
    home = root / "work" / key_of(protocol, backbone, method)
    if not (home / "result.json").exists():
        run_process([sys.executable, str(Path(__file__).resolve()), "_combo", "--root", str(root),
                     "--protocol", protocol, "--backbone", backbone, "--method", method], home / "monitor/main.log")
    result = read_json(home / "result.json")
    if (result.get("protocol"), result.get("backbone"), result.get("method"), result.get("task_id")) != (protocol, backbone, method, 7):
        raise ValueError("Final result identity mismatch.")
    return result


def plan():
    templates = sorted({template_path(b, m).name for b in BACKBONES for m in METHODS})
    return {"kind": "full_table_new_head_v1", "protocols": list(PROTOCOLS), "backbones": list(BACKBONES),
            "methods": list(METHODS), "seed": 0, "fold_seed": 42, "task0_base": sorted(TASK0_BASE),
            "head": "tau_norm+logit_adjust_validation_oof_grid_0_2_step_0.1",
            "task_file_sha256": {p: file_hash(task_file(p)) for p in PROTOCOLS},
            "template_sha256": {name: file_hash(PROJECT_ROOT / "configs" / name) for name in templates}}


def run_batch(root, *, execute=None, prepare=None):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    execute = execute_combo if execute is None else execute
    prepare = prepare_assets if prepare is None else prepare
    expected = plan()
    state_path = root / "state.json"
    state = read_json(state_path) if state_path.exists() else {"plan": expected, "results": {}, "status": "preparing", "current": None}
    if state["plan"] != expected:
        raise ValueError("Batch plan (protocols/methods/templates/head) differs from saved progress.")
    state.update(status="preparing", current=None, error=None)
    write_json(state_path, state)
    try:
        pending = [p for p in PROTOCOLS if any(key_of(p, b, m) not in state["results"] for b in BACKBONES for m in METHODS)]
        if pending:
            prepare(root, pending)
        for index, (protocol, backbone, method) in enumerate(COMBOS, start=1):
            key = key_of(protocol, backbone, method)
            home = root / "work" / key
            if key not in state["results"]:
                state.update(status="running", current=key, error=None)
                write_json(state_path, state)
                print(f"[RUN {index}/{len(COMBOS)}] {key}; log={home / 'monitor/main.log'}", flush=True)
                result = check_result(dict(execute(root, protocol, backbone, method)), key)
                state["results"][key] = result
                write_json(state_path, state)
                print(f"[SAVED] {key} head={result['head_test_macro_f1']:.6f} raw={result['raw_test_macro_f1']:.6f} "
                      f"tau_norm={result.get('tau_norm')} tau_la={result.get('tau_la')}", flush=True)
            render_results(root, state)
            if read_json(state_path)["results"].get(key) != state["results"][key]:
                raise RuntimeError("Persisted result differs; cleanup aborted.")
            remove_owned_directory(home, root / "work")
        state.update(status="complete", current=None, error=None)
        write_json(state_path, state)
        render_results(root, state)
        print(f"[COMPLETE] {len(COMBOS)}/{len(COMBOS)}: {root / 'MACRO_F1_NEW_HEAD.md'}; send {root / 'full_table_review.zip'}", flush=True)
    except BaseException as error:
        state.update(status="failed", error=str(error))
        write_json(state_path, state)
        print(f"[STOP] {state['current']}: {error}; use resume after fixing", flush=True)
        raise


def _merging_member_args(engine, config, method, member, source_root):
    from src.training.fold_run_setup import member_command

    args = engine.parse_args(member_command(config, member, python=sys.executable)[2:])
    args.method = method
    args.loss_variant = "cross_entropy"
    args.source_shard_cache_root = source_root
    if method in TASK0_BASE:
        # No CLI flag on purpose: train_cil.py is hashed into the CL checkpoint contract.
        args.merging_base = "task0"
    return args


def run_combo(root, protocol, backbone, method):
    from src.eval import final_head
    from src.training import train_cil as engine
    from src.training.fold_ensemble3_full import execute_full, load_full_config

    configure_environment(protocol)
    home = root / "work" / key_of(protocol, backbone, method)
    output = home / "output"
    recipe = table_recipe(protocol, backbone, method, output)
    recipe_path = home / "recipe.json"
    if recipe_path.exists() and read_json(recipe_path) != recipe:
        raise ValueError("Saved run recipe differs from the requested run.")
    write_json(recipe_path, recipe)
    config = load_full_config(recipe_path, overrides=config_overrides(method, output))
    base = "task0" if method in TASK0_BASE else "shared_initialization"
    if method in MERGING:
        from src.training import model_merging_training as merging
        from src.training.merging_resume import ResumableExpertTrainer
        from src.training.model_merging_ensemble import build_ensemble

        member_args = []
        for member in range(3):
            member_root = output / f"member_{member}"
            args = _merging_member_args(engine, config, method, member, asset_paths(protocol)["source"])
            member_args.append(args)
            summary = member_root / "run_summary.json"
            if summary.exists() and all((member_root / f"merged/task_{task}/test_predictions.npz").is_file() for task in range(8)):
                saved = read_json(summary)
                if saved["method"] != method or saved["final_task"] != 7 or saved.get("merging_base", "shared_initialization") != base:
                    raise ValueError("Completed merging member identity mismatch.")
                print(f"[RESUME] member={member} already complete", flush=True)
                continue
            trainer = ResumableExpertTrainer(merging._train_expert, member_root)
            merging.run_model_merging_member(args, engine=engine, expert_trainer=trainer)
        build_ensemble(output, method=method)
        summary = read_json(output / "ensemble_summary.json")
        if summary["final_task"] != 7 or summary["members"] != [0, 1, 2]:
            raise ValueError("Incomplete merging ensemble.")
        raw = float(summary["final_macro_f1"])
        source = final_head.merging_source(output, member_args, engine.resolve_device(member_args[0].device),
                                           name=key_of(protocol, backbone, method))
    else:
        for member in range(3):
            member_root = output / f"member_{member}"
            if member_root.exists() and not list((member_root / "checkpoints").glob("task_*.pt")):
                interrupted = home / "interrupted"
                interrupted.mkdir(exist_ok=True)
                member_root.rename(interrupted / f"member_{member}_{uuid.uuid4().hex}")
        if execute_full(config, python=sys.executable) is None:
            raise RuntimeError("The full three-member CL run did not complete.")
        report = read_json(output / config["evaluation"]["ensemble_namespace"] / "task_7/test_threshold_report.json")
        if report["task_id"] != 7 or report["evaluation_split"] != "test" or len(report["raw_class_ids"]) != 178:
            raise ValueError("Final CL test report identity mismatch.")
        raw = float(report["full_set"]["macro_f1"])
        source = final_head.cl_source(output, name=key_of(protocol, backbone, method))
    fixed = final_head.select(source)
    difference = abs(fixed["raw_test_macro_f1"] - raw)
    if difference > RAW_CHECK_TOLERANCE:
        raise ValueError(f"Recomputed raw head {fixed['raw_test_macro_f1']:.6f} does not reproduce the run's "
                         f"Macro-F1 {raw:.6f}; the head fix would use the wrong logits.")
    write_json(home / "result.json", {
        **fixed, "raw_test_macro_f1": raw, "raw_check_abs_difference": difference,
        "protocol": protocol, "backbone": backbone, "method": method, "task_id": 7,
        "merging_base": base if method in MERGING else None})


# --------------------------------------------------------------------------- RAM guard / auto-resume


MIN_AVAILABLE_GB = 15.0
MAX_RETRIES = 3          # automatic resumes per run after a real error; OOM kills are resumed without limit
RETRY_COOLDOWN_SECONDS = 120
MEMORY_POLL_SECONDS = 60


def available_memory_gb(meminfo=Path("/proc/meminfo")):
    """MemAvailable in GB, or None where /proc/meminfo does not exist (not Linux)."""

    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        return None
    return None


def wait_for_memory(min_gb, *, read=available_memory_gb, sleep=None, poll=MEMORY_POLL_SECONDS):
    """Block until at least ``min_gb`` of RAM is available (no-op when it cannot be read)."""

    import time

    sleep = time.sleep if sleep is None else sleep
    warned = False
    while True:
        available = read()
        if available is None or available >= min_gb:
            if warned:
                print(f"[RAM] available={available:.1f} GB >= {min_gb:g} GB; continuing", flush=True)
            return available
        if not warned:
            print(f"[RAM] available={available:.1f} GB < {min_gb:g} GB; waiting (close other programs to continue)", flush=True)
            warned = True
        sleep(poll)


def was_killed(root, current, error):
    """True when the failed run was killed by a signal (an OOM kill), not a Python error.

    The run's own process killed: ``run_process`` reports a negative/137 exit code.  A training
    subprocess killed (CL runs): the run's log ends with a traceback naming SIGKILL.  Only the last
    traceback of the log is read, so an older kill never hides a later real error.
    """

    message = str(error)
    if "exited with code -9" in message or "exited with code 137" in message:
        return True
    if current is None:
        return False
    log = Path(root) / "work" / current / "monitor/main.log"
    if not log.is_file():
        return False
    with log.open("rb") as handle:
        handle.seek(max(0, log.stat().st_size - 65536))
        tail = handle.read().decode("utf-8", errors="replace")
    last = tail.rfind("Traceback (most recent call last)")
    return last >= 0 and "Signals.SIGKILL" in tail[last:]


def run_with_auto_resume(root, *, run=None, min_gb=MIN_AVAILABLE_GB, max_retries=MAX_RETRIES,
                         wait=None, sleep=None, cooldown=RETRY_COOLDOWN_SECONDS, killed=None):
    """run_batch, resumed automatically until the table is complete.

    * a run killed by a signal (OOM): resumed without limit, each time after waiting for RAM;
    * any other failure: resumed at most ``max_retries`` times per run, then the batch stops,
      so a real bug never loops forever.

    Saved results and member checkpoints make every resume continue where the run stopped.
    A stop request (SIGTERM / Ctrl+C) is never retried.
    """

    import time

    run = run_batch if run is None else run
    wait = (lambda: wait_for_memory(min_gb)) if wait is None else wait
    sleep = time.sleep if sleep is None else sleep
    killed = was_killed if killed is None else killed
    errors, kills = {}, {}
    while True:
        try:
            return run(root)
        except Exception as error:
            state_path = Path(root) / "state.json"
            current = read_json(state_path).get("current") if state_path.exists() else None
            if killed(root, current, error):
                kills[current] = kills.get(current, 0) + 1
                label = f"[AUTO-RESUME kill #{kills[current]}, no limit]"
            else:
                errors[current] = errors.get(current, 0) + 1
                if errors[current] > max_retries:
                    print(f"[STOP] {current} failed {errors[current]} times (not a kill); fix the cause, then use resume",
                          flush=True)
                    raise
                label = f"[AUTO-RESUME error {errors[current]}/{max_retries}]"
            print(f"{label} {current}: {error}; retrying after {cooldown}s once RAM >= {min_gb:g} GB", flush=True)
            sleep(cooldown)
            wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "check", "run", "status", "_combo"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--protocol", choices=PROTOCOLS)
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--min-available-gb", type=float, default=MIN_AVAILABLE_GB,
                        help="run: wait until this much RAM is available before each run and each auto-resume")
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES,
                        help="run: automatic resumes per run after a non-kill failure (OOM kills are always resumed)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.action == "status":
        state = read_json(root / "state.json")
        print(f"status={state['status']} completed={len(state['results'])}/{len(COMBOS)} current={state['current']}")
        if state.get("error"):
            print(state["error"])
        if state["current"]:
            home = root / "work" / state["current"]
            print(f"[RUN LOG] {home / 'monitor/main.log'}")
            for member in range(3):
                directory = home / "output" / f"member_{member}"
                saved = sorted((directory / "checkpoints").glob("task_*.pt")) or sorted((directory / "experts").glob("task_*.pt"))
                print(f"member={member} last_saved={saved[-1].name if saved else 'pending/in progress'}")
        print(root / "MACRO_F1_NEW_HEAD.md")
    elif args.action == "_combo":
        if None in (args.protocol, args.backbone, args.method):
            parser.error("_combo requires --protocol, --backbone and --method")
        run_combo(root, args.protocol, args.backbone, args.method)
    elif args.action in {"prepare", "check"}:
        root.mkdir(parents=True, exist_ok=True)
        prepare_assets(root)
        if args.action == "check":
            import torch
            from src.training.fold_ensemble3_full import load_full_config

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            path = root / "check_recipe.json"
            for protocol, backbone, method in COMBOS:
                output = root / "work" / key_of(protocol, backbone, method) / "output"
                write_json(path, table_recipe(protocol, backbone, method, output))
                load_full_config(path, overrides=config_overrides(method, output))
            path.unlink()
            print(f"[CHECK] {len(COMBOS)} recipes, both protocols' data assets and CUDA validated; no training started", flush=True)
    else:
        def prepare_run(root, protocols):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            prepare_assets(root, protocols)

        def guarded(root, protocol, backbone, method):
            wait_for_memory(args.min_available_gb)
            return execute_combo(root, protocol, backbone, method)

        run_with_auto_resume(root, run=lambda root: run_batch(root, execute=guarded, prepare=prepare_run),
                             min_gb=args.min_available_gb, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
