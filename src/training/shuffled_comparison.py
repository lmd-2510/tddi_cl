"""Serial 9-method x 3-backbone SHUFFLED comparison with durable Macro-F1 results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

METHODS = ("ewc", "agem", "er", "ider", "upcl", "task_arithmetic", "ties", "opcm", "magmax")
BACKBONES = ("tddi", "ddinet", "mfp")
MERGING = frozenset(METHODS[5:])
METHOD_LABELS = ("EWC", "A-GEM", "ER", "IDER", "UPCL", "Task Arithmetic", "TIES", "OPCM", "MagMax")
TASK_FILE = PROJECT_ROOT / "study_assets/task_protocols/shuffled_seed0_tasks.json"
DEFAULT_ROOT = PROJECT_ROOT / "outputs/shuffled_27_seed0"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, text):
    path = Path(path)
    if path.is_file() and path.read_bytes() == text.encode("utf-8"):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if os.name == "posix":
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_text(path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def remove_owned_directory(path, parent):
    path, parent = Path(path), Path(parent)
    if parent.is_symlink():
        raise ValueError(f"Refusing cleanup through a symlink: {parent}")
    parent = parent.resolve()
    resolved = path.resolve()
    if path.is_symlink() or resolved == parent or resolved.parent != parent:
        raise ValueError(f"Refusing cleanup outside the batch-owned directory: {path}")
    if path.exists():
        shutil.rmtree(path)


def asset_paths():
    assets = PROJECT_ROOT / "study_assets"
    return {
        "source": assets / "source_shard_cache_shuffled_seed0_fold42",
        "common": assets / "common_task_cache_shuffled_seed0_fold42",
        "standard": assets / "preprocessing_shuffled_seed0_fold42",
        "raw": assets / "preprocessing_shuffled_raw_seed0_fold42",
        "ddinet": assets / "ddinet_fingerprint_cache_morgan1024",
        "mfp": assets / "mfp_fingerprint_cache_morgan2048",
    }


def input_paths():
    assets = PROJECT_ROOT / "study_assets"
    return {
        **{name: PROJECT_ROOT / "data" / f"{name}_extracted.parquet" for name in ("train", "validation", "test")},
        "feature_cols": assets / "data_schema/feature_columns.json",
        "fold_assignments": assets / "stratified_3fold_seed42/fold_assignments.parquet",
        "fold_manifest": assets / "stratified_3fold_seed42/fold_manifest.json",
    }


def configure_environment():
    paths = asset_paths()
    for name, key in (("CIL_SOURCE_SHARD_CACHE_ROOT", "source"), ("CIL_COMMON_TASK_CACHE_ROOT", "common"),
                      ("CIL_DDINET_FINGERPRINT_CACHE", "ddinet"), ("CIL_MFP_FINGERPRINT_CACHE", "mfp")):
        os.environ[name] = str(paths[key])


def comparison_recipe(backbone, method, output):
    if backbone == "mfp":
        template = PROJECT_ROOT / f"configs/ordered_mfp_{method if method not in MERGING else 'er'}.json"
    else:
        template = PROJECT_ROOT / ("configs/ordered_ddinet_ewc.json" if backbone == "ddinet" else "configs/ordered_baseline.json")
    recipe = read_json(template)
    recipe["protocol"] = {
        **recipe["protocol"], "id": "SHUFFLED", "name": "shuffled",
        "task_file": str(TASK_FILE), "sha256": file_hash(TASK_FILE),
    }
    recipe["inputs"] = {key: str(value) for key, value in input_paths().items()}
    prep = asset_paths()["standard" if backbone == "tddi" else "raw"]
    recipe["preprocessing"]["artifact_template"] = str(prep / "member_{member_id}/fold_preprocessing.json")
    recipe["output_root"] = str(output)
    return recipe


def prepare_assets(root):
    from src.data.ddi_dataset import load_feature_columns, prepare_development_fold_context
    from src.data.fold_preprocessing import load_fold_preprocessing, prepare_fold_preprocessing, save_fold_preprocessing
    from src.data.source_shard_cache import build_source_shard_cache, validate_source_shard_cache
    from src.data.morgan_fingerprints import MorganFingerprintConfig, load_morgan_fingerprint_cache

    inputs, paths = input_paths(), asset_paths()
    print("[PREPARE] Validating source files and stratified folds", flush=True)
    context = prepare_development_fold_context(
        inputs["fold_assignments"], inputs["fold_manifest"],
        source_paths={key: inputs[key] for key in ("train", "validation", "test")},
        expected_metadata={"fold_seed": 42},
    )
    columns = load_feature_columns(inputs["feature_cols"])
    from src.data.task_protocols import validate_full_task_spec
    spec = read_json(TASK_FILE)
    validate_full_task_spec(spec)
    if spec["protocol"] != "shuffled":
        raise ValueError("The comparison requires SHUFFLED seed 0.")
    staging_parent = PROJECT_ROOT / "study_assets/.shuffled27_prepare"
    staging_parent.mkdir(parents=True, exist_ok=True)
    if not (paths["source"] / "manifest.json").is_file():
        print("[PREPARE] Building shared SHUFFLED source shards", flush=True)
        staging = staging_parent / "source"
        remove_owned_directory(staging, staging_parent)
        build_source_shard_cache(
            root=staging, assignments=inputs["fold_assignments"], fold_manifest=inputs["fold_manifest"],
            train=inputs["train"], validation=inputs["validation"], test=inputs["test"],
            task_file=TASK_FILE, feature_columns=columns,
        )
        staging.rename(paths["source"])
    validate_source_shard_cache(
        paths["source"], task_file=TASK_FILE, feature_columns=columns,
        fold_manifest_sha256=context.manifest_sha256, assignment_sha256=context.manifest["assignment_sha256"],
        source_paths={key: inputs[key] for key in ("train", "validation")},
    )
    for policy, key in (("task0_standard_frozen", "standard"), ("raw_identity", "raw")):
        for member in range(3):
            destination = paths[key] / f"member_{member}"
            if not (destination / "fold_preprocessing.json").is_file():
                print(f"[PREPARE] {policy} member={member}", flush=True)
                staging = staging_parent / f"{key}_{member}"
                remove_owned_directory(staging, staging_parent)
                artifact = prepare_fold_preprocessing(
                    context, task_file=TASK_FILE, feature_columns=columns,
                    member_id=member, validation_fold=member, policy=policy, experiment_seed=0,
                )
                save_fold_preprocessing(artifact, staging)
                destination.parent.mkdir(parents=True, exist_ok=True)
                staging.rename(destination)
            load_fold_preprocessing(
                destination / "fold_preprocessing.json", context=context, task_file=TASK_FILE,
                feature_columns=columns, member_id=member, validation_fold=member, policy=policy, experiment_seed=0,
            )
    for backbone, bits, consumer in (("ddinet", 1024, "ddinet"), ("mfp", 2048, "mfp_siamese")):
        if not (paths[backbone] / "manifest.json").is_file():
            subprocess.run([
                sys.executable, str(PROJECT_ROOT / f"scripts/build_{backbone}_fingerprint_cache.py"),
                "--train", str(inputs["train"]), "--validation", str(inputs["validation"]),
                "--test", str(inputs["test"]), "--outdir", str(paths[backbone]),
            ], cwd=PROJECT_ROOT, check=True)
        load_morgan_fingerprint_cache(paths[backbone], expected_config=MorganFingerprintConfig(n_bits=bits, consumer=consumer))
    configure_environment()
    signature = {"task_file": file_hash(TASK_FILE), "fold_manifest": context.manifest_sha256,
                 "assets": {key: file_hash(paths[key] / "manifest.json") for key in ("source", "ddinet", "mfp")},
                 "preprocessing": {f"{key}_{member}": file_hash(paths[key] / f"member_{member}/fold_preprocessing.json")
                                   for key in ("standard", "raw") for member in range(3)}}
    signature_path = root / "assets.json"
    if signature_path.exists() and read_json(signature_path) != signature:
        raise ValueError("Prepared data/cache signature differs from this comparison batch.")
    write_json(signature_path, signature)
    print("[PREPARE] SHUFFLED assets ready", flush=True)


def render_results(root, state):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["method", "backbone", "macro_f1"])
    lines = ["# SHUFFLED seed 0 — Macro-F1", "", "Final test Macro-F1 của ensemble ba member tại task 7, đủ 178 lớp, coverage 100%.", "",
             "| Method | TDDI | DDINet | MFP-Siamese |", "| --- | ---: | ---: | ---: |"]
    for method, label in zip(METHODS, METHOD_LABELS):
        values = []
        for backbone in BACKBONES:
            value = state["results"].get(f"{backbone}_{method}")
            values.append("—" if value is None else f"{value:.6f}")
            if value is not None:
                writer.writerow([method, backbone, repr(value)])
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    atomic_text(root / "macro_f1.csv", stream.getvalue())
    atomic_text(root / "MACRO_F1_COMPARISON.md", "\n".join(lines) + "\n")


def run_process(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    inherited = {}
    if os.name == "posix" and os.environ.get("CIL_COMPARISON_LOCK_FD"):
        inherited["pass_fds"] = (int(os.environ["CIL_COMPARISON_LOCK_FD"]),)
    with log_path.open("a", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
                              start_new_session=os.name == "posix", **inherited) as process:
            previous = signal.getsignal(signal.SIGTERM)

            def stop(signum, frame):
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
                raise KeyboardInterrupt("Batch interrupted")

            signal.signal(signal.SIGTERM, stop)
            try:
                code = process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                raise
            finally:
                signal.signal(signal.SIGTERM, previous)
            if code:
                raise RuntimeError(f"Run exited with code {code}; inspect {log_path}")


def execute_combo(root, backbone, method):
    home = root / "work" / f"{backbone}_{method}"
    if not (home / "macro_f1.json").exists():
        run_process([sys.executable, str(Path(__file__).resolve()), "_combo", "--root", str(root),
                     "--backbone", backbone, "--method", method], home / "monitor/main.log")
    metric = read_json(home / "macro_f1.json")
    if metric.get("method") != method or metric.get("backbone") != backbone or metric.get("task_id") != 7:
        raise ValueError("Final Macro-F1 result identity mismatch.")
    return metric["macro_f1"]


def run_batch(root, *, execute=None, prepare=None):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    execute = execute_combo if execute is None else execute
    prepare = prepare_assets if prepare is None else prepare
    templates = ["ordered_baseline.json", "ordered_ddinet_ewc.json"] + [f"ordered_mfp_{method}.json" for method in METHODS[:5]]
    plan = {"protocol": "shuffled", "task_file_sha256": file_hash(TASK_FILE), "seed": 0,
            "fold_seed": 42, "methods": list(METHODS), "backbones": list(BACKBONES),
            "template_sha256": {name: file_hash(PROJECT_ROOT / "configs" / name) for name in templates}}
    state_path = root / "state.json"
    state = read_json(state_path) if state_path.exists() else {"plan": plan, "results": {}, "status": "preparing", "current": None}
    if state["plan"] != plan:
        raise ValueError("Batch protocol/seed/method plan differs from saved progress.")
    state.update(status="preparing", current=None, error=None)
    write_json(state_path, state)
    try:
        if len(state["results"]) < len(METHODS) * len(BACKBONES):
            prepare(root)
        for backbone in BACKBONES:
            for method in METHODS:
                key = f"{backbone}_{method}"
                home = root / "work" / key
                if key not in state["results"]:
                    state.update(status="running", current=key, error=None)
                    write_json(state_path, state)
                    print(f"[RUN {len(state['results']) + 1}/27] {key}; log={home / 'monitor/main.log'}", flush=True)
                    value = float(execute(root, backbone, method))
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f"Invalid Macro-F1 for {key}: {value}")
                    state["results"][key] = value
                    write_json(state_path, state)
                    print(f"[SAVED] {key} macro_f1={value:.9f}", flush=True)
                render_results(root, state)
                if read_json(state_path)["results"].get(key) != state["results"][key]:
                    raise RuntimeError("Persisted metric differs; cleanup aborted.")
                remove_owned_directory(home, root / "work")
        state.update(status="complete", current=None, error=None)
        write_json(state_path, state)
        print(f"[COMPLETE] 27/27 results: {root / 'MACRO_F1_COMPARISON.md'}", flush=True)
    except BaseException as error:
        state.update(status="failed", error=str(error))
        write_json(state_path, state)
        print(f"[STOP] {state['current']}: {error}; use resume after fixing", flush=True)
        raise


def run_combo(root, backbone, method):
    from src.training import train_cil as engine
    from src.training.fold_ensemble3_full import load_full_config, execute_full
    from src.training.fold_run_setup import member_command

    configure_environment()
    home = root / "work" / f"{backbone}_{method}"
    output = home / "output"
    recipe = comparison_recipe(backbone, method, output)
    recipe_path = home / "recipe.json"
    if recipe_path.exists() and read_json(recipe_path) != recipe:
        raise ValueError("Saved run recipe differs from the requested run.")
    write_json(recipe_path, recipe)
    config = load_full_config(recipe_path, overrides={"method": method if method not in MERGING else "er", "output_root": str(output)})
    if method in MERGING:
        from src.training import model_merging_training as merging
        from src.training.merging_resume import ResumableExpertTrainer
        from src.training.model_merging_ensemble import build_ensemble

        for member in range(3):
            member_root = output / f"member_{member}"
            summary = member_root / "run_summary.json"
            if summary.exists() and all((member_root / f"merged/task_{task}/test_predictions.npz").is_file() for task in range(8)):
                saved = read_json(summary)
                if saved["method"] != method or saved["final_task"] != 7:
                    raise ValueError("Completed merging member identity mismatch.")
                print(f"[RESUME] member={member} already complete", flush=True)
                continue
            command = member_command(config, member, python=sys.executable)
            args = engine.parse_args(command[2:])
            args.method = method
            args.loss_variant = "cross_entropy"
            args.source_shard_cache_root = asset_paths()["source"]
            trainer = ResumableExpertTrainer(merging._train_expert, member_root)
            merging.run_model_merging_member(args, engine=engine, expert_trainer=trainer)
        build_ensemble(output, method=method)
        summary = read_json(output / "ensemble_summary.json")
        if summary["final_task"] != 7 or summary["members"] != [0, 1, 2]:
            raise ValueError("Incomplete merging ensemble.")
        value = summary["final_macro_f1"]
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
        value = report["full_set"]["macro_f1"]
    write_json(home / "macro_f1.json", {"method": method, "backbone": backbone, "task_id": 7, "macro_f1": value})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "run", "status", "_combo"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--backbone", choices=BACKBONES)
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.action == "status":
        state = read_json(root / "state.json")
        print(f"status={state['status']} completed={len(state['results'])}/27 current={state['current']}")
        if state.get("error"):
            print(state["error"])
        if state["current"]:
            home = root / "work" / state["current"]
            print(f"[RUN LOG] {home / 'monitor/main.log'}")
            for member in range(3):
                directory = home / "output" / f"member_{member}"
                checkpoints = sorted((directory / "checkpoints").glob("task_*.pt"))
                experts = sorted((directory / "experts").glob("task_*.pt"))
                latest = (checkpoints or experts)
                print(f"member={member} last_saved={latest[-1].name if latest else 'pending/in progress'}")
        print(root / "MACRO_F1_COMPARISON.md")
    elif args.action == "_combo":
        if args.method is None or args.backbone is None:
            parser.error("_combo requires --backbone and --method")
        run_combo(root, args.backbone, args.method)
    elif args.action in {"prepare", "check"}:
        root.mkdir(parents=True, exist_ok=True)
        prepare_assets(root)
        if args.action == "check":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            from src.training.fold_ensemble3_full import load_full_config
            for backbone in BACKBONES:
                for method in METHODS:
                    path = root / "check_recipe.json"
                    write_json(path, comparison_recipe(backbone, method, root / "work" / f"{backbone}_{method}" / "output"))
                    load_full_config(path, overrides={"method": method if method not in MERGING else "er", "output_root": str(root / "work" / f"{backbone}_{method}" / "output")})
            path.unlink()
            print("[CHECK] 27 recipes, SHUFFLED data assets and CUDA validated", flush=True)
    else:
        def prepare_run(root):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            prepare_assets(root)

        run_batch(root, prepare=prepare_run)


if __name__ == "__main__":
    main()
