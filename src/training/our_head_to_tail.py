"""Fit OUR on frozen ER out-of-fold predictions and score the common test set."""
from __future__ import annotations

import argparse
import csv
import io
import os
from pathlib import Path
import zipfile

import numpy as np

from src.eval.ensemble_ue import load_offline_ensemble_artifact
from src.methods import our
from src.training.fold_ensemble3_full import MANIFEST_KIND, execute_full, load_full_config
from src.training.fold_training import FIXED_HEAD_POLICY
from src.training.shuffled_comparison import atomic_text, file_hash, read_json, write_json
from src.training.train_cil import METHOD_POLICIES
from src.utils.seed import resolve_seed_configuration


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {"tddi": "ordered_baseline.json", "ddinet": "ordered_ddinet_ewc.json", "mfp": "ordered_mfp_er.json"}


def er_config(backbone, source):
    return load_full_config(ROOT / "configs" / CONFIGS[backbone],
                            overrides={"method": "er", "output_root": source})


def ensemble_path(source, task, split):
    return source / "offline_evaluation" / f"task_{task}" / f"{split}.npz"


def find_er_export(backbone):
    prefix = "er" if backbone == "tddi" else f"er_{backbone}"
    outputs = ROOT / "outputs"
    latest = outputs / f"{prefix}_head_to_tail_full_monitor" / "latest.txt"
    candidates = []
    if latest.is_file():
        pointer = ROOT / latest.read_text().strip() / "output_root.txt"
        if pointer.is_file():
            candidates.append(ROOT / pointer.read_text().strip())
    pattern = f"{prefix}_head_to_tail_fixed_head_full_seed0_*"
    candidates.extend(sorted(outputs.glob(pattern), reverse=True))
    for path in dict.fromkeys(candidates):
        if (path / "full_manifest.json").is_file() and all(
                ensemble_path(path, task, split).is_file() for task in range(8) for split in ("oof", "test")):
            return path.resolve()
    return None


def choose_source(backbone, output, explicit):
    private = (output / "base_er").resolve()
    source = private
    record = output / "source.json"
    if explicit is not None:
        source = explicit.resolve()
    elif record.is_file():
        source = Path(read_json(record)["er_root"])
    elif not private.exists():
        source = find_er_export(backbone) or private
    if source == output or source in output.parents:
        raise ValueError("Choose an OUR output directory outside the source ER run.")
    if source != private and not (source / "full_manifest.json").is_file():
        raise FileNotFoundError(f"Expected a completed ER run directory with full_manifest.json: {source}")
    identity = {"method": "our", "policy": our.POLICY, "backbone": backbone, "er_root": str(source),
                "experiment_seed": 0, "fold_seed": 42, "head_policy": FIXED_HEAD_POLICY,
                "method_sha256": file_hash(our.__file__), "runner_sha256": file_hash(__file__)}
    if record.exists() and read_json(record) != identity:
        raise ValueError(f"Saved OUR experiment uses a different method or ER source. Choose a fresh output: {output}")
    return source, identity


def check_training_assets(backbone, config):
    import torch

    assets = ROOT / "study_assets"
    shard = assets / "source_shard_cache_ordered_seed0_fold42"
    os.environ["CIL_SOURCE_SHARD_CACHE_ROOT"] = str(shard)
    required = [*map(Path, config["inputs"].values()), shard / "manifest.json"]
    required += [Path(config["preprocessing"]["artifact_template"].format(member_id=m)) for m in range(3)]
    if backbone == "tddi":
        os.environ["CIL_COMMON_TASK_CACHE_ROOT"] = str(assets / "common_task_cache_ordered_seed0_fold42")
    else:
        bits = 1024 if backbone == "ddinet" else 2048
        fingerprint = assets / f"{backbone}_fingerprint_cache_morgan{bits}"
        os.environ[f"CIL_{backbone.upper()}_FINGERPRINT_CACHE"] = str(fingerprint)
        required.append(fingerprint / "manifest.json")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ER training assets:\n  " + "\n  ".join(missing))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is needed to train the ER base. A complete ER export can be calibrated on CPU.")


def checked_manifest(source, config):
    manifest = read_json(source / "full_manifest.json")
    expected = {"artifact_kind": MANIFEST_KIND, "method": "er", "model": config["model"],
                "training": config["training"], "experiment_seed": 0, "fold_seed": 42,
                "global_slot_budget": config["global_slot_budget"],
                "task_file_sha256": config["protocol"]["sha256"],
                "preprocessing_policy": config["preprocessing"]["policy"],
                "ranking_policy": config["replay"]["ranking_policy"]}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"ER source mismatch in {key}: {source}")
    tasks = config["tasks"]
    members = manifest["members"]
    if (manifest["protocol"]["name"] != "head_to_tail" or manifest["protocol"]["tasks"] != tasks
            or manifest["study_scope"]["completed_tasks"] != list(range(len(tasks)))
            or [entry["task_id"] for entry in manifest["evaluations"]] != list(range(len(tasks)))
            or [m["member_id"] for m in members] != [0, 1, 2]
            or len({m["run_id"] for m in members}) != 3):
        raise ValueError("Expected a complete head-to-tail ER study with three distinct fold members.")
    for i, member in enumerate(members):
        if (member["validation_fold"] != i or member["memory_budget"] != config["member_budgets"][str(i)]
                or member["member_seed"] != resolve_seed_configuration(0, i).member_seed):
            raise ValueError(f"ER member {i} differs from the locked fold recipe.")
    for task in range(len(tasks)):
        for split in ("oof", "test"):
            path = ensemble_path(source, task, split)
            if not path.is_file():
                raise FileNotFoundError(f"Missing ER predictions: {path}")
    return manifest


def load_split(source, manifest, task, split):
    path = ensemble_path(source, task, split)
    entry = manifest["evaluations"][task]["artifacts"][f"{split}_ensemble"]
    if file_hash(path) != entry["sha256"]:
        raise ValueError(f"Prediction SHA256 differs from the ER manifest: {path}")
    artifact = load_offline_ensemble_artifact(path)
    context = artifact.context
    members = manifest["members"]
    seen = sorted(c for t in manifest["protocol"]["tasks"][:task + 1] for c in t["classes"])
    if (context.method != "er" or context.method_protocol != METHOD_POLICIES["er"]
            or context.task_id != task or context.split != split or context.ensemble_mode != "stratified_3fold"
            or context.experiment_seed != 0 or context.member_ids != (0, 1, 2)
            or context.member_seeds != tuple(m["member_seed"] for m in members)
            or context.source_run_ids != tuple(m["run_id"] for m in members)
            or artifact.raw_class_ids.tolist() != seen or not artifact.member_provenance
            or any(p.task_file_sha256 != manifest["task_file_sha256"]
                   or p.buffer_policy != "reservoir_uniform_v1"
                   or p.preprocessing_policy != manifest["preprocessing_policy"]
                   or p.preprocessing_member_id != m["member_id"] or p.ranking_policy != manifest["ranking_policy"]
                   or p.member_memory_budget != m["memory_budget"] or p.global_memory_budget != manifest["global_slot_budget"]
                   for p, m in zip(artifact.member_provenance, members, strict=True))):
        raise ValueError(f"Wrong ER prediction context: {path}")
    return artifact


def calibrate(source, output, manifest, backbone):
    tasks = manifest["protocol"]["tasks"]
    run_ids = [m["run_id"] for m in manifest["members"]]
    rows, review_files = [], [output / "source.json"]
    for task, spec in enumerate(tasks):
        hashes = manifest["evaluations"][task]["artifacts"]
        freeze = output / f"task_{task}" / "frozen_rule.json"
        binding = {"method": "our", "base_method": "er", "policy": our.POLICY, "backbone": backbone,
                   "task_id": task, "er_run_ids": run_ids, "task_file_sha256": manifest["task_file_sha256"],
                   "oof_sha256": hashes["oof_ensemble"]["sha256"]}
        if not freeze.is_file():
            print(f"[OOF] task={task}, selecting by full validation Macro-F1", flush=True)
            oof = load_split(source, manifest, task, "oof")
            fit = our.fit_oof(oof, spec["classes"])
            del oof
            write_json(freeze, {"binding": binding, **fit})
        frozen = read_json(freeze)
        if frozen["binding"] != binding:
            raise ValueError(f"Saved calibration refers to different ER predictions: {freeze}")
        result = freeze.with_name("test_metrics.json")
        test_binding = {"rule_sha256": file_hash(freeze), "test_sha256": hashes["test_ensemble"]["sha256"]}
        if not result.is_file():
            print(f"[TEST] task={task}, evaluating the frozen rules", flush=True)
            test = load_split(source, manifest, task, "test")
            rules = frozen["rules"]
            # Ablations often select the same rule. Score each decision only once.
            per_rule = {}
            scores = {}
            for name, rule in rules.items():
                key = (rule["group"], rule["within"])
                if key not in per_rule:
                    per_rule[key] = our.class_f1(test, rule)
                scores[name] = float(per_rule[key].mean())
            row = {"task_id": task, "method": "our", "backbone": backbone, "seen_classes": test.class_count,
                   "test_rows": test.row_count, "coverage": 1.0, "full_macro_f1": scores["our"],
                   "er_macro_f1": scores["er"], "delta_vs_er": scores["our"] - scores["er"],
                   "group_only_macro_f1": scores["group_only"], "within_only_macro_f1": scores["within_only"],
                   "group_strength": rules["our"]["group"], "within_strength": rules["our"]["within"],
                   "oof_macro_f1": rules["our"]["oof_macro_f1"]}
            is_new = np.isin(test.raw_class_ids, spec["classes"])
            for name in ("er", "our"):
                rule = rules[name]
                values = per_rule[rule["group"], rule["within"]]
                row[f"{name}_new_macro_f1"] = float(values[is_new].mean())
                row[f"{name}_old_macro_f1"] = float(values[~is_new].mean()) if task else None
            del test
            write_json(result, {"binding": test_binding, "metrics": row})
        saved = read_json(result)
        if saved["binding"] != test_binding:
            raise ValueError(f"Saved result refers to a different frozen rule or test export: {result}")
        rows.append(saved["metrics"])
        review_files.extend((freeze, result))
        print(f"[SAVED] task={task} OUR={rows[-1]['full_macro_f1']:.6f} ER={rows[-1]['er_macro_f1']:.6f}",
              flush=True)
    csv_path = output / "final_results" / "ensemble3_ordered_paper_table.csv"
    stream = io.StringIO()
    fields = ["task_id", "method", "backbone", "full_macro_f1", "er_macro_f1", "delta_vs_er"]
    writer = csv.DictWriter(stream, fieldnames=fields + sorted(set(rows[-1]) - set(fields)))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(csv_path, stream.getvalue())
    archive = output / f"our_{backbone}_head_to_tail_seed0_metrics_review.zip"
    temp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in [csv_path, *review_files]:
            zipped.write(path, path.relative_to(output))
    temp.replace(archive)
    print(f"[COMPLETE] Full test Macro-F1={rows[-1]['full_macro_f1']:.6f}\n[RESULT] {csv_path}\n[ZIP] {archive}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"))
    parser.add_argument("--backbone", choices=CONFIGS, default="tddi")
    parser.add_argument("--er-root", type=Path, help="Completed ER output to reuse read-only")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    output = (args.output_root or ROOT / "outputs" / f"our_{args.backbone}_head_to_tail_seed0").resolve()
    source, identity = choose_source(args.backbone, output, args.er_root)
    config = er_config(args.backbone, source)
    if (source / "full_manifest.json").is_file():
        print(f"[REUSE ER] {source}", flush=True)
        manifest = checked_manifest(source, config)
    else:
        print(f"[TRAIN/RESUME ER] {source}", flush=True)
        check_training_assets(args.backbone, config)
        manifest = None
    if args.action == "check":
        print(f"[OK] OUR {args.backbone}, head-to-tail, seed 0, three folds, output={output}")
        return
    write_json(output / "source.json", identity)
    if manifest is None:
        if execute_full(config) is None:
            raise RuntimeError("All three ER members and their offline predictions are required.")
        manifest = checked_manifest(source, config)
    calibrate(source, output, manifest, args.backbone)


if __name__ == "__main__":
    main()
