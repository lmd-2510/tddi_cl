"""Wave-1 head-diagnostic batch: DDINet head-to-tail, train -> diagnose -> clean.

For every run, in order: train the three members with the exact recipe of
the main-table launcher, diagnose the finished output (validation + test),
copy the small diagnostics into ``results/<run>/``, compare the final test
CIL Macro-F1 with the table, then delete the run's work directory.  A run
whose CIL deviates more than ``TOLERANCE`` from its table value stops the
batch and keeps its output for inspection.

Three waves (``--wave``): ``wave1`` (five runs, measurement only),
``head_logits`` (ER, OPCM task-0 base, MagMax task-0 base, also keeping the
final task's logits under ``results/<run>/head_logits/`` for head studies) and
``features`` (the same three runs, keeping the final model's penultimate
features of train/validation/test under ``results/<run>/features/`` and
running the prototype (NCM) / linear-probe study of ``src.eval.ncm_study`` on
them right after diagnosis; its tables go into the review ZIP).

Driven by ``scripts/run_diagnostic_batch.sh`` (check/start/resume/status/follow/stop);
``CIL_DIAGNOSTIC_WAVE`` selects the wave there (default features).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.shuffled_comparison import (  # noqa: E402
    atomic_text,
    file_hash,
    read_json,
    remove_owned_directory,
    run_process,
    write_json,
)


@dataclass(frozen=True)
class Run:
    name: str
    kind: str                    # "cl" or "merging"
    method: str
    reference: float | None      # table CIL Macro-F1 to reproduce; None = new number
    merging_base: str = "shared_initialization"


# Order chosen by the user: CL first.  Reference values: DDINet head-to-tail
# column of docs/MACRO_F1_METHOD_BACKBONE_COMPARISON.md; OPCM task-0 base from
# the OUR comparison run our_ddinet_head_to_tail_fixed_head_full_seed0_20261202T023014Z.
RUNS = (
    Run("er", "cl", "er", 0.521134),
    Run("ewc", "cl", "ewc", 0.223290),
    Run("task_arithmetic", "merging", "task_arithmetic", 0.202022),
    Run("opcm_task0", "merging", "opcm", 0.20244873724775322, "task0"),
    Run("magmax_task0", "merging", "magmax", None, "task0"),
)
TOLERANCE = 0.01
MEMBERS = (0, 1, 2)


@dataclass(frozen=True)
class Wave:
    name: str
    runs: tuple[Run, ...]
    keep_logits: bool
    keep_features: bool = False
    ncm: bool = False


# wave1: the five-run measurement (no logits kept).  head_logits: the three
# runs chosen for head studies (TA shares OPCM-task0's experts and head; EWC's
# backbone is already broken), keeping final-task logits for post-hoc fixes.
WAVES = {
    "wave1": Wave("wave1", RUNS, keep_logits=False),
    "head_logits": Wave("head_logits", (RUNS[0], RUNS[3], RUNS[4]), keep_logits=True),
    # Stage 2c: same three runs, final-model features for the NCM / linear-probe study.
    "features": Wave("features", (RUNS[0], RUNS[3], RUNS[4]), keep_logits=False, keep_features=True, ncm=True),
}


def default_root(wave: str) -> Path:
    return PROJECT_ROOT / "outputs" / f"diagnostic_{wave}_ddinet_head_to_tail_seed0"


DEFAULT_ROOT = default_root("wave1")
HEAD_LOGITS_DIR = "head_logits"
FEATURES_DIR = "features"
DIAGNOSTIC_FILES = (
    "cil_til_balanced.csv", "old_new_f1.csv", "task_confusion.csv", "merging_ladder.csv",
    "task_head_norms.csv", "task_vector_geometry.csv", "consistency_check.csv", "SUMMARY.md",
)


def paths() -> dict[str, Path]:
    assets = PROJECT_ROOT / "study_assets"
    return {
        "python": Path(sys.executable),
        "config": PROJECT_ROOT / "configs" / "ordered_ddinet_ewc.json",
        "train": PROJECT_ROOT / "data" / "train_extracted.parquet",
        "validation": PROJECT_ROOT / "data" / "validation_extracted.parquet",
        "test": PROJECT_ROOT / "data" / "test_extracted.parquet",
        "feature_cols": assets / "data_schema" / "feature_columns.json",
        "task_file": assets / "task_protocols" / "head_to_tail_tasks.json",
        "fold_assignments": assets / "stratified_3fold_seed42" / "fold_assignments.parquet",
        "fold_manifest": assets / "stratified_3fold_seed42" / "fold_manifest.json",
        "preprocessing_root": assets / "preprocessing_ddinet_seed0_fold42",
        "source_cache": assets / "source_shard_cache_ordered_seed0_fold42",
        "fingerprint_cache": assets / "ddinet_fingerprint_cache_morgan1024",
    }


def required_files() -> list[Path]:
    p = paths()
    files = [p[key] for key in ("config", "train", "validation", "test", "feature_cols", "task_file",
                                "fold_assignments", "fold_manifest")]
    files += [p["preprocessing_root"] / f"member_{m}" / "fold_preprocessing.json" for m in MEMBERS]
    files += [p["source_cache"] / "manifest.json", p["fingerprint_cache"] / "manifest.json"]
    return files


def cl_command(run: Run, output: Path, *, execute: bool) -> list[str]:
    """Same command as scripts/run_ewc_ddinet_head_to_tail_full.sh (full_command)."""

    p = paths()
    command = [
        str(p["python"]), str(PROJECT_ROOT / "src/training/fold_ensemble3_full.py"),
        "--config", str(p["config"]), "--method", run.method,
        "--train", str(p["train"]), "--validation", str(p["validation"]), "--test", str(p["test"]),
        "--feature-cols", str(p["feature_cols"]), "--fold-assignments", str(p["fold_assignments"]),
        "--fold-manifest", str(p["fold_manifest"]), "--task-file", str(p["task_file"]),
        "--preprocessing-root", str(p["preprocessing_root"]), "--output-root", str(output),
        "--device", "cuda", "--python", str(p["python"]),
    ]
    return command + (["--execute"] if execute else [])


def merging_arguments(run: Run, member: int, output: Path) -> list[str]:
    """Same arguments as scripts/run_ddinet_model_merging_full.sh (member_command)."""

    p = paths()
    return [
        "--train", str(p["train"]), "--validation", str(p["validation"]), "--test", str(p["test"]),
        "--feature-cols", str(p["feature_cols"]), "--task-file", str(p["task_file"]),
        "--fold-assignments", str(p["fold_assignments"]), "--fold-manifest", str(p["fold_manifest"]),
        "--fold-preprocessing", str(p["preprocessing_root"] / f"member_{member}" / "fold_preprocessing.json"),
        "--preprocessing-policy", "raw_identity", "--source-shard-cache-root", str(p["source_cache"]),
        "--ddinet-fingerprint-cache", str(p["fingerprint_cache"]), "--variant", "ddinet_multiclass_cil",
        "--member-id", str(member), "--seed", "0", "--fold-seed", "42", "--device", "cuda", "--stop-after-task", "7",
        "--outdir", str(output / f"member_{member}"), "--method", run.method, "--loss-variant", "cross_entropy",
        "--batch-size", "64", "--effective-batch-size", "1024", "--evaluation-batch-size", "512",
        "--epochs", "30", "--patience", "5", "--lr", "0.001", "--weight-decay", "0.0001",
        "--dropout", "0.3", "--activation", "relu", "--norm", "none",
    ]


def configure_environment() -> None:
    p = paths()
    os.environ["CIL_DDINET_FINGERPRINT_CACHE"] = str(p["fingerprint_cache"])
    os.environ["CIL_SOURCE_SHARD_CACHE_ROOT"] = str(p["source_cache"])


def run_by_name(name: str) -> Run:
    for run in RUNS:
        if run.name == name:
            return run
    raise ValueError(f"Unknown run: {name}")


# --------------------------------------------------------------------------- one run (child process)


def train_run(run: Run, output: Path) -> None:
    """Train three members and build the ensemble; resumable at member/expert level."""

    configure_environment()
    if run.kind == "cl":
        subprocess.run(cl_command(run, output, execute=True), cwd=PROJECT_ROOT, check=True)
        return
    from src.training import model_merging_training as merging
    from src.training import train_cil as engine
    from src.training.merging_resume import ResumableExpertTrainer
    from src.training.model_merging_ensemble import build_ensemble

    for member in MEMBERS:
        member_root = output / f"member_{member}"
        summary = member_root / "run_summary.json"
        if summary.is_file() and all((member_root / f"merged/task_{t}/test_predictions.npz").is_file()
                                     for t in range(8)):
            if read_json(summary)["method"] != run.method:
                raise ValueError(f"Completed member {member} belongs to another method.")
            print(f"[RESUME] {run.name} member={member} already complete", flush=True)
            continue
        args = engine.parse_args(merging_arguments(run, member, output))
        if run.merging_base != "shared_initialization":
            # No CLI flag on purpose: train_cil.py is hashed into the CL
            # checkpoint contract, so the batch sets the base directly.
            args.merging_base = run.merging_base
        trainer = ResumableExpertTrainer(merging._train_expert, member_root)
        merging.run_model_merging_member(args, engine=engine, expert_trainer=trainer)
    build_ensemble(output, method=run.method)


def final_cil(run: Run, output: Path) -> float:
    """The packaged final test CIL Macro-F1 (task 7, ensemble of three members)."""

    if run.kind == "cl":
        report = read_json(output / "offline_evaluation" / "task_7" / "test_threshold_report.json")
        if report["task_id"] != 7 or len(report["raw_class_ids"]) != 178:
            raise ValueError("Final CL test report identity mismatch.")
        return float(report["full_set"]["macro_f1"])
    summary = read_json(output / "ensemble_summary.json")
    if summary["final_task"] != 7 or summary["members"] != [0, 1, 2] or summary["method"] != run.method:
        raise ValueError("Final merging ensemble identity mismatch.")
    if summary.get("merging_base", "shared_initialization") != run.merging_base:
        raise ValueError("Merging ensemble was built with another base.")
    return float(summary["final_macro_f1"])


def _store_complete(directory: Path) -> bool:
    meta = directory / "meta.json"
    if not meta.is_file():
        return False
    files = read_json(meta)["files"]
    return bool(files) and all((directory / name).is_file() for name in files)


NCM_FILES = ("ncm_selected.csv", "ncm_task_f1.csv", "ncm_consistency.csv", "NCM_SUMMARY.md")


def ncm_complete(directory: Path) -> bool:
    return all((directory / name).is_file() for name in NCM_FILES)


def diagnostics_complete(directory: Path, *, keep_logits: bool = False, keep_features: bool = False) -> bool:
    archive = next(iter(directory.glob("*_diagnostics.zip")), None) if directory.is_dir() else None
    if archive is None or not all((directory / name).is_file() for name in DIAGNOSTIC_FILES):
        return False
    try:
        with zipfile.ZipFile(archive) as zipped:
            if not (set(DIAGNOSTIC_FILES) <= set(zipped.namelist()) and zipped.testzip() is None):
                return False
    except zipfile.BadZipFile:
        return False
    if keep_logits and not _store_complete(directory / HEAD_LOGITS_DIR):
        return False
    if keep_features and not _store_complete(directory / FEATURES_DIR):
        return False
    return True


# --------------------------------------------------------------------------- batch (parent process)


def _plan(wave: Wave) -> dict:
    plan = {"wave": 1 if wave.name == "wave1" else wave.name, "backbone": "ddinet", "protocol": "head_to_tail",
            "seed": 0, "fold_seed": 42, "tolerance": TOLERANCE, "runs": [asdict(run) for run in wave.runs],
            "task_file_sha256": file_hash(paths()["task_file"]), "config_sha256": file_hash(paths()["config"])}
    if wave.keep_logits:
        plan["keep_logits"] = True       # wave1's plan stays byte-identical to its saved state
    if wave.keep_features:
        plan["keep_features"] = True
    if wave.ncm:
        plan["ncm"] = True
    return plan


def _child(root: Path, action: str, run: Run, log: Path, wave: Wave, execute=None) -> None:
    command = [sys.executable, "-u", str(Path(__file__).resolve()), action, "--root", str(root), "--run", run.name,
               "--wave", wave.name]
    (execute or run_process)(command, log)


def process_run(root: Path, run: Run, state: dict, *, accept_deviation: set[str], wave: Wave = WAVES["wave1"],
                execute=None) -> None:
    home = root / "work" / run.name
    output = home / "output"
    record = state["results"].setdefault(run.name, {"status": "pending"})
    state.update(current=run.name, status="running", error=None)
    write_json(root / "state.json", state)

    if not output.joinpath("ensemble_summary.json").is_file() and not (
            output / "offline_evaluation" / "task_7" / "test_threshold_report.json").is_file():
        print(f"[TRAIN] {run.name}; log={home / 'train.log'}", flush=True)
        _child(root, "_train", run, home / "train.log", wave, execute)
    cil = final_cil(run, output)
    if not math.isfinite(cil) or not 0 <= cil <= 1:
        raise ValueError(f"Invalid final Macro-F1 for {run.name}: {cil}")
    record.update(cil_macro_f1=cil, reference=run.reference)

    diagnostics = output / "diagnostics"
    if not diagnostics_complete(diagnostics, keep_logits=wave.keep_logits, keep_features=wave.keep_features):
        if diagnostics.exists():
            remove_owned_directory(diagnostics, output)   # interrupted while writing
        print(f"[DIAGNOSE] {run.name}; log={home / 'diagnose.log'}", flush=True)
        _child(root, "_diagnose", run, home / "diagnose.log", wave, execute)
    if not diagnostics_complete(diagnostics, keep_logits=wave.keep_logits, keep_features=wave.keep_features):
        raise RuntimeError(f"Diagnostics for {run.name} are incomplete.")
    if wave.ncm and not ncm_complete(diagnostics):
        print(f"[NCM] {run.name}; log={home / 'ncm.log'}", flush=True)
        _child(root, "_ncm", run, home / "ncm.log", wave, execute)
        if not ncm_complete(diagnostics):
            raise RuntimeError(f"NCM study for {run.name} is incomplete.")
    destination = root / "results" / run.name
    if destination.exists():
        remove_owned_directory(destination, root / "results")
    shutil.copytree(diagnostics, destination)
    write_json(destination / "run_result.json", {**asdict(run), "cil_macro_f1": cil})

    deviation = None if run.reference is None else abs(cil - run.reference)
    record.update(deviation=deviation)
    if deviation is not None and deviation > TOLERANCE and run.name not in accept_deviation:
        record.update(status="deviation")
        state.update(status="stopped", error=(
            f"{run.name}: CIL {cil:.6f} deviates {deviation:.6f} from the table value {run.reference:.6f} "
            f"(> {TOLERANCE}). Output kept at {output}. Inspect it; to accept and continue use "
            f"'resume --accept-deviation {run.name}'."))
        write_json(root / "state.json", state)
        print(f"[STOP] {state['error']}", flush=True)
        raise SystemExit(3)
    record.update(status="done", accepted_deviation=run.name in accept_deviation and deviation is not None
                  and deviation > TOLERANCE)
    write_json(root / "state.json", state)
    remove_owned_directory(home, root / "work")
    print(f"[DONE] {run.name} cil={cil:.6f}"
          + ("" if deviation is None else f" deviation={deviation:.6f}") + " work directory removed", flush=True)


def run_batch(root: Path, *, wave: Wave = WAVES["wave1"], accept_deviation: set[str] = frozenset(),
              execute=None) -> Path:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "state.json"
    state = read_json(state_path) if state_path.exists() else {"plan": _plan(wave), "results": {}}
    if state["plan"] != _plan(wave):
        raise ValueError("Saved progress belongs to a different batch plan (runs, task file or recipe changed).")
    try:
        for run in wave.runs:
            if state["results"].get(run.name, {}).get("status") == "done":
                continue
            process_run(root, run, state, accept_deviation=set(accept_deviation), wave=wave, execute=execute)
        # Mark complete first so the state.json packed into the review ZIP is final.
        state.update(status="complete", current=None, error=None)
        write_json(state_path, state)
        archive = render(root, state, wave)
        print(f"[COMPLETE] {len(wave.runs)}/{len(wave.runs)} runs. Send this file: {archive}", flush=True)
        return archive
    except SystemExit:
        raise
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(state_path, state)
        print(f"[STOP] {state.get('current')}: {error}; fix it, then use resume", flush=True)
        raise


def render(root: Path, state: dict, wave: Wave = WAVES["wave1"]) -> Path:
    import pandas as pd

    rows, ladder, heads, shares, ncm = [], [], [], [], []
    for run in wave.runs:
        result = root / "results" / run.name
        if wave.ncm:
            ncm.append(pd.read_csv(result / "ncm_selected.csv").assign(run=run.name))
        summary = pd.read_csv(result / "cil_til_balanced.csv")
        rows.append(summary[summary.task == 7].assign(run=run.name))
        ladder_file = result / "merging_ladder.csv"
        if ladder_file.read_text(encoding="utf-8").strip():
            frame = pd.read_csv(ladder_file)
            ladder.append(frame[frame.task == 7].assign(run=run.name))
        head = pd.read_csv(result / "task_head_norms.csv")
        head = head[head.boundary == 7].groupby(["split", "task"])[
            ["mean_head_row_norm", "mean_head_bias", "own_max_logit", "rival_max_logit", "rival_task_0_share"]
        ].mean().reset_index().assign(run=run.name)
        heads.append(head)
        confusion = pd.read_csv(result / "task_confusion.csv")
        confusion = confusion[confusion.task == 7]
        share = (confusion.groupby(["split", "predicted_task"])["count"].sum()
                 / confusion.groupby("split")["count"].sum()).unstack("predicted_task")
        share.columns = [f"task_{int(c)}" for c in share.columns]
        shares.append(share.reset_index().assign(run=run.name))
    reproduction = pd.DataFrame([{
        "run": run.name, "reference": run.reference,
        "cil_macro_f1": state["results"][run.name]["cil_macro_f1"],
        "deviation": state["results"][run.name]["deviation"],
        "tolerance": TOLERANCE,
        "status": "new_number" if run.reference is None else (
            "ok" if state["results"][run.name]["deviation"] <= TOLERANCE else "accepted_deviation"),
    } for run in wave.runs])
    reproduction.to_csv(root / "reproduction_check.csv", index=False)

    def table(frames, columns):
        frame = pd.concat(frames, ignore_index=True)[columns]
        stream = io.StringIO()
        stream.write("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n")
        for values in frame.itertuples(index=False):
            stream.write("| " + " | ".join("—" if v is None or (isinstance(v, float) and math.isnan(v))
                                            else f"{v:.4f}" if isinstance(v, float) else str(v)
                                            for v in values) + " |\n")
        return stream.getvalue()

    lines = [
        f"# Head diagnostics ({wave.name}) — DDINet head-to-tail, seed 0", "",
        "Task 7 (178 classes). Test: mean of the three members. Validation: out-of-fold. "
        "Choose head fixes on validation; report on test.", "",
    ]
    if wave.keep_logits:
        lines += [f"Final-task logits and head statistics are kept on the server in "
                  f"`results/<run>/{HEAD_LOGITS_DIR}/` (not in this ZIP).", ""]
    if wave.keep_features:
        lines += [f"Final-model features (train/validation/test) are kept on the server in "
                  f"`results/<run>/{FEATURES_DIR}/` (not in this ZIP).", ""]
    lines += [
        "## Reproduction check (test CIL vs table)", "",
        table([reproduction], ["run", "reference", "cil_macro_f1", "deviation", "status"]), "",
        "## CIL / TIL / head-balanced Macro-F1", "",
        table(rows, ["run", "split", "cil_macro_f1", "til_macro_f1", "balanced_macro_f1",
                     "til_minus_cil", "balanced_minus_cil"]), "",
        "## Share of samples predicted into each task (CIL)", "",
        table(shares, ["run", "split", *[f"task_{t}" for t in range(8)]]), "",
        "## Head per task (mean over members)", "",
        table(heads, ["run", "split", "task", "mean_head_row_norm", "mean_head_bias", "own_max_logit",
                      "rival_max_logit", "rival_task_0_share"]), "",
    ]
    if ladder:
        lines += ["## Expert ladder (merging runs)", "",
                  table(ladder, ["run", "split", "a_expert_til", "b_merged_til", "c_experts_cil", "d_merged_cil"]), ""]
    if ncm:
        lines += ["## Prototype (NCM) / linear-probe study on final-model features", "",
                  "Same frozen features, different classifier. oracle=True uses every task's train data (not "
                  "allowed in CIL): feature quality only. Tail = tasks 4-7. Details: results/<run>/NCM_SUMMARY.md.", "",
                  table(ncm, ["run", "method", "oracle", "params", "validation_cil", "test_cil", "test_til",
                              "test_tail_f1"]), ""]
    lines.append("Per-run details: results/<run>/SUMMARY.md and CSV files.")
    atomic_text(root / "SUMMARY.md", "\n".join(lines) + "\n")
    archive = root / f"{root.name}_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name in ("SUMMARY.md", "reproduction_check.csv", "state.json"):
            zipped.write(root / name, name)
        for run in wave.runs:
            for path in sorted((root / "results" / run.name).iterdir()):
                if path.suffix in {".csv", ".md", ".json"}:
                    zipped.write(path, f"results/{run.name}/{path.name}")
    return archive


# --------------------------------------------------------------------------- CLI


def check(root: Path, wave: Wave = WAVES["wave1"]) -> None:
    missing = [str(path) for path in required_files() if not path.is_file()]
    if missing:
        raise SystemExit("[STOP] Missing inputs (run the launcher's check, which prepares them):\n  "
                         + "\n  ".join(missing))
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("[STOP] CUDA unavailable")
    free, total = torch.cuda.mem_get_info()
    print(f"[OK] CUDA {torch.cuda.get_device_name(0)} free={free / 1024**3:.2f} GiB total={total / 1024**3:.2f} GiB")
    configure_environment()
    from src.training import train_cil as engine
    for run in wave.runs:
        if run.kind == "cl":
            subprocess.run(cl_command(run, root / "_check" / run.name, execute=False), cwd=PROJECT_ROOT,
                           check=True, stdout=subprocess.DEVNULL)
        else:
            for member in MEMBERS:
                engine.parse_args(merging_arguments(run, member, root / "_check" / run.name))
        print(f"[OK] {run.name}: recipe validated (no training)")
    shutil.rmtree(root / "_check", ignore_errors=True)
    print(f"[CHECK] wave={wave.name}: {len(wave.runs)} runs ready: " + " -> ".join(run.name for run in wave.runs))


def status(root: Path, wave: Wave = WAVES["wave1"]) -> None:
    state_path = root / "state.json"
    if not state_path.exists():
        print("[PENDING] No saved progress yet.")
        return
    state = read_json(state_path)
    done = sum(1 for record in state["results"].values() if record.get("status") == "done")
    print(f"status={state.get('status')} done={done}/{len(wave.runs)} current={state.get('current')}")
    for run in wave.runs:
        record = state["results"].get(run.name, {})
        extra = ""
        if "cil_macro_f1" in record:
            extra = f" cil={record['cil_macro_f1']:.6f}"
            if record.get("deviation") is not None:
                extra += f" deviation={record['deviation']:.6f}"
        print(f"  {run.name:16s} {record.get('status', 'pending')}{extra}")
    if state.get("error"):
        print(f"[ERROR] {state['error']}")
    current = state.get("current")
    if current and state.get("status") in {"running", "failed", "stopped"}:
        home = root / "work" / current
        print(f"[LOGS] {home / 'train.log'}  {home / 'diagnose.log'}")
    archive = root / f"{root.name}_review.zip"
    if archive.is_file():
        print(f"[RESULT] {archive}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "status", "_train", "_diagnose", "_ncm"))
    parser.add_argument("--wave", choices=sorted(WAVES), default="wave1")
    parser.add_argument("--root", type=Path, default=None, help="Default: outputs/diagnostic_<wave>_ddinet_...")
    parser.add_argument("--run", choices=[run.name for run in RUNS])
    parser.add_argument("--accept-deviation", action="append", default=[], choices=[run.name for run in RUNS])
    args = parser.parse_args(argv)
    wave = WAVES[args.wave]
    root = (args.root or default_root(wave.name)).resolve()
    if args.action == "check":
        root.mkdir(parents=True, exist_ok=True)
        check(root, wave)
    elif args.action == "status":
        status(root, wave)
    elif args.action == "run":
        run_batch(root, wave=wave, accept_deviation=set(args.accept_deviation))
    else:
        if args.run is None:
            parser.error(f"{args.action} requires --run")
        run = run_by_name(args.run)
        if run not in wave.runs:
            parser.error(f"Run {run.name} is not part of wave {wave.name}.")
        output = root / "work" / run.name / "output"
        if args.action == "_train":
            train_run(run, output)
        elif args.action == "_ncm":
            from src.eval import ncm_study
            ncm_study.main([str(output / "diagnostics"), "--name", run.name, "--device", "cuda"])
        else:
            from src.eval import diagnose_run
            diagnose_run.main([str(output), "--device", "cuda", *(["--keep-logits"] if wave.keep_logits else []),
                               *(["--keep-features"] if wave.keep_features else [])])


if __name__ == "__main__":
    main()
