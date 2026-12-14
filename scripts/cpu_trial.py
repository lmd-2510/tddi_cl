"""CPU trial: rerun ONE already-finished table cell on CPU in a separate root, then compare.

Goal: measure how long a full three-member run takes on CPU threads and how far its
Macro-F1 lands from the GPU result already saved in the main table.  The main table root
(outputs/full_table_newhead_seed0) is only read, never written.  Configs and train_cil.py are
untouched: the device is switched through the runner's existing ``device`` override.

    srun/sbatch ... .venv/bin/python scripts/cpu_trial.py --protocol shuffled --backbone ddinet --method er
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None):
    from src.training import full_table as ft

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", choices=ft.PROTOCOLS, default="shuffled")
    parser.add_argument("--backbone", choices=ft.BACKBONES, default="ddinet")
    parser.add_argument("--method", choices=ft.METHODS, default="er")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "outputs/cpu_trial")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None,
                        help="CPU threads (default: SLURM_CPUS_PER_TASK)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if root == ft.DEFAULT_ROOT.resolve():
        parser.error("--root must not be the main table root")

    if args.threads:
        # Inherited by the member training subprocesses.
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = str(args.threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    original = ft.config_overrides
    ft.config_overrides = lambda method, output: {**original(method, output), "device": "cpu"}

    key = ft.key_of(args.protocol, args.backbone, args.method)
    print(f"[CPU TRIAL] {key} threads={args.threads} root={root} start={dt.datetime.now():%Y-%m-%d %H:%M:%S}",
          flush=True)
    print(f"[CPU TRIAL] per-run log: {root / 'work' / key / 'output'}", flush=True)
    start = time.monotonic()
    ft.run_combo(root, args.protocol, args.backbone, args.method)
    hours = (time.monotonic() - start) / 3600
    result = ft.read_json(root / "work" / key / "result.json")

    saved = ft.read_json(ft.DEFAULT_ROOT / "state.json")["results"].get(key)
    print(f"[CPU TRIAL] done in {hours:.2f} h", flush=True)
    for field in ("head_test_macro_f1", "raw_test_macro_f1", "head_validation_macro_f1", "raw_validation_macro_f1"):
        cpu = result[field]
        if saved is None:
            print(f"  {field}: cpu={cpu:.6f} (no GPU result saved for this cell)")
        else:
            print(f"  {field}: cpu={cpu:.6f} gpu={saved[field]:.6f} diff={cpu - saved[field]:+.6f}")
    print(f"  tau: cpu=({result.get('tau_norm')}, {result.get('tau_la')})"
          + ("" if saved is None else f" gpu=({saved.get('tau_norm')}, {saved.get('tau_la')})"))


if __name__ == "__main__":
    main()
