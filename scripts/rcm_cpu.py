"""RCM on CPU threads: one member per job (members in parallel), then a final aggregation job.

Same code path as ``src/training/rcm.py`` (``run_member`` / ``run_protocol``); only the device is
switched to CPU through the runner's existing ``device`` override and the CUDA requirement of
``rcm.py run`` is skipped.  rcm.py, train_cil.py and the configs are untouched.  Each protocol gets its
own root (default ``outputs/rcm_cpu/<protocol>``), separate from the GPU run's ``outputs/rcm_tddi_seed0``.

    # one job per member (run all three at once), per protocol
    python scripts/rcm_cpu.py --protocol shuffled --member 0
    # after the three members are done: ensembles + new head for the 4 branches, RCM_RESULTS.md
    python scripts/rcm_cpu.py --protocol shuffled --aggregate

``--balanced`` runs RCM-B (class-balanced input Gram, ``src/training/rcm_balanced.py``) instead of RCM, in
``outputs/rcm_balanced_cpu/<protocol>``; pass it to every member job and to the aggregate job.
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


def _cpu_setup(threads):
    if threads:
        # Inherited by any subprocess; torch reads them at import.
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = str(threads)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _member_config(rcm, protocol, root):
    """The exact config run_protocol builds (same recipe file), with device=cpu."""

    from src.training import train_cil as engine
    from src.training.fold_ensemble3_full import load_full_config

    table = rcm.table
    table.configure_environment(protocol)
    home = Path(root) / "work" / protocol
    output = home / "output"
    recipe = table.table_recipe(protocol, "tddi", rcm._TRAINING_METHOD, output)
    recipe_path = home / "recipe.json"
    if recipe_path.exists():
        if rcm.read_json(recipe_path) != recipe:
            raise ValueError("Saved RCM recipe differs from the requested run.")
    else:
        rcm.write_json(recipe_path, recipe)
    config = load_full_config(recipe_path, overrides=table.config_overrides(rcm._TRAINING_METHOD, output))
    return engine, config, output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", choices=("head_to_tail", "shuffled"), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--member", type=int, choices=(0, 1, 2), help="train one member's chain")
    mode.add_argument("--aggregate", action="store_true", help="ensemble + head once all members are done")
    parser.add_argument("--balanced", action="store_true", help="RCM-B: class-balanced Gram (own default root)")
    parser.add_argument("--root", type=Path, default=None,
                        help="default: outputs/rcm_cpu/<protocol> (outputs/rcm_balanced_cpu/<protocol> with --balanced)")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None)
    args = parser.parse_args(argv)
    _cpu_setup(args.threads)

    import torch
    from src.training import rcm

    if args.threads:
        torch.set_num_threads(args.threads)
    base = "outputs/rcm_balanced_cpu" if args.balanced else "outputs/rcm_cpu"
    root = (args.root or PROJECT_ROOT / base / args.protocol).resolve()
    if root == rcm.DEFAULT_ROOT.resolve():
        parser.error("--root must differ from the GPU run's root")
    plan = rcm.plan
    if args.balanced:
        from src.training import rcm_balanced

        rcm_balanced.install()
        plan = rcm_balanced.plan
    original = rcm.table.config_overrides
    rcm.table.config_overrides = lambda method, output: {**original(method, output), "device": "cpu"}

    start = time.monotonic()
    stamp = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    if args.member is not None:
        print(f"[RCM CPU] {args.protocol} member={args.member} threads={args.threads} root={root} start={stamp}",
              flush=True)
        engine, config, output = _member_config(rcm, args.protocol, root)
        member_args = rcm.member_arguments(engine, config, args.member, rcm.table.asset_paths(args.protocol)["source"])
        if (output / "chain" / f"member_{args.member}" / "done.json").is_file():
            print(f"[RCM CPU] member={args.member} already complete", flush=True)
        else:
            rcm.run_member(member_args, engine=engine, output=output)
        print(f"[RCM CPU] member={args.member} done in {(time.monotonic() - start) / 3600:.2f} h", flush=True)
        return

    print(f"[RCM CPU] {args.protocol} aggregate root={root} start={stamp}", flush=True)
    missing = [m for m in range(3) if not (root / "work" / args.protocol / "output/chain" / f"member_{m}" / "done.json").is_file()]
    if missing:
        raise SystemExit(f"Members {missing} are not complete yet; aggregate after all three member jobs finish.")
    rcm.run_protocol(root, args.protocol)
    result = rcm.read_json(root / "work" / args.protocol / "result.json")
    state = {"plan": plan(), "results": {args.protocol: result}, "status": "complete", "device": "cpu"}
    rcm.write_json(root / "state.json", state)
    rcm.render_results(root, state)
    for branch in rcm.BRANCHES:
        row = result["branches"][branch]
        print(f"  {branch:8s} head={row['head_test_macro_f1']:.6f} raw={row['raw_test_macro_f1']:.6f} "
              f"tau=({row.get('tau_norm')}, {row.get('tau_la')})", flush=True)
    print(f"[RCM CPU] results: {root / 'RCM_RESULTS.md'} ; zip: {root / 'rcm_review.zip'}", flush=True)


if __name__ == "__main__":
    main()
