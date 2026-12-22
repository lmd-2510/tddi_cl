"""RCM + proxy-pair covariance (S1) + bounded merge step (S3), both protocols, TDDI, 3 members.

Why
---
The baseline RCM run (``outputs/rcm_tddi_seed0``) passed on shuffled (0.311 vs MagMax 0.243) but
missed head-to-tail (0.556 vs OPCM 0.590), and its per-boundary diagnostics show the merge
*amplifies* the expert update 15-33x in the first Linear layer: the 3780 pair features are sparse,
so one task leaves many input directions with almost no variance and ``C (S + C + lambda I)^-1``
blows up there.  Two changes:

S1 proxy-pair covariance
    ``C <- (C + gamma * C_proxy) / (1 + gamma)``, where ``C_proxy`` is measured on random ordered
    drug pairs rebuilt from the per-drug descriptor table (``src.data.drug_descriptors``).  Those
    inputs are free and unlabeled, so the run stays exemplar-free, and they cover the input space
    far better than a single task, which removes the near-null directions at the source.  The trace
    normalisation keeps ``C`` weighted exactly as in the baseline, so ``gamma = 0`` is the baseline.

S3 bounded merge step
    After the projection, rescale it so ``|kept update| <= tau * |expert update|`` per layer.  A
    safety net, not the cure: the pre-clamp ratio is still recorded, and the log reports how often
    the clamp fires, so S1's effect can be told apart from S3's.

Nothing in ``rcm.py``, ``train_cil.py`` or the configs is edited: the two merge primitives are
replaced on the imported module, which keeps the baseline run reproducible.

    python scripts/build_drug_descriptor_table.py     # once
    bash scripts/run_rcm2.sh check                    # data + CUDA + proxy pairs, no training
    bash scripts/run_rcm2.sh start                    # head-to-tail, then shuffled
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.data.drug_descriptors import build_proxy_pairs  # noqa: E402
from src.training import rcm  # noqa: E402
from src.training.shuffled_comparison import read_json, run_process  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "outputs/rcm2_tddi_seed0"
DESCRIPTOR_TABLE = PROJECT_ROOT / "study_assets/drug_descriptor_table"
GAMMA = 1.0          # proxy weight: 0 = baseline RCM, 1 = half real / half proxy geometry
TAU = 1.0            # bounded step: kept update norm <= TAU * expert update norm (None = off)
PROXY_PAIRS = 30_000
PROXY_SEED = 20261215

# Baseline RCM (outputs/rcm_tddi_seed0), new head: printed next to the 54-run table bars.
BASELINE = {"head_to_tail": 0.555855, "shuffled": 0.311499}

_PROXY = None        # the running member's proxy inputs, set by the patched run_member
_ACTIVE = {}         # this invocation's settings; forwarded to the training subprocess (see execute_protocol)
_CLAMPS = {"fired": 0, "total": 0, "max_ratio": 0.0}
_ORIGINALS = {}      # rcm's untouched primitives, captured once


def _log(message):
    print(f"[RCM2] {message}", flush=True)


def assert_no_test_drugs(table=DESCRIPTOR_TABLE):
    """Refuse a descriptor table built from the test split (unlabeled, but still test inputs).

    A missing manifest is left to ``build_proxy_pairs``, which reports it.
    """

    path = Path(table) / "manifest.json"
    if path.is_file() and "test" in read_json(path).get("splits", []):
        raise RuntimeError(
            f"{table} was built with the test split; rebuild it from train+validation: "
            "python scripts/build_drug_descriptor_table.py --force")


def settings(args=None):
    if args is None:
        return {"gamma": GAMMA, "tau": TAU, "proxy_pairs": PROXY_PAIRS, "proxy_seed": PROXY_SEED}
    return {"gamma": args.gamma, "tau": args.tau, "proxy_pairs": args.proxy_pairs, "proxy_seed": args.proxy_seed}


# --------------------------------------------------------------------------- patches


def install(gamma=GAMMA, tau=TAU, proxy_pairs=PROXY_PAIRS, proxy_seed=PROXY_SEED,
            table=DESCRIPTOR_TABLE, reference=True):
    """Replace ``rcm``'s covariance and merge-step primitives in this process."""

    from src.data.ddi_dataset import load_feature_columns

    if not _ORIGINALS:
        _ORIGINALS.update(input_covariances=rcm.input_covariances, covariance_merge=rcm.covariance_merge,
                          run_member=rcm.run_member, rcm_merge=rcm.rcm_merge,
                          REFERENCE={k: dict(v) for k, v in rcm.REFERENCE.items()})
    base_covariances, base_merge, base_run_member, base_rcm_merge = (
        _ORIGINALS["input_covariances"], _ORIGINALS["covariance_merge"],
        _ORIGINALS["run_member"], _ORIGINALS["rcm_merge"])

    def blended_covariances(model, values, names, *, device, batch_size=rcm.COV_BATCH):
        real = base_covariances(model, values, names, device=device, batch_size=batch_size)
        if _PROXY is None or gamma == 0:
            return real
        proxy = base_covariances(model, _PROXY, names, device=device, batch_size=batch_size)
        return {name: (real[name] + gamma * proxy[name]) / (1.0 + gamma) for name in real}

    def bounded_merge(old, expert, c_new, s_old=None, *, lambda_rel=rcm.LAMBDA_REL, device="cpu"):
        merged, ratio = base_merge(old, expert, c_new, s_old, lambda_rel=lambda_rel, device=device)
        _CLAMPS["total"] += 1
        _CLAMPS["max_ratio"] = max(_CLAMPS["max_ratio"], ratio)
        if tau is not None and ratio > tau:
            # merged = old + projected; shrink the projection only, never the starting point.
            start = old.to(dtype=merged.dtype, device=merged.device)
            merged = start + (merged - start) * (tau / ratio)
            _CLAMPS["fired"] += 1
        return merged, ratio

    def logged_rcm_merge(previous, expert, c_new, s_old, **kwargs):
        before = dict(_CLAMPS)
        result = base_rcm_merge(previous, expert, c_new, s_old, **kwargs)
        fired, total = _CLAMPS["fired"] - before["fired"], _CLAMPS["total"] - before["total"]
        _log(f"task={kwargs.get('task_id')} merge: clamped {fired}/{total} layers "
             f"(max pre-clamp ratio {_CLAMPS['max_ratio']:.2f})")
        _CLAMPS["max_ratio"] = 0.0
        return result

    def proxy_run_member(args, *, engine, output):
        global _PROXY
        if gamma == 0:
            return base_run_member(args, engine=engine, output=output)
        assert_no_test_drugs(table)
        columns = load_feature_columns(args.feature_cols)
        _PROXY, drugs = build_proxy_pairs(table, columns, args.fold_preprocessing,
                                          count=proxy_pairs, seed=proxy_seed + 1000 * int(args.member_id))
        _log(f"member={args.member_id}: {len(_PROXY)} proxy pairs from {drugs} drugs, gamma={gamma}, tau={tau}")
        try:
            return base_run_member(args, engine=engine, output=output)
        finally:
            _PROXY = None

    rcm.input_covariances = blended_covariances
    rcm.covariance_merge = bounded_merge
    rcm.rcm_merge = logged_rcm_merge
    rcm.run_member = proxy_run_member
    if reference:
        for protocol, value in BASELINE.items():
            rcm.REFERENCE[protocol] = {"RCM baseline (gamma=0, no clamp)": value,
                                       **_ORIGINALS["REFERENCE"][protocol]}


def uninstall():
    """Restore ``rcm``'s own primitives (tests; a fresh process never needs this)."""

    global _PROXY
    if not _ORIGINALS:
        return
    for name in ("input_covariances", "covariance_merge", "run_member", "rcm_merge"):
        setattr(rcm, name, _ORIGINALS[name])
    rcm.REFERENCE.clear()
    rcm.REFERENCE.update({k: dict(v) for k, v in _ORIGINALS["REFERENCE"].items()})
    _PROXY = None
    _CLAMPS.update(fired=0, total=0, max_ratio=0.0)


def plan(args=None):
    return {**rcm.plan(), "kind": "rcm2_proxy_covariance_bounded_step_v1", **settings(args)}


# --------------------------------------------------------------------------- batch


def forwarded_flags():
    """The CLI settings of this invocation, for the training subprocess (it re-installs the patches).

    Without this the subprocess would train with the defaults and ignore e.g. ``--tau -1``.
    """

    active = {**settings(), **_ACTIVE}
    tau = -1.0 if active["tau"] is None else active["tau"]
    return ["--gamma", str(active["gamma"]), "--tau", str(tau),
            "--proxy-pairs", str(active["proxy_pairs"]), "--proxy-seed", str(active["proxy_seed"])]


def execute_protocol(root, protocol):
    """One protocol in its own process, so the patches apply to the training subprocess too."""

    home = Path(root) / "work" / protocol
    if not (home / "result.json").exists():
        run_process([sys.executable, str(Path(__file__).resolve()), "_protocol", "--root", str(root),
                     "--protocol", protocol, *forwarded_flags()], home / "monitor/main.log")
    result = read_json(home / "result.json")
    if result.get("protocol") != protocol or result.get("task_id") != rcm.FINAL_TASK:
        raise ValueError("RCM2 result identity mismatch.")
    return result


def check(root, args):
    """Data, recipes, CUDA and proxy pairs of every member; no training is started."""

    from src.training import train_cil as engine
    from src.training.fold_ensemble3_full import load_full_config
    from src.data.ddi_dataset import load_feature_columns

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if not (DESCRIPTOR_TABLE / "manifest.json").is_file():
        raise RuntimeError(f"Missing {DESCRIPTOR_TABLE}; run scripts/build_drug_descriptor_table.py first")
    assert_no_test_drugs()
    for protocol in rcm.PROTOCOLS:
        rcm.prepare_protocol(root, protocol)
        output = root / "work" / protocol / "output"
        path = root / f"check_recipe_{protocol}.json"
        rcm.write_json(path, rcm.table.table_recipe(protocol, "tddi", rcm._TRAINING_METHOD, output))
        config = load_full_config(path, overrides=rcm.table.config_overrides(rcm._TRAINING_METHOD, output))
        source = rcm.table.asset_paths(protocol)["source"]
        for member in range(3):
            member_args = rcm.member_arguments(engine, config, member, source)
            columns = load_feature_columns(member_args.feature_cols)
            proxy, drugs = build_proxy_pairs(DESCRIPTOR_TABLE, columns, member_args.fold_preprocessing,
                                             count=min(args.proxy_pairs, 2048),
                                             seed=args.proxy_seed + 1000 * member)
            block = proxy[0:64]
            _log(f"{protocol} member={member}: proxy block {block.shape} "
                 f"mean={block.mean():.4f} std={block.std():.4f} from {drugs} drugs")
        path.unlink()
    free, total = torch.cuda.mem_get_info()
    _log(f"[CHECK] TDDI assets of both protocols, recipes, proxy pairs and CUDA ok "
         f"(GPU free {free / 2**30:.1f}/{total / 2**30:.1f} GB); settings={settings(args)}; no training started")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "check", "run", "status", "_protocol"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--protocol", choices=rcm.PROTOCOLS)
    parser.add_argument("--gamma", type=float, default=GAMMA, help="proxy covariance weight (0 = baseline RCM)")
    parser.add_argument("--tau", type=float, default=TAU, help="bounded merge step; negative disables the clamp")
    parser.add_argument("--proxy-pairs", type=int, default=PROXY_PAIRS)
    parser.add_argument("--proxy-seed", type=int, default=PROXY_SEED)
    parser.add_argument("--min-available-gb", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=rcm.table.MAX_RETRIES)
    args = parser.parse_args(argv)
    if args.tau is not None and args.tau < 0:
        args.tau = None
    root = args.root.resolve()
    if root == rcm.DEFAULT_ROOT.resolve():
        parser.error("--root must differ from the baseline RCM root")
    _ACTIVE.update(settings(args))
    install(gamma=args.gamma, tau=args.tau, proxy_pairs=args.proxy_pairs, proxy_seed=args.proxy_seed)

    if args.action == "status":
        state = read_json(root / "state.json")
        print(f"status={state['status']} completed={len(state['results'])}/{len(rcm.PROTOCOLS)} "
              f"current={state['current']} settings={ {k: state['plan'].get(k) for k in settings()} }")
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
        rcm.run_protocol(root, args.protocol)
    elif args.action in {"prepare", "check"}:
        root.mkdir(parents=True, exist_ok=True)
        if args.action == "prepare":
            for protocol in rcm.PROTOCOLS:
                rcm.prepare_protocol(root, protocol)
        else:
            check(root, args)
    else:
        def guarded(root, protocol):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            rcm.table.wait_for_memory(args.min_available_gb)
            return execute_protocol(root, protocol)

        expected = plan(args)
        rcm.plan = lambda: expected          # run_batch pins this batch's settings into state.json
        rcm.table.run_with_auto_resume(root, run=lambda root: rcm.run_batch(root, execute=guarded),
                                       min_gb=args.min_available_gb, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
