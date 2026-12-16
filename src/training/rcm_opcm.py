"""R-OPCM: restart-from-merged + OPCM-style orthogonal SVD projection (TDDI, both protocols, 3 members).

Why
---
OPCM keeps old tasks well (head-to-tail old-task F1 0.621 vs RCM 0.574) but collapses on the shuffled
protocol because every expert starts from the same base and drifts far from it.  RCM's restart
(each expert starts from the merged model) cures the collapse, but its covariance merge keeps old
tasks worse and needs ~1 GB of Gram matrices per member.  R-OPCM keeps RCM's restart chain and replaces
only the merge step; nothing in ``rcm.py``, ``train_cil.py`` or the configs is edited (the primitives
are replaced on the imported module, exactly like ``rcm2.py``).

Per task ``t >= 1`` and per backbone ``nn.Linear`` (bias appended as a column, like RCM):

    base      = W_init                  the member's shared random initialization (the OPCM reference)
    prev      = W_{t-1} - W_init        what the merged model has learned so far
    update    = W_E - W_{t-1}           what training on task t changed (expert started at W_{t-1})
    U S V^T   = svd(prev);  r = leading singular directions before the cumulative energy passes alpha
    P         = U^T update V ;  P.diag = 0 ;  P[:r, :r] = 0         (the OPCM rule, same function)
    W_t       = W_{t-1} + U P V^T

LayerNorm-like tensors take the running average ``1/(t+1)`` and the head is the expert's (as in RCM).
OPCM's adaptive norm rescaling is deliberately NOT used: it assumes every expert was fine-tuned from the
base, which is false in a restart chain (it would shrink the accumulated model toward the base).
No covariance is computed, so the memory of the old tasks is just the weights.

The base is ``W_init`` and not the task-0 model: with the task-0 model ``prev`` is exactly zero at t = 1 and
the projection would do nothing at the largest step of the shuffled protocol.  ``W_init`` is captured while
task 0 is being trained and saved next to the member's chain state.

Side branches (nomerge / avg / fisher) are the unchanged RCM ones, evaluated from the same experts, so the
tables compare directly.  The ``rcm`` row of the output tables is the R-OPCM main chain.

    bash scripts/run_rcm_opcm.sh check        # assets of both protocols + CUDA + SVD timing, no training
    bash scripts/run_rcm_opcm.sh start        # head-to-tail, then shuffled
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.methods.model_merging import OPCM_PAPER_ALPHA, _opcm_linear_cleaned_delta  # noqa: E402
from src.training import model_merging_training as merging  # noqa: E402
from src.training import rcm  # noqa: E402
from src.training.shuffled_comparison import read_json, run_process  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "outputs/rcm_opcm_tddi_seed0"
ALPHA = OPCM_PAPER_ALPHA          # 0.5, the OPCM paper value; chosen on validation later
INIT_FILE = "theta_init.pt"
LABEL = "R-OPCM (restart + SVD projection, main chain)"

# TDDI, new head: earlier runs of this study, printed next to the 54-run table bars.
EARLIER = {
    "head_to_tail": {"RCM covariance (baseline)": 0.555855, "RCM2 (proxy pairs + clamp)": 0.615121},
    "shuffled": {"RCM covariance (baseline)": 0.311499, "RCM2 (proxy pairs + clamp)": 0.071212},
}

_CHAIN = {"path": None}           # the running member's chain directory, set by the patched run_member
_BASE_CACHE = {}
_ORIGINALS = {}


def _log(message):
    print(f"[R-OPCM] {message}", flush=True)


def settings(args=None):
    return {"alpha": ALPHA if args is None else args.alpha}


# --------------------------------------------------------------------------- merge math


def projection_merge(base, old, new, *, alpha=ALPHA, device="cpu"):
    """``old + cleaned`` for augmented weights ``[W, b]`` (out x d); OPCM's SVD rule on ``new - old``.

    Returns the merged weights (float32, CPU), ``|cleaned| / |new - old|`` and the removed rank.
    ``base == old`` (nothing learned yet) leaves the update untouched.
    """

    previous = (old - base).to(device=device, dtype=torch.float32)
    update = (new - old).to(device=device, dtype=torch.float32)
    cleaned, rank = _opcm_linear_cleaned_delta(previous, update, alpha=alpha)
    denominator = float(torch.linalg.vector_norm(update))
    ratio = float(torch.linalg.vector_norm(cleaned)) / denominator if denominator > 0 else 0.0
    return (old.to(dtype=torch.float32) + cleaned.cpu()).contiguous(), ratio, rank


def _initialization():
    path = _CHAIN["path"] / INIT_FILE if _CHAIN["path"] is not None else None
    if path is None or not path.is_file():
        raise RuntimeError("R-OPCM needs the member's initial weights (theta_init.pt); it is written while task 0 "
                           "trains, so a chain resumed without that file cannot be continued.")
    if path not in _BASE_CACHE:
        _BASE_CACHE.clear()
        _BASE_CACHE[path] = torch.load(path, map_location="cpu", weights_only=False)
    return _BASE_CACHE[path]


def opcm_chain_merge(previous, expert, c_new, s_old, *, linear_names, heads, task_id, device,
                     lambda_rel=None, alpha=ALPHA):
    """Drop-in for ``rcm.rcm_merge`` (the covariance arguments are ignored)."""

    base = _initialization()
    merged, retained, done = {}, {}, set()
    for name in linear_names:
        w, b = f"{name}.weight", f"{name}.bias"
        augmented = lambda state: torch.cat([state[w], state[b][:, None]], dim=1)  # noqa: E731
        result, retained[name], _ = projection_merge(augmented(base), augmented(previous), augmented(expert),
                                                     alpha=alpha, device=device)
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


# --------------------------------------------------------------------------- patches


def install(alpha=ALPHA, reference=True):
    """Replace ``rcm``'s merge step in this process (the training subprocess installs it again)."""

    if not _ORIGINALS:
        _ORIGINALS.update(input_covariances=rcm.input_covariances, rcm_merge=rcm.rcm_merge,
                          run_member=rcm.run_member, train_expert=merging._train_expert,
                          BRANCH_LABELS=dict(rcm.BRANCH_LABELS),
                          REFERENCE={k: dict(v) for k, v in rcm.REFERENCE.items()})
    base_run_member, base_train_expert = _ORIGINALS["run_member"], _ORIGINALS["train_expert"]

    def no_covariances(model, values, names, *, device, batch_size=rcm.COV_BATCH):
        # RCM's S memory is a sum of these; a 1-element placeholder keeps its bookkeeping valid and free.
        return {name: torch.zeros(1, dtype=torch.float64) for name in names}

    def merge(previous, expert, c_new, s_old, **kwargs):
        started = time.perf_counter()
        merged, retained = opcm_chain_merge(previous, expert, c_new, s_old, alpha=alpha, **kwargs)
        ratios = list(retained.values())
        _log(f"task={kwargs.get('task_id')} projection: kept share of the update per layer "
             f"{' '.join(f'{r:.3f}' for r in ratios)} ({time.perf_counter() - started:.0f}s)")
        return merged, retained

    def recording_train_expert(args, *, task_id, engine, initial_state, **kwargs):
        """Save the weights task 0 starts from (``W_init``) before its first training step."""

        path = _CHAIN["path"] / INIT_FILE if _CHAIN["path"] is not None else None
        if task_id != 0 or initial_state is not None or path is None or path.is_file():
            return base_train_expert(args, task_id=task_id, engine=engine, initial_state=initial_state, **kwargs)
        build = engine.expand_model_for_seen_classes

        def recording(*a, **k):
            model = build(*a, **k)
            rcm._atomic_torch_save({key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                                   path)
            engine.expand_model_for_seen_classes = build
            return model

        engine.expand_model_for_seen_classes = recording
        try:
            return base_train_expert(args, task_id=task_id, engine=engine, initial_state=initial_state, **kwargs)
        finally:
            engine.expand_model_for_seen_classes = build

    def member(args, *, engine, output):
        _CHAIN["path"] = Path(output) / "chain" / f"member_{int(args.member_id)}"
        _CHAIN["path"].mkdir(parents=True, exist_ok=True)
        merging._train_expert = recording_train_expert
        try:
            return base_run_member(args, engine=engine, output=output)
        finally:
            merging._train_expert = base_train_expert
            _CHAIN["path"] = None
            _BASE_CACHE.clear()

    rcm.input_covariances = no_covariances
    rcm.rcm_merge = merge
    rcm.run_member = member
    rcm.BRANCH_LABELS["rcm"] = LABEL
    if reference:
        for protocol, values in EARLIER.items():
            rcm.REFERENCE[protocol] = {**values, **_ORIGINALS["REFERENCE"][protocol]}


def uninstall():
    """Restore ``rcm``'s own primitives (tests; a fresh process never needs this)."""

    if not _ORIGINALS:
        return
    rcm.input_covariances = _ORIGINALS["input_covariances"]
    rcm.rcm_merge = _ORIGINALS["rcm_merge"]
    rcm.run_member = _ORIGINALS["run_member"]
    merging._train_expert = _ORIGINALS["train_expert"]
    rcm.BRANCH_LABELS.clear()
    rcm.BRANCH_LABELS.update(_ORIGINALS["BRANCH_LABELS"])
    rcm.REFERENCE.clear()
    rcm.REFERENCE.update({k: dict(v) for k, v in _ORIGINALS["REFERENCE"].items()})
    _CHAIN["path"] = None
    _BASE_CACHE.clear()


def plan(args=None):
    return {**rcm.plan(), "kind": "rcm_opcm_restart_svd_projection_v1", "base": "shared_random_initialization",
            "rescale": False, **settings(args)}


# --------------------------------------------------------------------------- batch


def execute_protocol(root, protocol, alpha=None):
    """One protocol in its own process, so the patches apply to the training subprocess too."""

    home = Path(root) / "work" / protocol
    if not (home / "result.json").exists():
        value = ALPHA if alpha is None else alpha
        run_process([sys.executable, str(Path(__file__).resolve()), "_protocol", "--root", str(root),
                     "--protocol", protocol, "--alpha", str(value)], home / "monitor/main.log")
    result = read_json(home / "result.json")
    if result.get("protocol") != protocol or result.get("task_id") != rcm.FINAL_TASK:
        raise ValueError("R-OPCM result identity mismatch.")
    return result


def svd_timing(device, size=7560):
    """Seconds for one projection of a ``size x (size+1)`` layer (the largest Gram size RCM saw)."""

    generator = torch.Generator().manual_seed(0)
    old = torch.randn(size, size + 1, generator=generator)
    base = old - 0.05 * torch.randn(size, size + 1, generator=generator)
    new = old + 0.01 * torch.randn(size, size + 1, generator=generator)
    started = time.perf_counter()
    projection_merge(base, old, new, device=device)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter() - started


def check(root, args):
    """Data, recipes, CUDA and the cost of one projection; no training is started."""

    from src.training import train_cil as engine
    from src.training.fold_ensemble3_full import load_full_config

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    for protocol in rcm.PROTOCOLS:
        rcm.prepare_protocol(root, protocol)
        output = root / "work" / protocol / "output"
        path = root / f"check_recipe_{protocol}.json"
        rcm.write_json(path, rcm.table.table_recipe(protocol, "tddi", rcm._TRAINING_METHOD, output))
        config = load_full_config(path, overrides=rcm.table.config_overrides(rcm._TRAINING_METHOD, output))
        for member in range(3):
            rcm.member_arguments(engine, config, member, rcm.table.asset_paths(protocol)["source"])
        path.unlink()
    seconds = svd_timing("cuda")
    free, total = torch.cuda.mem_get_info()
    _log(f"[CHECK] TDDI assets of both protocols, recipes and CUDA ok (GPU free {free / 2**30:.1f}/"
         f"{total / 2**30:.1f} GB); one 7560x7561 projection takes {seconds:.0f}s here; "
         f"settings={settings(args)}; no training started")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "check", "run", "status", "_protocol"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--protocol", choices=rcm.PROTOCOLS)
    parser.add_argument("--alpha", type=float, default=ALPHA, help="OPCM cumulative-energy threshold (paper: 0.5)")
    parser.add_argument("--min-available-gb", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=rcm.table.MAX_RETRIES)
    args = parser.parse_args(argv)
    if not 0 < args.alpha <= 1:
        parser.error("--alpha must be in (0, 1]")
    root = args.root.resolve()
    if root in {rcm.DEFAULT_ROOT.resolve(), (PROJECT_ROOT / "outputs/rcm2_tddi_seed0").resolve()}:
        parser.error("--root must differ from the RCM and RCM2 roots")
    install(alpha=args.alpha)

    if args.action == "status":
        state = read_json(root / "state.json")
        print(f"status={state['status']} completed={len(state['results'])}/{len(rcm.PROTOCOLS)} "
              f"current={state['current']} alpha={state['plan'].get('alpha')}")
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
            return execute_protocol(root, protocol, args.alpha)

        expected = plan(args)
        rcm.plan = lambda: expected          # run_batch pins this batch's settings into state.json
        rcm.table.run_with_auto_resume(root, run=lambda root: rcm.run_batch(root, execute=guarded),
                                       min_gb=args.min_available_gb, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
