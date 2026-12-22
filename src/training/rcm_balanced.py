"""RCM-B: RCM with a class-balanced input Gram (TDDI, two runs: head-to-tail + shuffled).

Why
---
RCM merges every backbone ``nn.Linear`` with ``W_t = W_{t-1} + (W_E - W_{t-1}) C (S + C + lambda I)^-1``
where ``C`` (the new task) and ``S`` (the old tasks) are input Gram matrices.  The plain Gram adds one
term per *sample*, so a class with 1000 samples shapes it 100x more than a class with 10.  The merge then
protects the input directions of the frequent classes and treats those of the rare classes as unused,
yet Macro-F1 weighs every class the same.

Change
------
Every sample of class ``c`` gets the weight ``1 / n_c`` (``n_c`` = its train count in the task), so each
class contributes the same total mass and ``C_t = (1/K) sum_c E[x x^T | c]``.  The trace normalisation
(``tr C = d``), ``lambda``, the merge formula, the restart chain, the side branches and the head are
exactly RCM's.  Nothing is tuned: there is no new hyper-parameter.  Uniform class counts give RCM's Gram.

``S`` is rebuilt the same way (the merged model's balanced Gram of each task), so a run must start from
scratch in its own root; it cannot reuse an RCM chain.  Nothing in ``rcm.py``, ``train_cil.py`` or the
configs is edited: the covariance primitive is replaced on the imported module, which keeps the baseline
reproducible.  Labels never leave the task: they are read while its data are loaded, used once for the
weights, then dropped with the data (still exemplar-free).

    bash scripts/run_rcm_balanced.sh check      # data + CUDA, no training
    bash scripts/run_rcm_balanced.sh start      # head-to-tail, then shuffled
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.training import model_merging_training as merging  # noqa: E402
from src.training import rcm  # noqa: E402
from src.training.shuffled_comparison import read_json, run_process  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "outputs/rcm_balanced_tddi_seed0"
LABEL = "RCM-B (class-balanced Gram, main chain)"
# Baseline RCM (outputs/rcm_tddi_seed0), new head: printed next to the 54-run table bars.
BASELINE = {"head_to_tail": 0.555855, "shuffled": 0.311499}

_ORIGINALS = {}
_TASK = {"labels": None}      # labels of the task whose train data the running member just loaded


def _log(message):
    print(f"[RCM-B] {message}", flush=True)


# --------------------------------------------------------------------------- balanced Gram


def class_weights(labels):
    """``1 / n_c`` for every sample of class ``c``: each class adds a total mass of 1."""

    labels = np.asarray(labels)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return (1.0 / counts)[inverse]


@torch.no_grad()
def weighted_input_covariances(model, values, names, weights, *, device, batch_size=rcm.COV_BATCH):
    """RCM's ``input_covariances`` with a per-sample weight: ``d X~^T W X~ / tr(X~^T W X~)``, ``X~ = [X, 1]``."""

    if len(weights) != len(values):
        raise ValueError(f"{len(weights)} weights for {len(values)} samples.")
    weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    modules = dict(model.named_modules())
    sums = {}
    window = {"start": 0}

    def hook(name):
        def accumulate(module, inputs):
            x = inputs[0].detach().float()
            x = torch.cat([x, torch.ones(len(x), 1, device=x.device, dtype=x.dtype)], dim=1)
            w = weights[window["start"]:window["start"] + len(x)]
            gram = ((x * w[:, None]).T @ x).double()
            if name in sums:
                sums[name].add_(gram)
            else:
                sums[name] = gram
        return accumulate

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    model.eval()
    try:
        for start in range(0, len(values), batch_size):
            window["start"] = start
            model(torch.as_tensor(values[start:start + batch_size], dtype=torch.float32, device=device))
    finally:
        for handle in handles:
            handle.remove()
    return {name: (gram * (gram.shape[0] / torch.trace(gram))).cpu() for name, gram in sums.items()}


# --------------------------------------------------------------------------- patches


def install(reference=True):
    """Replace ``rcm``'s covariance primitive in this process (the training subprocess installs it again)."""

    if not _ORIGINALS:
        _ORIGINALS.update(input_covariances=rcm.input_covariances, run_member=rcm.run_member,
                          load_task_arrays=merging._load_task_arrays,
                          BRANCH_LABELS=dict(rcm.BRANCH_LABELS),
                          REFERENCE={k: dict(v) for k, v in rcm.REFERENCE.items()})
    base_run_member, base_load = _ORIGINALS["run_member"], _ORIGINALS["load_task_arrays"]

    def recording_load(*args, **kwargs):
        values, labels, metadata = base_load(*args, **kwargs)
        if kwargs.get("role") == "train":
            _TASK["labels"] = np.asarray(labels)
            counts = np.unique(_TASK["labels"], return_counts=True)[1]
            _log(f"train labels: {len(counts)} classes, n_c min/median/max = "
                 f"{counts.min()}/{int(np.median(counts))}/{counts.max()} (weight ratio {counts.max() / counts.min():.0f}x)")
        return values, labels, metadata

    def balanced_covariances(model, values, names, *, device, batch_size=rcm.COV_BATCH):
        labels = _TASK["labels"]
        if labels is None or len(labels) != len(values):
            raise RuntimeError("No labels recorded for these train values; refusing an unweighted Gram.")
        return weighted_input_covariances(model, values, names, class_weights(labels),
                                          device=device, batch_size=batch_size)

    def member(args, *, engine, output):
        merging._load_task_arrays = recording_load
        try:
            return base_run_member(args, engine=engine, output=output)
        finally:
            merging._load_task_arrays = base_load
            _TASK["labels"] = None

    rcm.input_covariances = balanced_covariances
    rcm.run_member = member
    rcm.BRANCH_LABELS["rcm"] = LABEL
    if reference:
        for protocol, value in BASELINE.items():
            rcm.REFERENCE[protocol] = {"RCM baseline (uniform Gram)": value, **_ORIGINALS["REFERENCE"][protocol]}


def uninstall():
    """Restore ``rcm``'s own primitives (tests; a fresh process never needs this)."""

    if not _ORIGINALS:
        return
    rcm.input_covariances = _ORIGINALS["input_covariances"]
    rcm.run_member = _ORIGINALS["run_member"]
    merging._load_task_arrays = _ORIGINALS["load_task_arrays"]
    rcm.BRANCH_LABELS.clear()
    rcm.BRANCH_LABELS.update(_ORIGINALS["BRANCH_LABELS"])
    rcm.REFERENCE.clear()
    rcm.REFERENCE.update({k: dict(v) for k, v in _ORIGINALS["REFERENCE"].items()})
    _TASK["labels"] = None


def plan():
    return {**rcm.plan(), "kind": "rcm_class_balanced_gram_v1", "gram": "class_weight_1_over_n_c"}


# --------------------------------------------------------------------------- batch


def execute_protocol(root, protocol):
    """One protocol in its own process, so the patches apply to the training subprocess too."""

    home = Path(root) / "work" / protocol
    if not (home / "result.json").exists():
        run_process([sys.executable, str(Path(__file__).resolve()), "_protocol", "--root", str(root),
                     "--protocol", protocol], home / "monitor/main.log")
    result = read_json(home / "result.json")
    if result.get("protocol") != protocol or result.get("task_id") != rcm.FINAL_TASK:
        raise ValueError("RCM-B result identity mismatch.")
    return result


def check(root):
    """Data, recipes and CUDA; no training is started."""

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
    free, total = torch.cuda.mem_get_info()
    _log(f"[CHECK] TDDI assets of both protocols, recipes and CUDA ok "
         f"(GPU free {free / 2**30:.1f}/{total / 2**30:.1f} GB); no training started")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prepare", "check", "run", "status", "_protocol"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--protocol", choices=rcm.PROTOCOLS)
    parser.add_argument("--min-available-gb", type=float, default=10.0)
    parser.add_argument("--max-retries", type=int, default=rcm.table.MAX_RETRIES)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    reserved = {rcm.DEFAULT_ROOT.resolve(), (PROJECT_ROOT / "outputs/rcm2_tddi_seed0").resolve(),
                (PROJECT_ROOT / "outputs/rcm_opcm_tddi_seed0").resolve()}
    if root in reserved:
        parser.error("--root must differ from the RCM, RCM2 and R-OPCM roots")
    install()

    if args.action == "status":
        state = read_json(root / "state.json")
        print(f"status={state['status']} completed={len(state['results'])}/{len(rcm.PROTOCOLS)} "
              f"current={state['current']} gram={state['plan'].get('gram')}")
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
            check(root)
    else:
        def guarded(root, protocol):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            rcm.table.wait_for_memory(args.min_available_gb)
            return execute_protocol(root, protocol)

        expected = plan()
        rcm.plan = lambda: expected          # run_batch pins this batch's settings into state.json
        rcm.table.run_with_auto_resume(root, run=lambda root: rcm.run_batch(root, execute=guarded),
                                       min_gb=args.min_available_gb, max_retries=args.max_retries)


if __name__ == "__main__":
    main()
