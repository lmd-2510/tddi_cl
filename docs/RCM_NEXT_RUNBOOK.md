# Two follow-up RCM experiments, one per server

Baselines (TDDI, new head, 1 seed): RCM covariance H2T 0.556 / shuffled 0.311; RCM2 (proxy pairs + clamp) 0.615 / 0.071;
OPCM 0.590 / 0.043; MagMax 0.522 / 0.243; ER 0.501 / 0.492.

| Experiment | Question | Where (suggested) | Command |
|---|---|---|---|
| **R-OPCM** | Does an OPCM-style SVD projection on a restart chain keep old tasks better than the covariance merge, without the shuffled collapse? | old server (dedicated GPU; first real run of new code, easy to fix) | `bash scripts/run_rcm_opcm.sh start` |
| **Proxy** (RCM2 without the clamp) | Do the proxy pairs help, and was the clamp (S3) what broke shuffled? | ydang (flags only, proven code path; waits for a GPU) | `sbatch ... bash scripts/run_rcm2_proxy.sh run` |

Both run head-to-tail then shuffled, TDDI, 3 members, with the same post-hoc head as the 54-run table. Nothing in
`rcm.py`, `train_cil.py` or the configs is edited. Each writes `RCM_RESULTS.md` and `rcm_review.zip` in its own root.

## Bug fixed first (affects the proxy run)

`rcm2.py` started its training subprocess without forwarding `--tau/--gamma/--proxy-*`, so `--tau -1` would have trained
with the default `tau = 1` while `state.json` claimed `tau = -1`. `execute_protocol` now forwards them (test added). The
earlier RCM2 run used the defaults, so its results are unaffected.

## R-OPCM

Per task t >= 1 and per backbone Linear (bias as a column): `prev = W_{t-1} - W_init`, `update = W_E - W_{t-1}`, project
`update` with OPCM's SVD rule against `prev` (zero the diagonal and the dominant block in the singular coordinates of
`prev`), `W_t = W_{t-1} + cleaned`. The expert still restarts from `M_{t-1}`. `W_init` (the member's random initialization)
is saved while task 0 trains. No covariance, no proxy pairs, no clamp, no OPCM rescaling (it assumes experts start from
the base, which is false here). `--alpha` (default 0.5, the OPCM value) is not tuned.

```bash
cd /media/neeyu/hien_31/CMM_DDI/tddi_cl && source .venv/bin/activate && git pull
bash scripts/run_rcm_opcm.sh check     # assets of both protocols, CUDA, time of one 7560x7561 projection; no training
bash scripts/run_rcm_opcm.sh start     # nohup, waits for 10 GB RAM, resumes after an OOM kill
bash scripts/run_rcm_opcm.sh status    # / follow
```

`check` prints how long one projection takes on that GPU. Cost per run = 3 layers x 7 boundaries x 3 members x 2
protocols = 126 projections on top of the training.

## Descriptor table: train + validation only

The table behind the proxy pairs is built from the train and validation splits only. An earlier build also read the test
split: 19 of the 2862 test drugs appear nowhere else, so their (unlabeled) descriptors entered the proxy covariance of the
first RCM2 run. `run_rcm2.sh` now rebuilds such a table automatically and `rcm2.py` refuses one that lists `test`.

## Proxy (on ydang)

```bash
cd /mnt/beegfs/ydang/ddi-cil/tddi_cl && source .venv/bin/activate
GIT_TERMINAL_PROMPT=0 git -c credential.helper= pull
bash scripts/run_rcm2_proxy.sh table      # builds the drug descriptor table once (minutes, CPU); a table built with the test split is rebuilt
bash scripts/run_rcm2_proxy.sh check      # needs a GPU: use an allocation or run it inside the job
sbatch -p gpu --gres=gpu:1 -c 16 --mem=128G --time=2-00:00:00 -J rcm2-proxy -o outputs/rcm2_proxy_%j.log \
  --wrap "cd /mnt/beegfs/ydang/ddi-cil/tddi_cl && bash scripts/run_rcm2_proxy.sh run"
```

The GPUs mantis-05 (A6000) and mantis-11 (RTX PRO 5000) are in partition **`gpu`** (2-day limit), no longer in `LocalQ`;
`LocalQ` only has the AMD mantis-04, which cannot run this code. Estimate the wait without submitting anything:

```bash
sbatch --test-only -p gpu --gres=gpu:1 -c 16 --mem=128G --time=2-00:00:00 --wrap hostname
squeue -p gpu -o '%.9i %.9u %.14j %.3t %.10M %.10l %.12b %.20R'
```

The estimate assumes the running jobs use their whole time limit, so the real start is usually earlier.

`run` is the foreground, resumable worker (holds a lock). Resubmit the same command after any stop. Do not cancel jobs
that are not yours. Root: `outputs/rcm2_proxy_seed0` (the finished RCM2 run is untouched).

## Reading the results

R-OPCM (`rcm` row of its table):
- H2T >= 0.590 and shuffled >= 0.31: the projection works; next, alpha on validation and more seeds.
- H2T up, shuffled collapses: restart is not enough with this projection; look at the H1 distances.
- No better than the `avg` branch: the projection adds nothing over averaging.
- Compare F1 on old vs new tasks: the aim is old tasks above RCM's 0.574 without losing its new-task F1 (0.412).

Proxy:
- Shuffled ~0.31: the clamp was the culprit and the proxy pairs are harmless but do not help.
- Shuffled low: the proxy pairs (or their implementation) hurt; inspect the proxy block statistics printed by `check`.
- H2T above 0.59 with shuffled kept: the proxy pairs are worth keeping.

One seed; ~0.02 is the noise floor. Neither run chooses hyper-parameters on validation yet.

## Disk on the old server (check before starting)

Peak per protocol is roughly 15 GB of checkpoints (per member: initial weights, the chain state with the diagonal Fisher,
the expert; plus the final `model.pt` of each branch), freed when the protocol finishes. Keep at least ~30 GB free.

```bash
df -h /media/neeyu/hien_31
cd /media/neeyu/hien_31/CMM_DDI/tddi_cl
du -h --max-depth=2 outputs | sort -h | tail -25
du -h --max-depth=1 study_assets | sort -h
find outputs -name '*.pt' -size +100M -printf '%s %p\n' | sort -n | tail -30     # list first, delete after reading
```

Safe to remove once its result is saved: model/expert checkpoints (`*.pt`) of finished runs, `__pycache__`, the `uv`/`pip`
caches. Keep: `study_assets/` caches (hours to rebuild), `data/*.parquet`, `study_assets/drug_descriptor_table`, every
`state.json`/`*.csv`/`*_review.zip`, and the transfer tar backup.
