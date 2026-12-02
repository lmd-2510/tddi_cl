"""Continual merging with bounded retreat on dominant historical directions."""
import torch


RANK = 8
RETREAT = 0.1
STEP = 0.5


@torch.no_grad()
def merge_backbone(reference, previous, expert, common_state, keys, *, project):
    """Copy the common stitched head and pooled buffers, merge backbone parameters only."""
    state = dict(common_state)
    audit = {}
    for key in keys:
        old = previous[key]
        step = STEP * (expert[key] - old)
        if project and old.ndim == 2:
            u, singular, vh = torch.linalg.svd(old - reference[key], full_matrices=False)
            rank = int((singular[:RANK] > 0).sum())
            left, right = u[:, :rank], vh[:rank]
            coefficients = (left * (step @ right.T)).sum(dim=0)
            correction = (-RETREAT * singular[:rank] - coefficients).clamp_min(0)
            step = step + (left * correction) @ right
            blocked = int((correction > 0).sum())
            audit[key] = {"rank": rank, "blocked": blocked, "blocked_fraction": blocked / rank if rank else 0.0}
        state[key] = old + step
    return state, audit
