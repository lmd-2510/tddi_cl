"""Atomic expert checkpoints used by the resumable comparison batch."""

from pathlib import Path
import hashlib
import os
import uuid

import numpy as np
import torch

from src.training.replay_checkpoint import capture_rng_state, restore_rng_state, fold_state_digest


class ResumableExpertTrainer:
    def __init__(self, trainer, root: Path):
        self.trainer = trainer
        self.root = Path(root)
        self.progress = None

    def __call__(self, args, **kwargs):
        task_id = kwargs["task_id"]
        initial = kwargs["initial_state"]
        contract = {
            "task_id": task_id,
            "owned_rows": kwargs["owned_rows"],
            "initial_state": None if initial is None else fold_state_digest(initial),
            "train_labels": hashlib.sha256(np.asarray(kwargs["train_labels"], dtype=np.int64).tobytes()).hexdigest(),
            "validation_labels": hashlib.sha256(np.asarray(kwargs["validation_labels"], dtype=np.int64).tobytes()).hexdigest(),
        }
        path = self.root / "experts" / f"task_{task_id}.pt"
        if path.is_file():
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            progress = checkpoint.get("expert_progress", {})
            if progress.get("contract") != contract:
                raise ValueError(f"Expert resume contract mismatch: {path}")
            restore_rng_state(progress["rng"])
            self.progress = progress
            print(f"[RESUME] Reusing trained expert task={task_id}", flush=True)
            return None, checkpoint["model_state"], progress["epochs"]
        result = self.trainer(args, **kwargs)
        self.progress = {"contract": contract, "rng": capture_rng_state(), "epochs": result[2]}
        return result

    def save(self, payload, path):
        path = Path(path)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as handle:
                torch.save({**payload, "expert_progress": self.progress}, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
