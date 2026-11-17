"""Atomic checkpoints of the full training state (evaluation_manifest_schema.md §5).

Layout: checkpoints/<eval_id>/{last,best}.pt. The checkpoint belongs to the evaluation contract, not to an
attempt, so a job re-queued after a lost lease resumes from it; ``--force`` starts a new attempt from scratch.
"""
import io
import os
import random

import numpy as np
import torch

from ..io import atomic_write_bytes


def paths(root, eval_id):
    d = os.path.join(root, eval_id)
    return os.path.join(d, "last.pt"), os.path.join(d, "best.pt")


def rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save(path, state: dict):
    buf = io.BytesIO()
    torch.save(state, buf)
    atomic_write_bytes(path, buf.getvalue())


def load(path, eval_id, protocol_id):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("eval_id") != eval_id or state.get("protocol_id") != protocol_id:
        raise ValueError(f"checkpoint {path} belongs to another contract "
                         f"({state.get('eval_id')}/{state.get('protocol_id')})")
    return state


def clear(root, eval_id):
    for p in paths(root, eval_id):
        if os.path.exists(p):
            os.unlink(p)
