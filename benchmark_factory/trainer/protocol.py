"""Training protocols: versioned YAML, immutable once used; ``protocol_id`` = hash of the normalised content."""
import yaml

from .. import ids, schemas

DEFAULTS = {"lr_scheduler": "none", "grad_clip_norm": 1.0, "augmentation": "none", "momentum": 0.9,
            "nesterov": True, "notes": ""}


def normalise(p: dict) -> dict:
    q = dict(DEFAULTS)
    q.update(p)
    if q["lr_scheduler"] is None:
        q["lr_scheduler"] = "none"
    for k in ("learning_rate", "weight_decay", "momentum"):
        q[k] = float(q[k])
    for k in ("batch_size", "eval_batch_size", "epochs", "eval_window", "max_wall_s"):
        q[k] = int(q[k])
    q["grad_clip_norm"] = None if q["grad_clip_norm"] is None else float(q["grad_clip_norm"])
    if "warmup_epochs" in q:          # optional (NSS protocols); absent keeps the content, and the protocol_id, as before
        q["warmup_epochs"] = int(q["warmup_epochs"])
    q["optimizer"] = str(q["optimizer"])
    return q


def load(path: str) -> dict:
    with open(path) as f:
        p = normalise(yaml.safe_load(f))
    schemas.require(schemas.validate_protocol(p), f"protocol {path}")
    p["protocol_id"] = ids.protocol_id({k: v for k, v in p.items() if k != "protocol_id"})
    return p


def from_dict(d: dict) -> dict:
    p = normalise(d)
    schemas.require(schemas.validate_protocol(p), "protocol")
    p["protocol_id"] = ids.protocol_id({k: v for k, v in p.items() if k != "protocol_id"})
    return p


def optimizer_params(p: dict) -> dict:
    """The keys core.cnn.master.create_optimizer reads (reused, not duplicated)."""
    return {"optimizer": p["optimizer"], "learning_rate": p["learning_rate"], "weight_decay": p["weight_decay"],
            "momentum": p["momentum"], "nesterov": p["nesterov"], "network_config": "default"}
