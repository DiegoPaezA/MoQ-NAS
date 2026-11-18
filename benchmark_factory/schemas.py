"""Explicit validation of the catalog record, the protocol, the job and the result (no new dependencies).

Each ``validate_*`` returns a list of error strings (empty = valid); ``require`` raises on errors.
Test quarantine (n0_closure.md §1, n2_mvp_design.md §4.1): F0-F3 results may contain only ``val_``-prefixed
metrics; any ``test_*`` key or a generic metric name (accuracy, loss, auc, ...) is rejected.
"""
from . import SCHEMA_VERSION

FIDELITIES = ("F0", "F1", "F2", "F3", "F4")
JOB_STATES = ("planned", "queued", "running", "completed", "failed_retryable", "failed_final", "cancelled")
PRECISIONS = ("fp32", "fp16", "bf16")
AGGREGATIONS = ("max", "mean", "last")
GENERIC_METRIC_NAMES = {"accuracy", "loss", "auc", "auc_score", "acc_medmnist", "balanced_accuracy", "top5"}
SPLIT_ROLES = ("D", "C")
CONTRACT_KEYS = ("arch_id", "space_version", "dataset_id", "split_id", "input_resolution", "fidelity_id",
                 "protocol_id", "training_seed")


def require(errors, what="record"):
    if errors:
        raise ValueError(f"invalid {what}: " + "; ".join(errors))


def _missing(d, keys):
    return [f"missing '{k}'" for k in keys if k not in d]


def validate_catalog_record(r: dict) -> list:
    e = _missing(r, ("arch_id", "space_version", "schema_version", "genotype", "spec", "static", "valid",
                     "generator", "generator_seed", "catalog_batch", "partition_bucket", "partition_role"))
    if e:
        return e
    if r["schema_version"] != SCHEMA_VERSION:
        e.append("schema_version mismatch")
    if not isinstance(r["genotype"], list) or not all(isinstance(x, int) for x in r["genotype"]):
        e.append("genotype must be a list of int")
    for k in ("params", "flops", "flops_counter", "input_resolution", "num_classes"):
        if k not in r["static"]:
            e.append(f"static missing '{k}'")
    if r["partition_role"] not in ("S", "T", "V"):
        e.append("partition_role must be S, T or V")
    return e


def validate_protocol(p: dict) -> list:
    e = _missing(p, ("name", "version", "status", "fidelity_id", "optimizer", "learning_rate", "weight_decay",
                     "lr_scheduler", "batch_size", "eval_batch_size", "epochs", "eval_window", "aggregation",
                     "precision", "grad_clip_norm", "augmentation", "max_wall_s"))
    if e:
        return e
    if p["status"] not in ("draft", "frozen", "test_only"):
        e.append("status must be draft, frozen or test_only")
    if p["fidelity_id"] not in FIDELITIES:
        e.append("unknown fidelity_id")
    if p["fidelity_id"] == "F4":
        e.append("F4 (official test) is outside the MVP; the trainer never loads a test split")
    if p["precision"] not in PRECISIONS:
        e.append(f"precision must be one of {PRECISIONS} (fixed per protocol, never changed silently)")
    if p["aggregation"] not in AGGREGATIONS:
        e.append(f"aggregation must be one of {AGGREGATIONS}")
    if not (1 <= int(p["eval_window"]) <= int(p["epochs"])):
        e.append("eval_window must be in [1, epochs]")
    if p["lr_scheduler"] not in (None, "none", "cosine", "multistep"):
        e.append("lr_scheduler must be none, cosine or multistep")
    if "warmup_epochs" in p and (p["lr_scheduler"] != "cosine" or not 0 <= int(p["warmup_epochs"]) < int(p["epochs"])):
        e.append("warmup_epochs needs lr_scheduler cosine and 0 <= warmup_epochs < epochs")
    if p["augmentation"] not in ("none", "standard_crop_flip"):
        e.append("augmentation must be none or standard_crop_flip")
    return e


def validate_job(j: dict) -> list:
    e = _missing(j, ("job_id", "eval_id", "arch_id", "space_version", "architecture_manifest_hash", "dataset_id",
                     "split_id", "split_role", "input_resolution", "fidelity_id", "protocol_id",
                     "train_protocol_version", "training_seed", "metric_protocol", "campaign", "campaign_role"))
    if e:
        return e
    if j["job_id"] != j["eval_id"]:
        e.append("job_id must equal eval_id")
    if j["metric_protocol"] != "validation_only":
        e.append("metric_protocol must be validation_only in F0-F3")
    if j["campaign_role"] not in SPLIT_ROLES or j["split_role"] not in SPLIT_ROLES:
        e.append("roles must be D or C")
    elif j["campaign_role"] == "D" and j["split_role"] != "D":
        e.append("a confirmation (C) split cannot run in a development (D) campaign")
    return e


def _test_keys(d, path=""):
    bad = []
    for k, v in d.items():
        name = f"{path}{k}"
        if k.startswith("test") or k in GENERIC_METRIC_NAMES:
            bad.append(name)
        if isinstance(v, dict):
            bad.extend(_test_keys(v, name + "."))
    return bad


def validate_result(r: dict) -> list:
    e = _missing(r, ("schema_version", "eval_id", "job_id", "attempt", "status", "fidelity_id", "contract", "metrics",
                     "curves", "static", "cost", "env", "started_at", "finished_at"))
    if e:
        return e
    c = r["contract"]
    e += [f"contract missing '{k}'" for k in CONTRACT_KEYS if k not in c]
    if not e:
        from . import ids
        eid = ids.eval_id(c["arch_id"], c["dataset_id"], c["split_id"], c["input_resolution"], c["fidelity_id"],
                          c["protocol_id"], c["training_seed"])
        if eid != r["eval_id"]:
            e.append("eval_id does not match the contract")
    if r["status"] != "completed":
        e.append("only completed results are written")
    if r["fidelity_id"] == "F4":
        e.append("F4 results go to final_test/, never to results/")
    bad = _test_keys({"metrics": r["metrics"], "curves": r["curves"]})
    if bad:
        e.append("test or generic metric keys are forbidden in F0-F3: " + ", ".join(bad))
    for k in r["metrics"]:
        if k not in ("selected_epoch", "aggregation", "eval_window") and not k.startswith("val_"):
            e.append(f"metric '{k}' must carry the val_ prefix")
    for k in ("val_accuracy", "val_loss", "selected_epoch", "aggregation"):
        if k not in r["metrics"]:
            e.append(f"metrics missing '{k}'")
    for k in ("code_sha", "code_dirty", "torch", "device", "precision"):
        if k not in r["env"]:
            e.append(f"env missing '{k}'")
    return e
