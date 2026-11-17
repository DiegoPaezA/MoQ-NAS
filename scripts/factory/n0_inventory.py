"""Benchmark Factory N0: read-only inventory of historical native labels.

Scans two sources without modifying them:

- search-time records: ``<data>/**/archive/<id>/training_params.txt`` written by
  the native search (architecture + low-fidelity metrics of the search protocol);
- retraining records: ``<retrain>/**/seed_result_*.json`` with the sibling
  ``training_params.txt`` (higher-fidelity labels, seed, commit, hardware).

Every record gets a canonical architecture id (space signature + node list), an
evaluation-contract signature, and a reuse class:

- ``reusable_exact``: full contract recorded (architecture, dataset, split seed,
  train-subset size, epochs, training seed, code commit, validation metric) and
  the plain sequential space (no pretrained backbone);
- ``usable_as_auxiliary_low_fidelity``: architecture and a metric are known but
  the contract is incomplete (no training seed / commit) or the fidelity is the
  search protocol (training subset);
- ``not_comparable``: backbone or dense configuration, missing architecture or
  metric, or out-of-scope dataset.

Usage::

    python scripts/factory/n0_inventory.py --data ../data --retrain ../retrain_2026 \
        --out data/factory/n0
"""
import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import re

import yaml

try:
    from yaml import CSafeLoader as Loader
except ImportError:  # pragma: no cover
    from yaml import SafeLoader as Loader

IN_SCOPE = {"cifar10", "cifar100", "pathmnist", "tissuemnist"}
CONTRACT_KEYS = ("dataset", "split_seed", "limit_data", "limit_data_value", "train_split",
                 "max_epochs", "epochs_to_eval", "batch_size", "learning_rate", "optimizer",
                 "weight_decay", "lr_scheduler", "data_augmentation", "augmentation_policy",
                 "network_config", "backbone_name", "backbone_percentage", "phase", "precision")


def load_params(path):
    with open(path, errors="replace") as f:
        text = f.read()
    try:
        d = yaml.load(text, Loader=Loader)
        if isinstance(d, dict):
            return d
    except yaml.YAMLError:
        pass
    d = {}                                          # fallback: top-level scalars only
    for m in re.finditer(r"^([a-z_]+):\s*(.*)$", text, flags=re.M):
        d[m.group(1)] = m.group(2).strip() or None
    return d


def space_signature(fn_dict, net_list):
    """Operator set actually available (function + structural params), order-free.
    ``in_channels`` is excluded: the native builder writes it into fn_dict in place."""
    if not isinstance(fn_dict, dict):
        return None
    ops = []
    for name, spec in sorted(fn_dict.items()):
        if not isinstance(spec, dict):
            continue
        p = {k: v for k, v in (spec.get("params") or {}).items() if k != "in_channels"}
        ops.append((name, spec.get("function"), tuple(sorted(p.items()))))
    return hashlib.sha1(repr(ops).encode()).hexdigest()[:12], len(ops)


def arch_ids(space_sig, net_list):
    if not space_sig or not isinstance(net_list, list):
        return None, None
    pos = hashlib.sha1(f"{space_sig}|{'/'.join(map(str, net_list))}".encode()).hexdigest()[:16]
    eff = [x for x in net_list if x != "no_op"]
    eff_id = hashlib.sha1(f"{space_sig}|{'/'.join(map(str, eff))}".encode()).hexdigest()[:16]
    return pos, eff_id


def contract_signature(p):
    """Training-contract fields; the backbone fields only matter with network_config=backbone
    (``backbone_percentage`` is an evolved gene that is inert in the default sequential space)."""
    keys = [k for k in CONTRACT_KEYS
            if p.get("network_config") == "backbone" or k not in ("backbone_name", "backbone_percentage")]
    return hashlib.sha1(json.dumps({k: p.get(k) for k in keys}, sort_keys=True,
                                   default=str).encode()).hexdigest()[:12]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def family_of(rel):
    parts = rel.split(os.sep)
    return os.sep.join(parts[:2]) if len(parts) > 2 else parts[0]


def classify(rec):
    reasons = []
    if not rec["net_list_len"]:
        reasons.append("no_architecture")
    if rec["metric_val"] is None:
        reasons.append("no_metric")
    if rec["network_config"] not in ("default", None):
        reasons.append(f"config_{rec['network_config']}")
    if rec["dataset"] not in IN_SCOPE:
        reasons.append("dataset_out_of_scope")
    if reasons:
        return "not_comparable", ";".join(reasons)
    missing = [k for k in ("training_seed", "code_commit", "split_seed", "max_epochs")
               if rec.get(k) in (None, "", "None")]
    if rec["source"] == "retrain" and not missing:
        return "reusable_exact", ""
    why = []
    if missing:
        why.append("missing_" + "_".join(missing))
    if str(rec.get("limit_data")).lower() == "true":
        why.append(f"train_subset_{rec.get('limit_data_value')}")
    return "usable_as_auxiliary_low_fidelity", ";".join(why) or "search_protocol"


def base_record(params, source, rel):
    sig = space_signature(params.get("fn_dict"), params.get("net_list"))
    nl = params.get("net_list") if isinstance(params.get("net_list"), list) else None
    pos, eff = arch_ids(sig[0] if sig else None, nl)
    ds = str(params.get("dataset") or "").lower() or None
    return {
        "source": source, "path": rel, "family": family_of(rel), "dataset": ds,
        "space_sig": sig[0] if sig else None, "num_functions": sig[1] if sig else None,
        "net_list_len": len(nl) if nl else 0,
        "net_list": "/".join(map(str, nl)) if nl else None,
        "active_nodes": sum(1 for x in nl if x != "no_op") if nl else None,
        "arch_id": pos, "arch_id_effective": eff,
        "contract_sig": contract_signature(params),
        **{k: params.get(k) for k in CONTRACT_KEYS if k != "dataset"},
        "total_params": num(params.get("total_params")), "total_flops": num(params.get("total_flops")),
    }


def scan_search(data_root):
    out = []
    for p in glob.glob(os.path.join(data_root, "**", "archive", "*", "training_params.txt"),
                       recursive=True):
        rel = os.path.relpath(p, data_root)
        params = load_params(p)
        r = base_record(params, "search", rel)
        r.update(metric_name="best_accuracy(search,val)", metric_val=num(params.get("best_accuracy")),
                 label_split="val", test_accuracy=num(params.get("test_accuracy")), test_auc=None,
                 training_seed=None, code_commit=None, gpu=None,
                 training_time_s=num(params.get("training_time")),
                 search_accuracy=num(params.get("best_accuracy")), protocol_tag="search")
        out.append(r)
    return out


def scan_retrain(retrain_root):
    out = []
    for p in glob.glob(os.path.join(retrain_root, "**", "seed_result_*.json"), recursive=True):
        rel = os.path.relpath(p, retrain_root)
        try:
            with open(p) as f:
                res = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(res, dict) or "best_accuracy" not in res:
            continue                                 # e.g. fairness summary files
        tp = os.path.join(os.path.dirname(p), "training_params.txt")
        params = load_params(tp) if os.path.exists(tp) else {}
        r = base_record(params, "retrain", rel)
        env = res.get("env") or {}
        evo = res.get("evolution_metrics") or {}
        # The trainer merges {**val_results, **test_results}, so in retrain files the
        # generic keys ('accuracy', 'loss', 'auc_score', 'acc_medmnist') hold TEST values.
        # Only 'best_accuracy' (max validation accuracy) is a label; test columns are
        # kept for reporting and must never enter a surrogate or a search.
        r.update(metric_name="best_accuracy(retrain,val)", metric_val=num(res.get("best_accuracy")),
                 label_split="val", test_accuracy=num(res.get("test_accuracy")),
                 test_auc=num(res.get("auc_score")),
                 training_seed=res.get("seed"), code_commit=env.get("git_commit"), gpu=env.get("gpu"),
                 training_time_s=num(res.get("training_time")), epochs_run=res.get("epochs_run"),
                 status=res.get("status"), protocol_tag=res.get("protocol_tag"),
                 search_accuracy=num(evo.get("best_accuracy")), torch=env.get("torch"))
        out.append(r)
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    S = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        key = (r["source"], r["dataset"], r["reuse_class"])
        S[key]["records"] += 1
    out = []
    for (src, ds, cls), c in sorted(S.items(), key=lambda kv: tuple(map(str, kv[0]))):
        sub = [r for r in rows if (r["source"], r["dataset"], r["reuse_class"]) == (src, ds, cls)]
        out.append({"source": src, "dataset": ds, "reuse_class": cls, "records": c["records"],
                    "unique_arch": len({r["arch_id"] for r in sub if r["arch_id"]}),
                    "unique_arch_effective": len({r["arch_id_effective"] for r in sub if r["arch_id_effective"]}),
                    "contracts": len({r["contract_sig"] for r in sub}),
                    "space_sigs": len({r["space_sig"] for r in sub if r["space_sig"]}),
                    "with_test_acc": sum(r["test_accuracy"] is not None for r in sub),
                    "seeds": len({str(r["training_seed"]) for r in sub if r["training_seed"] is not None})})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="../data")
    ap.add_argument("--retrain", default="../retrain_2026")
    ap.add_argument("--out", default="data/factory/n0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = scan_search(a.data) + scan_retrain(a.retrain)
    for r in rows:
        r["reuse_class"], r["reuse_reason"] = classify(r)
    write_csv(os.path.join(a.out, "n0_records.csv"), rows)
    summ = summarize(rows)
    write_csv(os.path.join(a.out, "n0_coverage.csv"), summ)
    # paired low/high fidelity: retrain records whose search accuracy is known
    pairs = [r for r in rows if r["source"] == "retrain" and r["search_accuracy"] is not None
             and r["metric_val"] is not None]
    write_csv(os.path.join(a.out, "n0_fidelity_pairs.csv"),
              [{k: r[k] for k in ("path", "dataset", "arch_id", "protocol_tag", "training_seed",
                                  "search_accuracy", "metric_val", "test_accuracy", "network_config")}
               for r in pairs])
    print(f"records={len(rows)} search={sum(r['source'] == 'search' for r in rows)} "
          f"retrain={sum(r['source'] == 'retrain' for r in rows)} pairs={len(pairs)}")


if __name__ == "__main__":
    main()
