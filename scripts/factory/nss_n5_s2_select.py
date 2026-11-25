"""S2 (surrogate plan v2, §2.1): choose the 500 architectures (400 train + 100 val) to label with F2. Label-free: roles come
from the catalog manifests, FLOPs and families from the catalog records; the F2 calibration ids are excluded.

    python scripts/factory/nss_n5_s2_select.py [--check-only]

Writes data/factory/catalog/NSS-v1a/s2_selection_v1.json (immutable: an existing file is verified, never overwritten).
"""
import argparse
import json
import os
from collections import Counter

from _common import paths
import _prepare as Q

from benchmark_factory import ids
from benchmark_factory.catalog import f2_selection as S
from benchmark_factory.catalog.selection import dominant_family
from benchmark_factory.io import atomic_write_json

NAME = "s2_selection_v1.json"


def build(p):
    root = os.path.join(p["catalog"], "NSS-v1a")
    roles = {r["arch_id"]: r["role"] for r in json.load(open(os.path.join(root, "catalog_c10_v1.json")))["cifar10"]}
    roles.update({r["arch_id"]: r["role"] for r in json.load(open(os.path.join(root, "c003_extension_v1.json")))["rows"]})
    recs = Q.records(p, ("C000", "C001", "C003"))
    rows = [{"arch_id": a, "role": roles[a], "flops": recs[a]["static"]["flops"], "family": dominant_family(recs[a]["spec"])}
            for a in sorted(roles)]
    if len(rows) != 1500:
        raise SystemExit(f"expected 1500 labeled architectures, found {len(rows)}")
    calib = {j["arch_id"] for j in json.load(open(os.path.join(p["queue"], "n5_calibration_f2_c10_matrix.json")))["jobs"]}
    chosen, info = S.select_s2(rows, excluded=calib)
    assert not ({r["arch_id"] for r in chosen} & calib) and all(roles[r["arch_id"]] != "test" for r in chosen)
    return {"name": "s2_selection_v1", "plan": "NSS_surrogate_validation_plan_v2.md section 2.1", "status": "label_free",
            "info": info, "excluded_calibration": len(calib), "n": len(chosen),
            "rows": [{"arch_id": r["arch_id"], "role": r["role"], "stratum": r["stratum"]} for r in chosen]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args(argv)
    p = paths(a.base) if a.base else paths()
    sel = build(p)
    path = os.path.join(p["catalog"], "NSS-v1a", NAME)
    if os.path.exists(path):
        if json.load(open(path)) != json.loads(json.dumps(sel)):
            raise SystemExit(f"{path} exists and differs from the rule's output")
        status = "verified"
    elif a.check_only:
        status = "not written (check-only)"
    else:
        atomic_write_json(path, sel)
        status = "written"
    h = ids.sha256_hex(ids.canonical_json(sel["rows"]))[:16]
    print(f"S2 selection: {sel['n']} architectures {dict(Counter(r['role'] for r in sel['rows']))}; pool {sel['info']['pool']}; "
          f"rows hash {h}; {NAME}: {status}")
    fam = Counter((r['stratum'][0], r['stratum'][1]) for r in sel["rows"])
    print("strata (FLOPs tercile, family):", dict(sorted(fam.items())))


if __name__ == "__main__":
    main()
