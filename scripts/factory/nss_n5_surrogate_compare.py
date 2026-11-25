"""N5: descriptive comparison of the 500-label and the 1500-label surrogates on the SAME 150 test architectures (and on the original
50). It reloads the pickled final models written by nss_n5_surrogate.py; it fits and selects nothing. This is a read of the test set
for the 500-label model, outside the plan's "once per final model" accounting, and must be reported as such.

    python scripts/factory/nss_n5_surrogate_compare.py
"""
import json
import os
import pickle
import warnings

from _common import paths

import nss_n5_surrogate as N
from benchmark_factory.surrogate import criteria as C

warnings.filterwarnings("ignore")


def main():
    p = paths()
    ana = os.path.join(os.path.dirname(p["queue"]), "analysis")
    n4 = os.path.join(ana, "n4_catalog_c10.json")
    ids, X, y, role, flops, fam = N.load(p, [n4, os.path.join(ana, "n5_c003_f1_c10.json")])
    original = {r["arch_id"] for r in json.load(open(n4))["rows"]}
    te = role == "test"
    out = {}
    for tag, f in (("m500", "n5_surrogate_c10_500.pkl"), ("m1500", "n5_surrogate_c10.pkl")):
        d = pickle.load(open(os.path.join(ana, f), "rb"))
        for sub, mask in (("test150", te), ("test50", te & [i in original for i in ids])):
            mu, sd = d["model"].predict(X[mask])
            half = C.Z80 * d["selected"]["interval_scale"] * sd
            out.setdefault(tag, {})[sub] = dict(C.evaluate(y[mask], mu, mu - half, mu + half, flops[mask], N.SEED_SD), model=d["selected"]["model"])
    json.dump(out, open(os.path.join(ana, "n5_surrogate_compare_c10.json"), "w"), indent=1)
    for t, v in out.items():
        for s, r in v.items():
            print(t, s, r["n"], r["model"], round(r["A1"]["rho"], 3), round(r["A4"]["dominance_error"], 3), round(r["A6"]["mae"], 3))


if __name__ == "__main__":
    main()
