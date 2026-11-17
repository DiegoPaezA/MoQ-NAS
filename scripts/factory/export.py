"""Export the completed results of a campaign as a frozen table with its manifest.

    python scripts/factory/export.py --campaign dry0 --name factory_data_dry0 [--results-root extra/results ...]
"""
import argparse
import os

from _common import paths

from benchmark_factory.catalog import store
from benchmark_factory.datasets.splits import load_manifest
from benchmark_factory.exports.table import export
from benchmark_factory.results.merge import merge
from benchmark_factory.scheduler.queue import Queue
from benchmark_factory.trainer import protocol as P
from benchmark_factory.worker import protocol_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--results-root", nargs="*", default=[])
    ap.add_argument("--base", default=None)
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    q = Queue(os.path.join(p["queue"], f"{a.campaign}.sqlite"))
    jobs = {j["job_id"]: j for j, *_ in q.jobs(a.campaign)}
    merged, conflicts = merge([p["results"]] + a.results_root)
    results = {k: v for k, v in merged.items() if k in jobs}
    catalog, protocols, splits = {}, {}, {}
    for j in jobs.values():
        catalog.update(store.read_catalog(p["catalog"], j["space_version"]))
        protocols[j["protocol_id"]] = P.load(protocol_path(p["protocols"], j["train_protocol_version"]))
        splits[j["split_id"]] = load_manifest(p["splits"], j["split_id"])
    if os.path.exists(os.path.join(p["exports"], a.name)):
        raise SystemExit("exports are immutable: choose a new name")
    d, man = export(results, catalog, protocols, splits, p["exports"], a.name)
    print(d, man["rows"], "rows; conflicts:", len(conflicts))


if __name__ == "__main__":
    main()
