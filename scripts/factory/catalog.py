"""Generate a catalog batch (F0 included). No training, no optimizer.

    python scripts/factory/catalog.py --space NSS-v1a --per-stratum 1 --seed 17 --batch C000
"""
import argparse
import os

from _common import paths

from benchmark_factory.catalog import sampler, store
from benchmark_factory.search_space import get_space


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="NSS-v1a")
    ap.add_argument("--per-stratum", type=int, default=1)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--resolution", type=int, default=32)
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--base", default=None, help="factory data root (default data/factory)")
    a = ap.parse_args()
    p = paths(a.base) if a.base else paths()
    space = get_space(a.space)
    recs = sampler.depth_stratified(space, a.per_stratum, a.seed, (3, a.resolution, a.resolution), a.num_classes,
                                    batch=a.batch)
    existing = store.read_catalog(p["catalog"], space.version)
    out = os.path.join(p["catalog"], space.version, f"{a.batch}.jsonl")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: catalog batches are immutable")
    kept = store.write_batch(out, recs, existing_ids=existing)
    print(f"{out}: {len(kept)} new architectures ({len(recs) - len(kept)} already catalogued)")


if __name__ == "__main__":
    main()
