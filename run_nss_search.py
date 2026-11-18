"""Search on the native space NSS-v1a (NSS-0). No training: the error comes from the protocol's backend.

    python run_nss_search.py --protocol nss_v1a_synthetic_flops__dist1000_cap3000 \
        --variant sb_reest10_u1nr --seeds 2001-2005 [--neutral] [--resume] [--jobs 5]

Each run writes ``<out>/<protocol>/<variant>[__neutral]/seed_<seed>/``: eval_trace.npz (with genotypes),
arch_registry.json (arch_id, canonical genotype, F0), run_meta.json, final_pmf.npy (MOQNAS) and the engine's
artefacts. See benchmarks/nss_run.py.
"""
import argparse
import os

from run_benchmark_search import parse_seeds, resolve

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "benchmarks", "runs", "nss0")


def main():
    from benchmarks.nss_run import run_nss
    ap = argparse.ArgumentParser(description="MoQ-NAS and baselines on NSS-v1a (no training).")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seeds", default="2001")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--neutral", action="store_true", help="neutral control: i.i.d. U(0,1) objectives per arch_id")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    pp, vp = resolve("protocols", a.protocol), resolve("variants", a.variant)
    seeds = parse_seeds(a.seeds)
    kw = dict(out_root=a.out, resume=a.resume, neutral=a.neutral)
    if a.jobs > 1 and len(seeds) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            futs = {s: pool.submit(run_nss, pp, vp, s, **kw) for s in seeds}
            metas = {s: f.result() for s, f in futs.items()}
    else:
        metas = {s: run_nss(pp, vp, s, **kw) for s in seeds}
    for s, m in metas.items():
        c = m["counters"]
        print(f"seed {s}: {m['status']} ({m['wall_time_s']:.1f}s, {c['unique_architectures']} arch_id, "
              f"{c['evaluation_requests']} requests, {c['synonym_requests']} synonym requests)")


if __name__ == "__main__":
    main()
