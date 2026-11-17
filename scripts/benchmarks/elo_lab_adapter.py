"""Adapter that runs the ORIGINAL LOMONAS / IMS-LOMONAS code on the Stage A TSS protocols.

Run with the isolated environment (conda env `elo_lab`: Python 3.9, pymoo 0.6.0):

    ~/miniconda3/envs/elo_lab/bin/python scripts/benchmarks/elo_lab_adapter.py \
        --method {lomonas,ims_lomonas} --mode {campaign,fidelity,original} --seed S \
        [--protocol tss_c10_err_flops__dist1000_cap2000] [--variant lomonas] [--max_eval 3000] [--out DIR]

Modes
- campaign: Stage A protocol; every evaluation goes through benchmarks.evaluator.BenchmarkEvaluator
  (same table, trace, B_dist accounting and run_meta.json as every other arm).
- fidelity: A-V4; the adapter's problem with the ORIGINAL evaluation semantics on the exported data
  (scripts/benchmarks/elo_lab_export.py); records the sequence of evaluation calls.
- original: A-V4 reference; the ORIGINAL problem / API / evaluator classes on the same exported data;
  records the same sequence. fidelity == original  <=>  the adapter leaves the search logic intact.

The search classes are imported from the untouched repositories in ../external/elo_lab/.
Docs: docs/stages/stageA_lomonas_fidelity.md.
"""
import argparse
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXT = os.path.join(os.path.dirname(ROOT), "external", "elo_lab")
REPOS = {"lomonas": os.path.join(EXT, "LOMONAS"), "ims_lomonas": os.path.join(EXT, "IMS-LOMONAS")}
EXPORT = os.path.join(ROOT, "data", "benchmarks", "external", "elo_lab")
RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageA")
FIDELITY_RUNS = os.path.join(ROOT, "data", "benchmarks", "runs", "stageA_fidelity")

# Published configurations (docs/stages/stageA_lomonas_fidelity.md §0); never tuned.
LOMONAS_CFG = {"NF": 3, "check_all_neighbors": 0, "neighborhood_check_on_all_sols": 0, "pop_size": 20,
               "loop": 0, "debug": 0, "f0": "val_error_12", "f1": "FLOPs"}
IMS_CFG = {"nF": 3, "neighborhood_check_on_potential_sols": True, "check_limited_neighbors": True, "alpha": 210,
           "selection_method": "cdistance", "limit_Q_size": False, "base": 2, "init_popsize": 10,
           "using_archive": True, "allow_duplicates": False, "perform_termination": False, "verbose": False}
OPS = ["none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"]


def _git(repo):
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def _key(x):
    return "".join(str(int(v)) for v in x)


class TSSBackend:
    """Evaluation interface. campaign: BenchmarkEvaluator; fidelity: exported data, original semantics."""

    def __init__(self, mode, protocol_path=None, seed=None, run_dir=None, objective="params"):
        self.mode, self.calls, self.queries = mode, [], []
        if mode == "campaign":
            sys.path.insert(0, ROOT)
            from benchmarks import variants as V
            from benchmarks.evaluator import BenchmarkEvaluator
            from benchmarks.spaces import get_space
            from benchmarks.table import BenchmarkTable
            p = V.load_yaml(protocol_path)
            V.validate_protocol(p)
            spec = V.budget_spec(p)
            self.protocol, self.spec, self.cap = p, spec, int(p["budget"])
            tp = p["table"] if os.path.isabs(p["table"]) else os.path.join(ROOT, p["table"])
            self.table, self.space = BenchmarkTable.load(tp), get_space(p["space"])
            self.ev = BenchmarkEvaluator(self.table, self.space, p["objectives"],
                                         allow_test_in_search=bool(p["allow_test_in_search"]),
                                         trace_path=os.path.join(run_dir, "eval_trace.npz"),
                                         distinct_budget=spec["distinct"],
                                         request_cap=self.cap if spec["currency"] == "distinct" else None)
            if self.ev.objective_senses != ["max", "min"]:
                raise ValueError("adapter expects (validation accuracy max, cost min)")
            self.cost_col = self.ev.objective_columns[1]
        else:
            with open(os.path.join(EXPORT, "NASBench201", "[CIFAR-10]_data.p"), "rb") as f:
                self.data = pickle.load(f)["200"]
            self.objective = objective

    def query(self, x):
        """Return (error in %, cost) for genotype x; one evaluation request in campaign mode."""
        self.queries.append(_key(x))
        if self.mode == "campaign":
            names = [OPS[int(v)] for v in x]
            res = self.ev([{"candidate_id": 0}], [names])[0]
            acc, cost = res[self.ev.objective_names[0]], res[self.ev.objective_names[1]]
            return 100.0 - acc, cost
        d = self.data[_key(x)]
        return 100.0 - d["val_acc"][11] * 100, d["FLOPs" if self.objective == "FLOPs" else "params"]


def _isolate_from_project():
    """The project and the external repositories share top-level package names (algorithms, utils).
    The benchmark layer is already imported (campaign mode); drop the project packages from the import
    namespace so that the external code resolves its own modules."""
    while ROOT in sys.path:
        sys.path.remove(ROOT)
    for name in list(sys.modules):
        if name.split(".")[0] in ("algorithms", "utils", "core", "factory", "functions", "utilities"):
            del sys.modules[name]


# ===================================================================== LOMONAS (GECCO 2023 repository) ==

def _import_lomonas():
    _isolate_from_project()
    sys.path.insert(0, REPOS["lomonas"])
    stub = types.ModuleType("api_benchmarks.api_101.wrap_api")      # NB101 API needs TensorFlow; unused for NB201

    class NASBench_:
        def __init__(self, *a, **k):
            pass
    stub.NASBench_ = NASBench_
    sys.modules["api_benchmarks.api_101.wrap_api"] = stub
    import matplotlib
    matplotlib.use("Agg")
    import factory
    from algorithms.MOLS import LOMONAS
    from problems.NAS_problem import Problem
    from utils import get_hashKey
    return factory, LOMONAS, Problem, get_hashKey


def _lomonas_classes(LOMONAS, Problem, get_hashKey, backend):
    class TSSProblem(Problem):
        """Drop-in for problems.NASBench201 (same name, ops, length, sampling); evaluation via the backend."""

        def __init__(self, max_eval):
            super().__init__(max_eval, "NASBench201", "CIFAR-10")
            self.objective_0, self.objective_1 = "Validation Error", "#FLOPs"
            self.available_ops, self.maxLength = [0, 1, 2, 3, 4], 6
            self.training_based_performance_cache, self.efficiency_cache = {}, {}
            self._cost = {}

        def _get_a_compact_architecture(self):
            return np.random.choice(self.available_ops, self.maxLength)

        def _get_val_performance_metric(self, arch, **kwargs):
            if backend.mode == "fidelity":                      # original semantics: cache by isomorphism key
                h = get_hashKey(arch, "NASBench201")
                if h in self.training_based_performance_cache:
                    backend.calls.append(_key(arch))
                    return [self.training_based_performance_cache[h]], 0.0, 0.0, True
                backend.calls.append(_key(arch))
                err, cost = backend.query(arch)
                perf = np.round(err / 100, 4)
                self.training_based_performance_cache[h] = perf
                self._cost[h] = cost
                return [perf], 0.0, 0.0, False
            backend.calls.append(_key(arch))
            err, cost = backend.query(arch)                     # campaign: every genotype gets its own value
            self._cost[_key(arch)] = cost
            return [np.round(err / 100, 4)], 0.0, 0.0, False

        def _get_efficiency_metric(self, arch, **kwargs):
            if backend.mode == "fidelity":
                h = get_hashKey(arch, "NASBench201")
                if h not in self.efficiency_cache:
                    self.efficiency_cache[h] = np.round(backend.data[_key(arch)]["FLOPs"], 6)
                return [self.efficiency_cache[h]]
            return [np.round(self._cost[_key(arch)], 6)]

        def _isValid(self, arch):
            return True

    class AdapterLOMONAS(LOMONAS):
        """Original LOMONAS; only the logging hooks are replaced (they read the TEST data and plot)."""

        def log_elitist_archive(self, **kwargs):
            self.nEvals_history.append(self.n_eval)
            self.E_Archive_search_history.append(len(self.E_Archive_search.F))

        def finalize(self):
            pass

    return TSSProblem, AdapterLOMONAS


def run_lomonas(mode, seed, max_eval, backend, workdir):
    factory, LOMONAS, Problem, get_hashKey = _import_lomonas()
    c = LOMONAS_CFG
    if mode == "original":
        problem = factory.get_problems(problem_name="NAS201-C10", max_eval=max_eval, api_benchmark_path=EXPORT,
                                       pof_path=os.path.join(REPOS["lomonas"], "data", "POF"))
        problem.set_up()
        orig = problem.get_val_performance_metric

        def logged(arch, **kw):                                  # logging wrapper only
            backend.calls.append(_key(arch))
            return orig(arch, **kw)
        problem.get_val_performance_metric = logged
        opt = factory.get_optimizer(optimizer_name="LOMONAS", NF=c["NF"], check_all_neighbors=c["check_all_neighbors"],
                                    neighborhood_check_on_all_sols=c["neighborhood_check_on_all_sols"],
                                    pop_size=c["pop_size"], loop=c["loop"], debug=c["debug"])
    else:
        TSSProblem, AdapterLOMONAS = _lomonas_classes(LOMONAS, Problem, get_hashKey, backend)
        problem = TSSProblem(max_eval)
        opt = AdapterLOMONAS(name="LOMONAS")
        opt.set_hyperparameters(NF=c["NF"], check_all_neighbors=bool(c["check_all_neighbors"]),
                                neighborhood_check_on_all_sols=bool(c["neighborhood_check_on_all_sols"]),
                                debug=bool(c["debug"]))
    obj = factory.get_objectives("NASBench201", "LOMONAS")
    opt.set_hyperparameters(f0=obj["f0"], f1=obj["f1"])
    opt.reset()
    opt.set_hyperparameters(path_results=workdir)
    stopped = None
    try:
        opt.solve(problem, seed)
    except Exception as e:                                       # BudgetExhausted in campaign mode
        if type(e).__name__ != "BudgetExhausted":
            raise
        stopped = str(e)
    return {"algorithm_n_eval": int(opt.n_eval), "archive_X": [list(map(int, x)) for x in opt.E_Archive_search.X],
            "stopped": stopped, "hyperparameters": {**c, **obj}, "class": "algorithms.MOLS.LOMONAS.LOMONAS"}


# ===================================================================== IMS-LOMONAS (SWEVO 2024 repository) ==

def _evoxbench_nb201_shim():
    """evoxbench.benchmarks/__init__ needs the EvoXBench database (Django models of every benchmark).
    Only NASBench201SearchSpace (and the Benchmark/Evaluator bases) are used: load evoxbench's own
    benchmarks/nb201.py unchanged, with a placeholder for the unused database model class."""
    import importlib.util
    import evoxbench
    models = types.ModuleType("nasbench201.models")
    models.NASBench201Result = None
    sys.modules.setdefault("nasbench201", types.ModuleType("nasbench201"))
    sys.modules["nasbench201.models"] = models
    pkg = types.ModuleType("evoxbench.benchmarks")
    pkg.__path__ = [os.path.join(os.path.dirname(evoxbench.__file__), "benchmarks")]
    sys.modules["evoxbench.benchmarks"] = pkg
    spec = importlib.util.spec_from_file_location("evoxbench.benchmarks.nb201",
                                                  os.path.join(pkg.__path__[0], "nb201.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evoxbench.benchmarks.nb201"] = mod
    spec.loader.exec_module(mod)
    for k in mod.__all__:
        setattr(pkg, k, getattr(mod, k))


def _import_ims():
    _isolate_from_project()
    _evoxbench_nb201_shim()
    sys.path.insert(0, REPOS["ims_lomonas"])
    # test_suites/__init__ imports every suite (NB101 needs the EvoXBench database); register the package
    # without running its __init__ so that test_suites.utils / test_suites.nb201 load unchanged.
    ts = types.ModuleType("test_suites")
    ts.__path__ = [os.path.join(REPOS["ims_lomonas"], "test_suites")]
    sys.modules["test_suites"] = ts
    import matplotlib
    matplotlib.use("Agg")
    import factory
    from core import Evaluator, NASProblem
    from utilities import Debugger
    from evoxbench.benchmarks import NASBench201SearchSpace
    return factory, Evaluator, NASProblem, Debugger, NASBench201SearchSpace


def run_ims(mode, seed, max_eval, backend, workdir):
    factory, Evaluator, NASProblem, Debugger, NASBench201SearchSpace = _import_ims()

    class LoggingEvaluator(Evaluator):                           # logging only; caching and counting unchanged
        def __call__(self, solution):
            backend.calls.append(solution.genotypeHash)
            return super().__call__(solution)

    if mode == "original":
        os.environ["EVOXBENCH_MODEL"] = EXPORT
        from test_suites.nb201.nb201 import OurNASBench201Benchmark
        bench = OurNASBench201Benchmark(objs="err&params", dataset="cifar10", normalized_objectives=False)
        debugger = Debugger(test_suite="gecco", verbose=False)
    else:
        class TSSBenchmark:
            """Drop-in for the evoxbench benchmark: same search space class; evaluation via the backend."""
            name, dataset = "TSSBenchmark", "cifar10"

            def __init__(self):
                self.search_space = NASBench201SearchSpace()
                self.evaluator = types.SimpleNamespace(n_objs=2)

            def evaluate(self, X, true_eval=False, **kw):
                if true_eval:
                    raise RuntimeError("test evaluation requested during search")
                return np.array([list(backend.query(x)) for x in np.atleast_2d(X)], dtype=float)

        class NoTestDebugger:                                    # original Debugger reads TEST data every 100 evals
            def __init__(self):
                self.log = []

            def __call__(self, algorithm):
                algorithm.res_logged.append([algorithm.evaluator.n_eval, None, None, None])

        bench, debugger = TSSBenchmark(), NoTestDebugger()
    problem = NASProblem(bench, test_suite="gecco")
    evaluator = LoggingEvaluator(problem)
    algo = factory.get_algorithm(name="ims-lomonas", problem=problem, evaluator=evaluator, debugger=debugger,
                                 **IMS_CFG)
    stopped = None
    try:
        algo.solve(problem=problem, seed=seed, max_eval=max_eval, test_suite="gecco", verbose=False)
    except Exception as e:
        if type(e).__name__ != "BudgetExhausted":
            raise
        stopped = str(e)
    return {"algorithm_n_eval": int(evaluator.n_eval),
            "archive_X": [list(map(int, s.X)) for s in algo.archive.archive], "stopped": stopped,
            "hyperparameters": dict(IMS_CFG), "class": "algorithms.IMS_LOMONAS.IMS_LOMONAS",
            "objective_for_mode": "err&params (pid 3)" if mode != "campaign" else "protocol"}


# ==================================================================================================== main ==

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("lomonas", "ims_lomonas"), required=True)
    ap.add_argument("--mode", choices=("campaign", "fidelity", "original"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--protocol", default="tss_c10_err_flops__dist1000_cap2000")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--max_eval", type=int, default=3000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    variant = a.variant or a.method
    t0 = time.time()
    if a.mode == "campaign":
        sys.path.insert(0, ROOT)
        from benchmarks import variants as V
        ppath = os.path.join(ROOT, "benchmark_configs", "protocols", a.protocol + ".yaml")
        vpath = os.path.join(ROOT, "benchmark_configs", "variants", variant + ".yaml")
        vdoc = V.load_yaml(vpath)
        run_dir = os.path.join(a.out or RUNS, a.protocol, variant, f"seed_{a.seed:03d}")
        os.makedirs(run_dir, exist_ok=True)
        backend = TSSBackend("campaign", ppath, a.seed, run_dir)
        max_eval = backend.cap                                   # engine horizon = request cap, as every arm
        objective = None
    else:
        run_dir = os.path.join(a.out or FIDELITY_RUNS, a.method, a.mode, f"seed_{a.seed:03d}")
        os.makedirs(run_dir, exist_ok=True)
        objective = "FLOPs" if a.method == "lomonas" else "params"   # the original suites' objective pairs
        backend = TSSBackend("fidelity", objective=objective)
        max_eval = a.max_eval
    runner = run_lomonas if a.method == "lomonas" else run_ims
    if a.mode == "campaign":
        meta_path = os.path.join(run_dir, "run_meta.json")
        with open(meta_path, "w") as f:
            json.dump({"status": "running", "seed": a.seed}, f)
    info = runner(a.mode, a.seed, max_eval, backend, run_dir)
    wall = time.time() - t0
    if a.mode != "campaign":
        with open(os.path.join(run_dir, "calls.json"), "w") as f:
            json.dump({"method": a.method, "mode": a.mode, "seed": a.seed, "max_eval": max_eval,
                       "calls": backend.calls, **info}, f)
        print(a.method, a.mode, a.seed, len(backend.calls), info["algorithm_n_eval"])
        return
    ev = backend.ev
    ev.save_trace(os.path.join(run_dir, "eval_trace.npz"))
    counters = ev.counters()
    counters["engine_total_eval"] = counters["evaluation_requests"]
    counters["algorithm_internal_n_eval"] = info["algorithm_n_eval"]
    problems = []
    if counters["evaluation_requests"] > backend.cap:
        problems.append("cap exceeded")
    meta = {
        "mode": "benchmark", "runner": "scripts/benchmarks/elo_lab_adapter.py (external code via adapter)",
        "protocol": backend.protocol, "protocol_hash": V.config_hash(backend.protocol),
        "variant": vdoc, "variant_hash": V.config_hash(vdoc), "seed": a.seed, "neutral_objectives": False,
        "effective_parameters": {"algorithm": a.method, **info["hyperparameters"], "class": info["class"],
                                 "max_eval_horizon": max_eval, "evaluation_interface": "TSSBackend(campaign)",
                                 "isomorphism_cache": False, "error_rounding_decimals": 4 if a.method == "lomonas" else None},
        "external_code": {"repository": REPOS[a.method], "commit": _git(REPOS[a.method]),
                          "python": sys.version.split()[0], "pymoo": __import__("pymoo").__version__,
                          "numpy": np.__version__},
        "table": {"sha256": backend.table.sha256}, "evaluator_fingerprint": ev.fingerprint,
        "budget_policy": (f"B_dist: repeated architectures free; stop at {backend.spec['distinct']} distinct or "
                          f"{backend.cap} requests"), "budget_spec": backend.spec,
        "counters": counters, "wall_time_s": wall, "platform": platform.platform(),
        "final_archive_genotypes": info["archive_X"], "stopped_message": info["stopped"],
        "problems": problems, "status": "ok" if not problems else "failed",
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(a.method, a.protocol, a.seed, meta["status"], counters["evaluation_requests"],
          counters["unique_architectures"], counters.get("stopped_by"), f"{wall:.1f}s")


if __name__ == "__main__":
    main()
