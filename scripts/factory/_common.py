import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

FACTORY = os.path.join(ROOT, "data", "factory")
PROTOCOLS = os.path.join(ROOT, "benchmark_configs", "factory", "protocols")


def paths(base=FACTORY):
    return {"catalog": os.path.join(base, "catalog"), "splits": os.path.join(base, "splits"),
            "queue": os.path.join(base, "queue"), "results": os.path.join(base, "results"),
            "checkpoints": os.path.join(base, "checkpoints"), "exports": os.path.join(base, "exports"),
            "data": os.path.join(ROOT, "datasets"), "protocols": PROTOCOLS}
