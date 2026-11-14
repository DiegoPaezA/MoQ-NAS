"""Write the synthetic TSS table used by the smoke protocol (tests build their own in memory)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from benchmarks.spaces import NATS_TSS            # noqa: E402
from benchmarks.synthetic import synthetic_table  # noqa: E402

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/benchmarks/tables/synthetic_tss.npz"
    print(synthetic_table(NATS_TSS).save(out))
