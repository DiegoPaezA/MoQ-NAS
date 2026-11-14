"""Code provenance recorded with every run (roadmap stage 0)."""
import unittest

from benchmarks.provenance import code_state, source_digest, source_files
from tests.benchmarks._helpers import Workspace


class Provenance(unittest.TestCase):
    def test_digest_is_stable_and_covers_the_benchmark_code(self):
        files = source_files()
        self.assertIn("benchmarks/evaluator.py", files)
        self.assertIn("algorithms/qnas/moqnas.py", files)
        self.assertFalse(any(f.startswith("benchmark_configs/manifests/") for f in files))
        self.assertEqual(source_digest(files), source_digest(files))
        self.assertNotEqual(source_digest(files), source_digest(files[:-1]))

    def test_run_meta_records_code_and_environment(self):
        ws = Workspace(budget=60)
        try:
            meta = ws.run("random_search")
            state = code_state()
            self.assertEqual(meta["code"]["source_digest"], state["source_digest"])
            self.assertEqual(meta["code"]["commit"], state["commit"])
            self.assertIn("numpy", meta["environment"]["libraries"])
        finally:
            ws.cleanup()


if __name__ == "__main__":
    unittest.main()
