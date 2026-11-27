"""Unattended runner on a server and the preparation of the verification queue. No GPU: the worker process is faked or is
a real CPU worker that is killed, and every probe is injected."""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "factory", "server"))

import nss_n6_verify_prepare as V  # noqa: E402
import unattended_runner as R  # noqa: E402

from benchmark_factory.scheduler.queue import Queue  # noqa: E402


def job(i, campaign="c1"):
    from benchmark_factory import schemas
    from benchmark_factory.datasets import loaders as L
    j = {k: "x" for k in ("arch_id", "space_version", "dataset_version", "split_id", "protocol_id", "train_protocol_version")}
    j.update({"job_id": f"j{i}", "eval_id": f"j{i}", "architecture_manifest_hash": "h", "dataset_id": L.SYNTHETIC_ID,
              "split_role": "D", "input_resolution": [8, 8], "fidelity_id": "F3", "training_seed": 1,
              "metric_protocol": "validation_only", "campaign": campaign, "campaign_role": "D", "num_classes": 2,
              "schema_version": schemas.SCHEMA_VERSION})
    return j


def make_queue(base, n=3, campaign="c1"):
    os.makedirs(os.path.join(base, "queue"), exist_ok=True)
    q = Queue(R.files(base, campaign)["queue"])
    q.create_campaign(campaign, "D", "dry_run")
    for i in range(n):
        q.enqueue(job(i, campaign), "test_only", True, now=1.0 + i)
    return q


class Done:
    returncode = 0

    def poll(self):
        return 0


class Runner(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.base, True)

    def test_decide(self):
        c = {"queued": 1}
        self.assertEqual(R.decide({"completed": 3, "failed_final": 1}, False, 100, 0)[0], "done")
        self.assertEqual(R.decide(c, True, 100, 0)[0], "stop")
        self.assertEqual(R.decide(c, False, 1.0, 0)[0], "wait")
        self.assertEqual(R.decide(c, False, 100, None)[0], "wait")
        self.assertEqual(R.decide(c, False, 100, 20000)[0], "wait")
        self.assertEqual(R.decide(c, False, 100, 5)[0], "run")

    def test_release_running_keeps_other_campaigns(self):
        q = make_queue(self.base)
        q.claim("w1")
        self.assertEqual(q.release_running("other", "x"), [])
        self.assertEqual(q.release_running("c1", "restart"), ["j0"])
        self.assertEqual(q.counts("c1"), {"queued": 3})
        self.assertEqual(q.claim("w2")["attempt"], 2)

    def test_temporaries_and_unreadable_checkpoints(self):
        d = os.path.join(self.base, "checkpoints", "j0")
        os.makedirs(d)
        open(os.path.join(d, ".tmp-abc"), "w").close()
        open(os.path.join(d, "last.pt"), "wb").write(b"truncated")
        self.assertEqual(R.clean_temporaries(self.base), 1)
        bad = R.set_aside_unreadable(self.base, ["j0", "j1"], R._torch_load)
        self.assertEqual([b[0] for b in bad], ["j0"])
        self.assertFalse(os.path.exists(os.path.join(d, "last.pt")))
        self.assertTrue(any(n.startswith("last.pt.unreadable-") for n in os.listdir(d)))

    def test_loop_waits_for_the_gpu_runs_everything_and_marks_done(self):
        q = make_queue(self.base)
        q.claim("dead worker")                                  # left running by a power cut
        used = [30000, 30000, 0]

        def launch():
            c = q.claim("w")
            q.complete(c["job"]["job_id"], "w", "path")
            return Done()
        out = R.run_loop(self.base, "c1", 0, launch=launch, gpu_probe=lambda g: used.pop(0) if used else 0,
                         sleep=lambda s: None, free_gb=lambda: 100, prepare=lambda env: None, poll_s=0)
        self.assertEqual(out, "done")
        self.assertEqual(q.counts("c1"), {"completed": 3})
        self.assertTrue(os.path.exists(R.files(self.base, "c1")["done"]))
        self.assertEqual([e[3] for e in q.events("j0") if e[1] == "running"], [1, 2])   # waiting consumed no attempt

    def test_a_dead_worker_is_re_queued_at_once(self):
        q = make_queue(self.base, 1)

        class Dead(Done):
            returncode = -9
        runs = []

        def launch():
            c = q.claim("w")
            runs.append(c["attempt"])
            if len(runs) == 1:
                return Dead()
            q.complete(c["job"]["job_id"], "w", "path")
            return Done()
        out = R.run_loop(self.base, "c1", 0, launch=launch, gpu_probe=lambda g: 0, sleep=lambda s: None,
                         free_gb=lambda: 100, prepare=lambda env: None, poll_s=0)
        self.assertEqual((out, runs), ("done", [1, 2]))

    def test_single_copy_and_stop(self):
        import fcntl
        make_queue(self.base, 1)
        f = R.files(self.base, "c1")
        os.makedirs(f["dir"])
        with open(f["lock"], "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(R.run_loop(self.base, "c1", 0), "locked")
        open(f["stop"], "w").close()
        self.assertEqual(R.run_loop(self.base, "c1", 0, gpu_probe=lambda g: 0, free_gb=lambda: 100), "stop")

    def test_crontab_keeps_other_lines(self):
        other = "0 3 * * * /usr/bin/backup\n"
        one = R.crontab_with(other, "c1", "python run")
        self.assertEqual(one, R.crontab_with(one, "c1", "python run"))
        self.assertIn("@reboot python run # moqnas-runner:c1\n", one)
        self.assertIn("*/10 * * * * python run # moqnas-runner:c1\n", one)
        self.assertEqual(R.crontab_without(one, "c1"), other)
        self.assertIn("moqnas-runner:c10", R.crontab_without(R.crontab_with(one, "c10", "x"), "c1"))


class PowerCut(unittest.TestCase):
    """A training process killed in the middle (no cleanup) resumes from its epoch checkpoint with the same curves."""

    def test_kill_and_resume(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        script = os.path.join(d, "t.py")
        open(script, "w").write(textwrap.dedent(f"""
            import json, sys, time
            sys.path.insert(0, {ROOT!r})
            import torch
            from benchmark_factory.trainer.loop import train_and_validate
            torch.set_num_threads(1)
            torch.manual_seed(1)
            data = [(torch.randn(8, 4, generator=torch.Generator().manual_seed(i)), torch.arange(8) % 2) for i in range(4)]
            model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.Dropout(0.3), torch.nn.Linear(16, 2))
            p = dict(precision="fp32", optimizer="SGD", learning_rate=0.1, weight_decay=0.0, momentum=0.9, nesterov=False,
                     lr_scheduler="cosine", epochs=6, eval_window=6, aggregation="last", grad_clip_norm=None,
                     max_wall_s=600, protocol_id="p")
            def slow(e):
                print(e, flush=True)
                if sys.argv[2] == "slow":
                    time.sleep(0.5)
            o = train_and_validate(model, data, data, p, "e", ckpt_root=sys.argv[1], on_epoch_end=slow)
            print(json.dumps([o["resumed"], o["curves"]["train_loss"]]), flush=True)
        """))
        def run(root, mode):
            out = subprocess.run([sys.executable, script, root, mode], capture_output=True, text=True, check=True)
            return out.stdout.strip().splitlines()[-1]
        import json
        whole = json.loads(run(os.path.join(d, "whole"), "fast"))
        cut = os.path.join(d, "cut")
        proc = subprocess.Popen([sys.executable, script, cut, "slow"], stdout=subprocess.PIPE, text=True)
        for line in proc.stdout:
            if line.strip() == "3":
                break
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait()
        proc.stdout.close()
        resumed = json.loads(run(cut, "fast"))
        self.assertEqual((whole[0], resumed[0]), (False, True))
        self.assertEqual(whole[1], resumed[1])


class VerificationPlan(unittest.TestCase):
    finals = {"A": [{"arch_id": f"a{i}", "tranche": 1 + i % 2} for i in range(6)],
              "B": [{"arch_id": f"b{i}", "tranche": 1 + i % 2} for i in range(4)],
              "C": {"arch_ids": ["a0", "a1"], "training_seeds": [2, 3]}}

    def test_blocks_order_and_repeatability(self):
        rows = V.plan(self.finals)
        self.assertEqual(len(rows), 14)
        self.assertEqual([r["tranche"] for r in rows], [1] * 5 + [2] * 9)
        self.assertEqual(rows, V.plan(self.finals))
        self.assertEqual(sorted((r["arch_id"], r["training_seed"]) for r in rows if r["block"] == "C"),
                         [("a0", 2), ("a0", 3), ("a1", 2), ("a1", 3)])

    def test_duplicates_are_refused(self):
        bad = {**self.finals, "C": {"arch_ids": ["a0"], "training_seeds": [1]}}
        with self.assertRaises(ValueError):
            V.plan(bad)

    def test_queue_keeps_the_claim_order(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        jobs = [job(i) for i in (3, 0, 2, 1)]
        q = Queue(os.path.join(d, "q.sqlite"), max_attempts=V.MAX_ATTEMPTS)
        q.create_campaign("c1", "D", "dry_run")
        for i, j in enumerate(jobs):
            q.enqueue(j, "test_only", True, now=1.0 + i)
        self.assertEqual([q.claim("w")["job"]["job_id"] for _ in jobs], ["j3", "j0", "j2", "j1"])


if __name__ == "__main__":
    unittest.main()
