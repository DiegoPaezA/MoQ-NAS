"""sync_push.sh (dry run in a throwaway repository): CODE_SHA, which starts remote_run.sh on the instance, is the last thing to
arrive, after the data, the guardian configuration and its credentials."""
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@unittest.skipUnless(shutil.which("git") and shutil.which("bash"), "needs git and bash")
class PushOrder(unittest.TestCase):
    def test_code_sha_arrives_last(self):
        with tempfile.TemporaryDirectory() as t:
            repo, home = os.path.join(t, "repo"), os.path.join(t, "home")
            os.makedirs(os.path.join(repo, "data", "factory"))
            os.makedirs(os.path.join(home, ".config", "b2"))
            open(os.path.join(home, ".config", "b2", "instance_credentials"), "w").close()
            open(os.path.join(repo, ".gitignore"), "w").write("data/\n")
            open(os.path.join(repo, "data", "factory", "WATCHDOG.json"), "w").write("{}")
            git = ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
            for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
                subprocess.run(git + args, check=True, capture_output=True)
            r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "factory", "vast", "sync_push.sh"), "h", "22", "--dry-run"],
                               cwd=repo, env=dict(os.environ, HOME=home), capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            cmds = [l for l in r.stdout.splitlines() if l.startswith("[dry-run]")]
            marker = [i for i, c in enumerate(cmds) if "cp /workspace/CODE_SHA /workspace/moqnas/" in c]
            self.assertEqual(marker, [len(cmds) - 1])
            for needed in ("data/factory/queue", "data/factory/WATCHDOG.json", "/root/.config/b2/credentials"):
                self.assertTrue(any(needed in c for c in cmds[:-1]), needed)


if __name__ == "__main__":
    unittest.main()
