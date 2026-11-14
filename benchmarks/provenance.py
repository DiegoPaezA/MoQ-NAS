"""Code and environment provenance recorded with every benchmark run.

``code_state`` identifies the exact source that produced a run, including
uncommitted work: the commit, whether the tree is dirty, and a digest of the
content of every source file Git would version (tracked or untracked, not
ignored). Two runs with the same ``source_digest`` ran the same code, whatever
the commit status.
"""
import hashlib
import importlib
import os
import platform
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_SUFFIXES = (".py", ".yaml", ".yml", ".json", ".txt")
EXCLUDED_PREFIXES = ("benchmark_configs/manifests/",)   # manifests record the digest; they are not code
LIBRARIES =("numpy", "scipy", "pymoo", "torch", "yaml", "nats_bench")


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_files():
    listing = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if listing is None:
        return []
    files = sorted({f for f in listing.split("\0")
                    if f.endswith(SOURCE_SUFFIXES) and not f.startswith(EXCLUDED_PREFIXES)})
    return [f for f in files if os.path.isfile(os.path.join(PROJECT_ROOT, f))]


def source_digest(files=None) -> str:
    h = hashlib.sha256()
    for rel in files if files is not None else source_files():
        h.update(rel.encode() + b"\0")
        with open(os.path.join(PROJECT_ROOT, rel), "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def code_state() -> dict:
    status = _git("status", "--porcelain", "--untracked-files=normal")
    files = source_files()
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
        "source_files": len(files),
        "source_digest": source_digest(files),
    }


def library_versions() -> dict:
    out = {}
    for name in LIBRARIES:
        try:
            mod = importlib.import_module(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except Exception:   # noqa: BLE001 - absence is recorded, not fatal
            out[name] = None
    return out


def environment() -> dict:
    return {"python": sys.version.split()[0], "platform": platform.platform(), "libraries": library_versions()}
