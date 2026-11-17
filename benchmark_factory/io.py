"""Atomic file writes: temporary file in the same directory, fsync, rename. A crash before the rename leaves no
visible partial file (only a ``.tmp-*`` that readers ignore)."""
import json
import os
import tempfile

from .ids import canonical_json


def atomic_write_bytes(path: str, data: bytes, _fail_before_rename: bool = False):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if _fail_before_rename:                     # test hook: simulated crash
            raise RuntimeError("simulated crash before rename")
        os.replace(tmp, path)
        try:
            dfd = os.open(d, os.O_RDONLY)
            os.fsync(dfd)
            os.close(dfd)
        except OSError:
            pass
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_json(path: str, obj, pretty: bool = True, **kw):
    text = json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) if pretty else canonical_json(obj)
    atomic_write_bytes(path, (text + "\n").encode("utf-8"), **kw)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)
