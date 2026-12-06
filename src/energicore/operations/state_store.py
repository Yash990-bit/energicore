"""Single-node atomic JSON persistence with thread + file locking and corruption detection."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


class CorruptedStateError(RuntimeError):
    """Raised when a persisted JSON state file is malformed or unreadable."""


def _get_thread_lock(path: Path) -> threading.RLock:
    resolved = path.resolve()
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[resolved] = lock
        return lock


@contextmanager
def locked_state_file(path: Path) -> Iterator[None]:
    """Acquire an in-process RLock and OS advisory flock for single-node state safety."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t_lock = _get_thread_lock(path)
    lock_file = path.with_suffix(path.suffix + ".lock")
    with t_lock:
        with lock_file.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def read_json_list(path: Path) -> list[dict[str, Any]]:
    """Read a JSON list state file; raises CorruptedStateError on invalid JSON."""
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise CorruptedStateError(f"Corrupted JSON state file {path.name}: {exc}") from exc
    if not isinstance(data, list):
        raise CorruptedStateError(f"Expected JSON list in {path.name}, got {type(data).__name__}.")
    return data


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON via same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
