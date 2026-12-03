"""Advisory exclusive file lock shared by every on-disk cache that concurrent
runs (parallel pytest workers, two boards on one CPU) may fill at once."""

from __future__ import annotations

import contextlib
import errno
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
try:
    import msvcrt
except ImportError:  # POSIX
    msvcrt = None

# What msvcrt.locking raises while another process holds the byte; anything else is a real failure.
_BUSY = (errno.EACCES, errno.EDEADLK)


@contextlib.contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive interprocess lock on `path` (created if missing) for the block: flock on
    POSIX, msvcrt on Windows. Callers delete incomplete cache entries under it, so a platform
    with neither is refused rather than run unlocked."""
    if fcntl is None and msvcrt is None:
        raise RuntimeError(f"cannot lock {path}: this platform has neither fcntl nor msvcrt")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab", buffering=0) as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
            return
        handle.seek(0)
        while True:
            try:
                # LK_LOCK retries for about 10 s before raising; keep waiting.
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError as exc:
                if exc.errno not in _BUSY:
                    raise
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
