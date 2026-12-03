"""utils/file_lock.py: the lock the on-disk caches delete and publish entries under."""

from __future__ import annotations

import errno
import subprocess
import sys

import pytest

from helia_core_tester.utils import file_lock
from helia_core_tester.utils.file_lock import exclusive_lock


class _FakeMsvcrt:
    LK_LOCK, LK_UNLCK = 1, 0

    def __init__(self, errors=()):
        self.errors = list(errors)
        self.calls = []

    def locking(self, fd, mode, nbytes):
        self.calls.append((mode, nbytes))
        if mode == self.LK_LOCK and self.errors:
            raise OSError(self.errors.pop(0), "locking")


def _windows(monkeypatch, errors=()) -> _FakeMsvcrt:
    fake = _FakeMsvcrt(errors)
    monkeypatch.setattr(file_lock, "fcntl", None)
    monkeypatch.setattr(file_lock, "msvcrt", fake)
    return fake


_TRY_LOCK = (
    "import fcntl, sys\n"
    "with open(sys.argv[1], 'ab') as f:\n"
    "    try:\n"
    "        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
    "    except BlockingIOError:\n"
    "        sys.exit(3)\n"
)


@pytest.mark.skipif(file_lock.fcntl is None, reason="no fcntl")
def test_another_process_is_excluded_until_the_block_ends(tmp_path) -> None:
    lock = tmp_path / "cache" / ".k.lock"

    def other() -> int:
        return subprocess.run([sys.executable, "-c", _TRY_LOCK, str(lock)], timeout=60).returncode

    with exclusive_lock(lock):
        assert other() == 3
    assert other() == 0
    with pytest.raises(KeyError):
        with exclusive_lock(lock):
            raise KeyError("block failed")
    assert other() == 0


def test_windows_waits_while_busy_then_releases(tmp_path, monkeypatch) -> None:
    fake = _windows(monkeypatch, [errno.EDEADLK, errno.EACCES])
    with exclusive_lock(tmp_path / "cache" / ".k.lock"):
        assert fake.calls == [(fake.LK_LOCK, 1)] * 3
    assert fake.calls[3:] == [(fake.LK_UNLCK, 1)]


def test_windows_releases_when_the_block_raises(tmp_path, monkeypatch) -> None:
    fake = _windows(monkeypatch)
    with pytest.raises(KeyError):
        with exclusive_lock(tmp_path / ".k.lock"):
            raise KeyError("block failed")
    assert fake.calls == [(fake.LK_LOCK, 1), (fake.LK_UNLCK, 1)]


def test_windows_lock_failure_is_raised_without_running_the_block(tmp_path, monkeypatch) -> None:
    fake = _windows(monkeypatch, [errno.EBADF])
    with pytest.raises(OSError) as info:
        with exclusive_lock(tmp_path / ".k.lock"):
            pytest.fail("ran unlocked")
    assert info.value.errno == errno.EBADF
    assert fake.calls == [(fake.LK_LOCK, 1)]


def test_a_platform_without_a_lock_is_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(file_lock, "fcntl", None)
    monkeypatch.setattr(file_lock, "msvcrt", None)
    with pytest.raises(RuntimeError, match="neither fcntl nor msvcrt"):
        with exclusive_lock(tmp_path / ".k.lock"):
            pytest.fail("ran unlocked")
