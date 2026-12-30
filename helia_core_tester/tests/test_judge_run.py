"""Leg runs, bounded commands, diffs and sizes."""

from __future__ import annotations

import inspect
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from helia_core_tester.hardware.toolchain import toolchain_spec
from helia_core_tester.judge import run as judge
from helia_core_tester.tests.judge_helpers import FakeBoard, JudgeFolder, _judge, _leg, ws  # noqa: F401


@pytest.mark.parametrize("booked, fits", [(False, 100), (True, 90)])
@pytest.mark.parametrize("spare", [-1, 0])
def test_retry_needs_room(ws: JudgeFolder, tmp_path: Path, monkeypatch, booked: bool, fits: int, spare: int) -> None:
    clock = [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(judge, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    board = FakeBoard(["", _leg("pass")])
    verdict, tries = judge.run_leg(ws, ws.load()[0], ws.agent, "x1", "tcm", tmp_path, fits + spare, board, booked)
    # The pause, a lock wait, an eval.
    if spare < 0:
        assert (verdict, tries, clock[0], len(board.calls)) == (judge.BOARD_FAILED, 1, 0, 1)
    else:
        assert (verdict["verdict"], tries, clock[0], len(board.calls)) == ("pass", 2, 30, 2)
        assert board.calls[1][board.calls[1].index("timeout") + 1] == "60"


@pytest.mark.parametrize("booked, least", [(False, 70), (True, 60)])
def test_no_room_runs_nothing(ws: JudgeFolder, tmp_path: Path, monkeypatch, booked: bool, least: int) -> None:
    monkeypatch.setattr(judge, "time", SimpleNamespace(monotonic=lambda: 0.0))
    board = FakeBoard([])
    got = judge.run_leg(ws, ws.load()[0], ws.agent, "x1", "tcm", tmp_path, least - 1, board, booked)
    assert got == (judge.BOARD_FAILED, 0) and board.calls == []


def test_run_bounded_kills_on_deadline() -> None:
    import time

    start = time.monotonic()
    with pytest.raises(judge.OutOfTime):
        judge.run_bounded(["sh", "-c", "sleep 30 & sleep 30"], time.monotonic() + 0.5)
    assert time.monotonic() - start < 5
    assert judge.run_bounded(["sh", "-c", "echo hi"], time.monotonic() + 5).stdout == "hi\n"
    assert judge.run_bounded(["pwd"], time.monotonic() + 5, cwd=Path("/")).stdout == "/\n"


def test_dead_parent_keeps_the_lock(tmp_path: Path) -> None:
    import signal
    import sys
    import time

    path = tmp_path / "lock"
    code = ("import sys, time; from pathlib import Path\n"
            "from helia_core_tester.judge import run as judge\n"
            "with judge.file_lock(Path(sys.argv[1])) as lock:\n"
            "    judge.run_bounded(['sh', '-c', 'echo up; sleep 2'], time.monotonic() + 30, stdout=sys.stdout, lock=lock)\n")
    parent = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True)
    assert parent.stdout.readline() == "up\n"
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    with pytest.raises(judge.LockBusy), judge.file_lock(path, time.monotonic()):
        pass
    # Free once the orphan ends.
    with judge.file_lock(path, time.monotonic() + 20):
        pass


def test_run_bounded_kills_when_interrupted(tmp_path: Path, monkeypatch) -> None:
    import time

    real, calls = subprocess.Popen.communicate, []

    def interrupted(self, *args, **kwargs):
        calls.append(self)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        judge.run_bounded(["sleep", "30"], time.monotonic() + 20)
    assert calls[0].returncode == -9


def test_run_check_times_out(ws: JudgeFolder, monkeypatch) -> None:
    campaign, _ = ws.load()

    def slow(*args, **kwargs):
        raise judge.OutOfTime

    monkeypatch.setattr(judge, "_check_steps", slow)
    ok, out = judge.run_check(ws, campaign, "b" * 40, ws.agent, ws.check_dir, deadline=0.0)
    assert not ok and "timed out" in out["check"]["error"]


def test_judge_tree_rejected(ws: JudgeFolder, tmp_path: Path) -> None:
    checked = {"check": {"ok": False}, "build": "skipped: check failed"}
    judged = _judge(ws, tmp_path / "out", FakeBoard([]), checker=lambda *args: (False, checked))
    assert judged == judge.Judged(ok=False, checked=checked, size={"error": "no build"}, diff=judged.diff, legs={},
                                  attempts={}, infra=False, overall="rejected")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["x1.diff"]


def test_judge_skips_the_ledger() -> None:
    assert "ledger" not in inspect.getsource(judge)


def test_tree_diff_follows_no_link(ws: JudgeFolder, tmp_path: Path) -> None:
    (tmp_path / "seed").write_text("s3cret\n")
    source, base = ws.submit_dir / "tree" / "Source", ws.base / "Source"
    plain = judge.tree_diff(ws, ws.submit_dir / "tree")
    # The header matches a plain diff's.
    want = subprocess.run(["diff", "-ruN", "base/Source", "submit/tree/Source"], cwd=ws.root, capture_output=True).stdout
    assert plain == want and plain.startswith(b"diff -ruN base/Source/a.c submit/tree/Source/a.c\n")
    (source / "new.c").symlink_to(tmp_path / "seed")
    assert judge.tree_diff(ws, ws.submit_dir / "tree") == plain
    # A linked file or tree stays closed too.
    (base / "b.c").write_text("int b;\n")
    (source / "b.c").symlink_to(tmp_path / "seed")
    diff = judge.tree_diff(ws, ws.submit_dir / "tree")
    assert b"s3cret" not in diff and plain in diff
    shutil.rmtree(source)
    source.symlink_to(tmp_path)
    assert b"s3cret" not in judge.tree_diff(ws, ws.submit_dir / "tree")


def test_size_delta() -> None:
    out = judge.size_delta({"a.o": 100, "b.o": 50}, {"a.o": 120, "b.o": 50, "c.o": 8})
    assert out == {"kernel_text_bytes": [150, 178], "delta_bytes": 28, "changed_objects": {"a.o": [100, 120], "c.o": [0, 8]}}


def test_atfe_needs_atfe_root(tmp_path: Path, monkeypatch) -> None:
    clang = tmp_path / "clang"
    clang.write_text("#!/bin/sh\necho 18.0.0\n")
    clang.chmod(0o755)
    monkeypatch.delenv("ATFE_ROOT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    spec = toolchain_spec("atfe")
    # PATH clang is not ATfE.
    assert spec.installed() is None
    with pytest.raises(FileNotFoundError, match="ATFE_ROOT"):
        spec.objdump()
