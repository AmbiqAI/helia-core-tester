"""Leg runs, bounded commands, diffs and sizes."""

from __future__ import annotations

import dataclasses
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from helia_core_tester.hardware.toolchain import toolchain_spec
from helia_core_tester.judge import run as judge
from helia_core_tester.judge.legs import eval_view
from helia_core_tester.tests.judge_helpers import (  # noqa: F401
    FakeBoard, JudgeFolder, _judge, _keyed_check, _leg, atfe_root, legs_run, make_spec, replace_spec, ws,
)
from helia_core_tester.tests.test_judge_verdict import CRASH, HANG, HangBoard

LEGS4 = ["tcm", "mram", "tcm-atfe", "mram-atfe"]


@pytest.fixture
def no_pause(monkeypatch) -> None:
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)


# --- which legs run ---------------------------------------------------------------------


@pytest.mark.parametrize("legs, toolchains, order", [
    (("sram", "tcm", "mram"), ("gcc",), ["tcm", "mram", "sram"]),
    (("mram", "tcm"), ("gcc",), ["tcm", "mram"]),
    # Compilers keep the spec's order.
    (("mram", "tcm"), ("atfe", "gcc"), ["tcm-atfe", "mram-atfe", "tcm", "mram"]),
])
def test_leg_order(legs, toolchains, order: list[str]) -> None:
    spec = dataclasses.replace(make_spec(), legs=legs, toolchains=toolchains)
    assert [leg.name for leg in judge.leg_order(spec)] == order


@pytest.mark.parametrize("first, reason", [
    (_leg("fail"), "tcm was fail"), (_leg("no_gain"), "tcm did not pass"),
    (_leg("not_comparable"), "tcm was not_comparable"),
    ({"verdict": "rejected", "stage": "objects", "findings": [{"rule": "x"}]}, "tcm was rejected"),
])
def test_mram_needs_a_tcm_pass(ws: JudgeFolder, tmp_path: Path, first: dict, reason: str) -> None:
    # tcm still runs first.
    replace_spec(ws, legs=("mram", "tcm"))
    board = FakeBoard([first])
    judged = _judge(ws, tmp_path / "out", board)
    assert legs_run(board) == ["tcm"] and judged.attempts == {"tcm": 1}
    assert judged.legs == {"tcm": first, "mram": {"verdict": "skipped", "reason": reason}}
    assert (judged.ok, judged.infra, judged.overall) == (True, False, first["verdict"])


def test_sram_needs_an_mram_pass(ws: JudgeFolder, tmp_path: Path) -> None:
    replace_spec(ws, legs=("sram", "tcm", "mram"))
    board = FakeBoard([_leg("pass"), _leg("no_gain")])
    judged = _judge(ws, tmp_path / "one", board)
    assert legs_run(board) == ["tcm", "mram"] and judged.overall == "no_gain"
    assert judged.legs["sram"] == {"verdict": "skipped", "reason": "mram did not pass"}
    board = FakeBoard([_leg("pass"), _leg("pass"), _leg("fail")])
    judged = _judge(ws, tmp_path / "two", board)
    assert legs_run(board) == ["tcm", "mram", "sram"] and judged.overall == "fail"


def test_every_toolchain_leg_runs(ws: JudgeFolder, tmp_path: Path, atfe_root: Path) -> None:
    replace_spec(ws, toolchains=("gcc", "atfe"))
    board = FakeBoard([{**_leg("pass"), "families": {"depthwise": {"geomean_speedup": gain}}}
                       for gain in (1.2, 1.1, 1.05, 1.0)])
    judged = _judge(ws, tmp_path / "out", board, _keyed_check)
    assert judged.overall == "pass" and legs_run(board) == list(judged.legs) == LEGS4
    view = eval_view(judged.legs, ws.load()[0].runs, judged.size)
    assert view["toolchains"] == {"gcc": {"geomean": round((1.2 * 1.1) ** 0.5, 4), "size_delta": 64},
                                  "atfe": {"geomean": round(1.05 ** 0.5, 4), "size_delta": 48}}
    assert [name for name, leg in view["legs"].items() if "hints" in leg] == ["tcm"]


def test_gates_are_per_toolchain(ws: JudgeFolder, tmp_path: Path, atfe_root: Path) -> None:
    replace_spec(ws, toolchains=("gcc", "atfe"))
    board = FakeBoard([_leg("no_gain"), _leg("pass"), _leg("pass")])
    judged = _judge(ws, tmp_path / "one", board, _keyed_check)
    # atfe still runs after gcc no_gain.
    assert legs_run(board) == ["tcm", "tcm-atfe", "mram-atfe"] and judged.overall == "no_gain"
    assert list(judged.legs) == LEGS4
    assert judged.legs["mram"] == {"verdict": "skipped", "reason": "tcm did not pass"}
    # A fail settles every compiler.
    board = FakeBoard([_leg("pass"), _leg("pass"), _leg("fail")])
    judged = _judge(ws, tmp_path / "two", board, _keyed_check)
    assert legs_run(board) == LEGS4[:3] and judged.overall == "fail"
    assert judged.legs["mram-atfe"] == {"verdict": "skipped", "reason": "tcm-atfe was fail"}
    board = FakeBoard([_leg("fail")])
    assert list(_judge(ws, tmp_path / "three", board, _keyed_check).legs) == LEGS4 and legs_run(board) == ["tcm"]


def test_one_toolchain_view_is_flat(ws: JudgeFolder, tmp_path: Path) -> None:
    judged = _judge(ws, tmp_path / "out", FakeBoard([_leg("pass"), _leg("pass")]))
    view = eval_view(judged.legs, ws.load()[0].runs, judged.size)
    assert "toolchains" not in view and view["code_size"] == {"delta_bytes": 64}


@pytest.mark.parametrize("version, drift", [("21.0.0", True), ("22.1.0", False)])
def test_toolchain_drift(atfe_root: Path, version: str, drift: bool) -> None:
    spec = make_spec(toolchains=["gcc", "atfe"])
    facts = {"toolchains": {"gcc": None, "atfe": {"name": "atfe", "version": version}}}
    assert judge.toolchain_drift(spec, facts) is drift


# --- commands, retries and time ---------------------------------------------------------


def test_leg_command(ws: JudgeFolder) -> None:
    spec, tree = ws.load()[0], ws.submit_dir / "tree"
    plain = ["timeout", "300", "uv", "--directory", str(ws.tester), "run", "-q", "helia_core_tester", "candidate",
             "eval", "--kernels", str(tree), "--baseline", str(ws.baseline("tcm"))]
    assert judge.leg_command(ws, spec, tree, "tcm", 300) == plain
    spec = dataclasses.replace(spec, min_score=0.0)
    assert judge.leg_command(ws, spec, tree, "tcm", 300) == [*plain, "--min-score", "0.0"]


@pytest.mark.parametrize("deadline, times", [
    (1000, (600, 300)), (540, (240, 300)), (120, (10, 110)), (70, (10, 60)), (69, None)])
def test_budget_fits_the_deadline(monkeypatch, deadline: int, times: tuple | None) -> None:
    monkeypatch.setattr(judge, "time", SimpleNamespace(monotonic=lambda: 0.0))
    assert judge._budget(make_spec(), deadline) == times


@pytest.mark.parametrize("outputs, attempts, infra, overall", [
    ([_leg("pass"), _leg("pass")], {"tcm": 1, "mram": 1}, False, "pass"),
    ([_leg("pass"), "", ""], {"tcm": 1, "mram": 2}, True, "error"),
    (["", _leg("pass"), _leg("no_gain")], {"tcm": 2, "mram": 1}, False, "no_gain"),
    ([{"verdict": "refused", "stage": "tester"}] * 2, {"tcm": 2}, True, "error"),
    # The candidate's own faults count.
    ([CRASH, CRASH], {"tcm": 2}, False, "error"),
    ([CRASH, ""], {"tcm": 2}, False, "error"),
    ([CRASH, _leg("fail")], {"tcm": 2}, False, "fail"),
])
def test_retries(ws: JudgeFolder, tmp_path: Path, no_pause, outputs, attempts, infra, overall) -> None:
    board = FakeBoard(outputs)
    judged = _judge(ws, tmp_path / "out", board)
    assert (judged.attempts, judged.infra, judged.overall) == (attempts, infra, overall) and board.outputs == []
    if outputs[0] == CRASH and overall == "error":
        # A busy retry hides no crash.
        assert judged.legs["tcm"] == CRASH


def test_hang_is_not_retried(ws: JudgeFolder, tmp_path: Path) -> None:
    judged = _judge(ws, tmp_path / "out", HangBoard([HANG]))
    assert judged.legs["tcm"] == {"verdict": "error", "stage": "run", "reason": "eval timed out after 300 s"}
    assert judged.attempts == {"tcm": 1} and not judged.infra


def test_infra_after_a_skip(ws: JudgeFolder, tmp_path: Path, atfe_root: Path, no_pause) -> None:
    replace_spec(ws, toolchains=("gcc", "atfe"))
    judged = _judge(ws, tmp_path / "out", FakeBoard([_leg("no_gain"), "", ""]), _keyed_check)
    assert (judged.infra, judged.overall, judged.attempts) == (True, "error", {"tcm": 1, "tcm-atfe": 2})
    assert judged.legs["tcm-atfe"] == judge.BOARD_FAILED and "mram-atfe" not in judged.legs


@pytest.mark.parametrize("outputs, files", [
    ([_leg("pass"), _leg("no_gain")], ["mram.1.json", "mram.err", "tcm.1.json", "tcm.err"]),
    ([_leg("fail")], ["tcm.1.json", "tcm.err"]),
    # Raw legs stay after infra failures.
    ([_leg("pass"), "", ""], ["mram.1.json", "mram.2.json", "mram.err", "tcm.1.json", "tcm.err"]),
])
def test_judge_tree_files(ws: JudgeFolder, tmp_path: Path, capsys, no_pause, outputs, files) -> None:
    out, board = tmp_path / "out", FakeBoard(outputs)
    judged = _judge(ws, out, board)
    assert judged.legs["tcm"] == outputs[0] and list(judged.legs) == ["tcm", "mram"]
    assert judged.size == {"delta_bytes": 64} and judged.checked["build"] == "ok"
    assert sorted(p.name for p in out.iterdir()) == sorted(["x1.diff", *(f"x1.{name}" for name in files)])
    assert (out / "x1.diff").read_bytes() == judged.diff and capsys.readouterr().out == ""
    # Every leg judges the frozen copy.
    assert {cmd[cmd.index("--kernels") + 1] for cmd in board.calls} == {str(ws.submit_dir / "tree")}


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
    spec, _ = ws.load()

    def slow(*args, **kwargs):
        raise judge.OutOfTime

    monkeypatch.setattr(judge, "_check_steps", slow)
    ok, out = judge.run_check(ws, spec, "b" * 40, ws.agent, ws.check_dir, deadline=0.0)
    assert not ok and "timed out" in out["check"]["error"]


def test_judge_tree_rejected(ws: JudgeFolder, tmp_path: Path) -> None:
    checked = {"check": {"ok": False}, "build": "skipped: check failed"}
    judged = _judge(ws, tmp_path / "out", FakeBoard([]), checker=lambda *args: (False, checked))
    assert judged == judge.Judged(ok=False, checked=checked, size={"error": "no build"}, diff=judged.diff, legs={},
                                  attempts={}, infra=False, overall="rejected")
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["x1.diff"]


def test_tree_diff_round_trips(ws: JudgeFolder, tmp_path: Path) -> None:
    diff = judge.tree_diff(ws, ws.submit_dir / "tree")
    assert re.sub(rb"\t.*", b"", diff) == (
        b"diff -ruN base/Source/a.c submit/tree/Source/a.c\n--- base/Source/a.c\n+++ submit/tree/Source/a.c\n"
        b"@@ -1 +1 @@\n-int a;\n+int a = 1;\n")
    copy = Path(shutil.copy(ws.base / "Source" / "a.c", tmp_path))
    subprocess.run(["patch", str(copy)], input=diff, check=True)
    assert copy.read_text() == "int a = 1;\n"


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


# --- disasm -----------------------------------------------------------------------------


def test_disasm_text(ws: JudgeFolder, monkeypatch) -> None:
    spec = ws.load()[0]
    monkeypatch.setattr(judge, "DISASM_LINES", 2)
    monkeypatch.setattr(judge, "run_binutil", lambda tool, args: "0 <arm_fn>:\n a\n b\n\n1 <arm_two>:\n c\n")
    assert judge.disasm_text(spec, ws.check_dir, "arm_fn") == (2, "no build yet: run check first")
    monkeypatch.setattr(judge, "kernel_lib", lambda build: build)
    for name, code, text in (
        ("arm_fn", 0, "0 <arm_fn>:\n a\n... truncated: 3 lines total"),
        ("arm_two", 0, "1 <arm_two>:\n c"),
        ("arm_no", 1, "function arm_no not found in the kernel library"),
        ("", 2, "usage: disasm <function_name> [--toolchain gcc]   (run check first)"),
    ):
        assert judge.disasm_text(spec, ws.check_dir, name) == (code, text)


def test_disasm_picks_objdump(ws: JudgeFolder, atfe_root: Path, monkeypatch) -> None:
    spec, seen = make_spec(toolchains=["gcc", "atfe"]), []

    def objdump(tool, args):
        seen.append((tool, args[:-1], Path(args[-1]).parent.name))
        return "00000000 <arm_fn>:\n   0:\tbx lr\n\n"

    monkeypatch.setattr(judge, "run_binutil", objdump)
    monkeypatch.setattr(judge, "kernel_lib", lambda build: build / "lib.a")
    for toolchain in ("", "atfe"):
        assert judge.disasm_text(spec, ws.check_dir, "arm_fn", toolchain) == (0, "00000000 <arm_fn>:\n   0:\tbx lr")
    flags = ["-d", "--no-show-raw-insn"]
    assert seen == [("arm-none-eabi-objdump", flags, "build"),
                    (str(atfe_root / "bin" / "llvm-objdump"), flags, "build-atfe")]
    code, text = judge.disasm_text(spec, ws.check_dir, "arm_fn", "icc")
    assert code == 2 and "gcc|atfe" in text
