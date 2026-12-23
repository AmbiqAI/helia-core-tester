"""`judge eval`: verdicts, folders, locks and board use."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer

from helia_core_tester.agent_loop import judge
from helia_core_tester.agent_loop.legs import file_lock
from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.toolchain import ToolchainSpec
from helia_core_tester.judge import cli as judge_cli
from helia_core_tester.judge.state import CompilerChanged, StateError
from helia_core_tester.tests.test_agent_loop import FakeBoard, _leg
from helia_core_tester.tests.test_judge_check import Desk, _files, desk  # noqa: F401
from helia_core_tester.tests.test_judge_setup import Bench, bench  # noqa: F401
from helia_core_tester.tests.test_judge_verdict import CODES, COMMIT, CRASH, HANG, HIDDEN, HangBoard, _outcome, _valid

BUSY = ("error", "board", "infra", "Another judge command is using this state")
REAL_RUNNER = judge_cli.board_runner
SHORT = ("error", "board", "infra", "Too little time left for a board run")


class Court:
    """Runs judge eval against a fake board."""

    def __init__(self, desk: Desk, monkeypatch) -> None:  # noqa: F811
        self.desk, self.patch = desk, monkeypatch
        monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
        self.script()

    def script(self, *outputs) -> None:
        self.board = HangBoard(list(outputs))
        self.patch.setattr(judge_cli, "board_runner", lambda lock, full_s: self.board)

    def invoke(self, *extra: str, **paths: Path):
        return self.desk.invoke(*extra, command="eval", **paths)

    def judge(self, *extra: str, saved: bool = True, **paths: Path) -> dict:
        """One valid verdict, on stdout and saved."""
        result = self.invoke(*extra, **paths)
        doc = _valid(json.loads(result.stdout))
        assert result.exit_code == doc["exit_code"] == CODES[doc["status"]]
        file = paths.get("out", self.desk.out) / "verdict.json"
        assert file.read_bytes() == result.stdout_bytes if saved else not file.exists()
        self.stdout, self.stderr = result.stdout, result.stderr
        return doc

    def usage(self, *extra: str, **paths: Path) -> str:
        """A usage error prints no JSON."""
        assert self.board.calls == []
        self.desk.calls.clear()
        return self.desk.refused(*extra, command="eval", **paths)


@pytest.fixture
def court(desk: Desk, monkeypatch) -> Court:  # noqa: F811
    return Court(desk, monkeypatch)


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("eval."))


# --- verdicts ---------------------------------------------------------------------------


@pytest.mark.parametrize("outputs, status, stage, source, statuses", [
    ([_leg("pass"), _leg("pass")], "pass", None, None, ["pass", "pass"]),
    ([_leg("fail")], "fail", "score", "candidate", ["fail", "skipped"]),
    ([_leg("no_gain")], "no_gain", "score", "candidate", ["no_gain", "skipped"]),
    ([{"verdict": "rejected", "stage": "objects"}], "refused", "objects", "candidate", ["refused", "skipped"]),
    ([{"verdict": "refused", "stage": "baseline"}] * 2, "refused", "baseline", "infra", ["refused", "skipped"]),
    ([CRASH, CRASH], "error", "run", "candidate", ["error", "skipped"]),
    ([HANG], "error", "run", "candidate", ["error", "skipped"]),
    (["", ""], "error", "board", "infra", ["error", "skipped"]),
    # Retried legs may still pass.
    (["", _leg("pass"), _leg("no_gain")], "no_gain", "score", "candidate", ["pass", "no_gain"]),
])
def test_statuses(court: Court, outputs, status, stage, source, statuses) -> None:
    court.script(*outputs)
    doc = court.judge()
    assert (doc["status"], doc["stage"], doc["source"]) == (status, stage, source)
    assert [leg["status"] for leg in doc["legs"]] == statuses and court.board.outputs == []
    assert doc["judge"]["commit"] == COMMIT and doc["extras"]["kind"] == "hct.kernel_eval"


def test_files_and_command(court: Court, monkeypatch) -> None:
    monkeypatch.delenv("HCT_BLOB_STORE", raising=False)
    desk, before = court.desk, _files(court.desk.candidate)
    court.script("", _leg("pass"), _leg("pass"))
    court.judge("--label", "007")
    out = desk.out
    assert out.stat().st_mode & 0o777 == 0o700 and _files(desk.candidate) == before
    assert {p.name for p in out.glob("007.*")} == {
        "007.diff", "007.tcm.1.json", "007.tcm.2.json", "007.tcm.err", "007.mram.1.json", "007.mram.err"}
    call = court.board.calls[0]
    lock_s, eval_s = int(call[call.index("--timeout") + 1]), int(call[call.index("timeout") + 1])
    assert eval_s == 300 and 0 < lock_s <= 240
    assert call == [
        "farm-agent", "run", "apollo330mP_evb", "--reason", "judge dw-s8 007 tcm", "--timeout", str(lock_s), "--",
        "timeout", "300", "uv", "--directory", str(repo_root()), "run", "-q", "helia_core_tester", "candidate", "eval",
        "--kernels", str(out / "tree"), "--baseline", str(desk.root / "baselines" / "tcm")]


def test_real_runner_passes_environment(court: Court, monkeypatch) -> None:
    monkeypatch.setattr(judge_cli, "board_runner", REAL_RUNNER)
    tools = court.desk.tmp / "bin"
    tools.mkdir()
    (tools / "farm-agent").write_text(
        '#!/bin/sh\necho "$FARM_TOOL" "$@" >> "$FARM_LOG"\necho \'{"verdict": "no_gain", "stage": "score"}\'\n')
    (tools / "farm-agent").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("FARM_TOOL", "robot")
    monkeypatch.setenv("FARM_LOG", str(court.desk.tmp / "farm.log"))
    assert court.judge()["status"] == "no_gain"
    assert (court.desk.tmp / "farm.log").read_text().startswith("robot run apollo330mP_evb --reason judge dw-s8 eval tcm ")


def test_two_toolchains(court: Court) -> None:
    court.desk.save("gcc", "atfe")
    court.script(_leg("no_gain"), _leg("pass"), _leg("pass"))
    doc = court.judge()
    assert [leg["status"] for leg in doc["legs"]] == ["no_gain", "skipped", "pass", "pass"]
    assert [m["group"] for m in doc["metrics"] if m["name"] == "code_bytes"] == ["gcc", "atfe"]


@pytest.mark.parametrize("failure, stage, reason", [
    ("check", "check", "Candidate broke a check rule"), ("build", "build", "Build failed: gcc")])
def test_rejected_before_the_board(court: Court, failure: str, stage: str, reason: str) -> None:
    desk = court.desk
    if failure == "check":
        desk.report = {"ok": False, "findings": [{"rule": "x"}]}
    else:
        desk.failing = {"gcc"}
    doc = court.judge()
    assert _outcome(doc) == ("refused", stage, "candidate", reason)
    assert "check" in doc["extras"] and "build" in doc["extras"] and court.board.calls == []
    assert b"+int a = 1;" in (desk.out / "eval.diff").read_bytes()


def test_diff_hides_paths_and_links(court: Court, tmp_path: Path) -> None:
    desk = court.desk
    secret = desk.tmp / "s3cret-name"
    secret.write_text("s3cret text\n")
    (desk.candidate / "Source" / "new.c").symlink_to(secret)
    desk.report = {"ok": False, "findings": [{"rule": "symlink"}]}
    # A tree's name in OUT misleads nobody.
    desk.out = desk.tmp / "Source" / "out"
    court.judge()
    diff = (desk.out / "eval.diff").read_bytes()
    lines = diff.splitlines()
    assert lines[0] == b"diff -ruN base/Source/a.c tree/Source/a.c"
    assert [line.split(b"\t")[0] for line in lines[1:3]] == [b"--- base/Source/a.c", b"+++ tree/Source/a.c"]
    assert b"s3cret" not in diff and str(desk.tmp).encode() not in diff
    copy = tmp_path / "copy"
    (copy / "Source").mkdir(parents=True)
    (copy / "Source" / "a.c").write_text("int a;\n")
    judge.apply_patch(copy, diff)
    assert (copy / "Source" / "a.c").read_text() == "int a = 1;\n"


# --- setup, size and crash verdicts -----------------------------------------------------


@pytest.mark.parametrize("damage, reason", [
    (lambda desk: desk.save(ready=False), "is not done"),
    (lambda desk: desk.state.state.unlink(), "Cannot read"),
    (lambda desk: desk.tester.update(dirty=True), "is dirty or unknown"),
    (lambda desk: desk.state.size_ref_of("gcc").write_text("[]"), "changed since setup"),
])
def test_unusable_state(court: Court, damage, reason: str) -> None:
    damage(court.desk)
    doc = court.judge(saved=False)
    assert (doc["status"], doc["stage"], doc["source"]) == ("refused", "setup", "infra") and reason in doc["reason"]
    assert not court.desk.out.exists() and court.desk.calls == [] and court.board.calls == []


def test_plain_folder_gets_no_lock(court: Court) -> None:
    folder = court.desk.tmp / "plain"
    folder.mkdir()
    assert court.judge(saved=False, state=folder)["exit_code"] == 3 and list(folder.iterdir()) == []


def test_changed_compiler(court: Court, monkeypatch) -> None:
    court.desk.save(toolchains={"gcc": {"name": "gcc", "version": "14.2.1"}})
    monkeypatch.setattr(ToolchainSpec, "installed", lambda self: {"name": "gcc", "version": "15.1.0"})
    doc = court.judge(saved=False)
    assert _outcome(doc) == ("error", "setup", "infra", "Compiler changed since setup; run setup again")
    assert issubclass(CompilerChanged, StateError) and court.desk.calls == []


@pytest.mark.parametrize("toolchains", [("gcc",), ("gcc", "atfe")])
def test_unmeasured_size(court: Court, monkeypatch, toolchains) -> None:
    court.desk.save(*toolchains)
    sizes = iter([ValueError(HIDDEN), {"a.o": 120}])

    def measure(lib):
        size = next(sizes)
        if isinstance(size, Exception):
            raise size
        return size

    monkeypatch.setattr(judge, "object_sizes", measure)
    doc = court.judge()
    assert _outcome(doc) == ("error", "build", "infra", "Could not measure the code size")
    # No board use, yet the diff stays.
    assert court.board.calls == [] and _names(court.desk.out) == ["eval.diff"] and HIDDEN not in court.stdout


@pytest.mark.parametrize("target, saved", [
    ("tester_state", False), ("load_ready", False), ("check_places", False), ("run_check", True), ("kernel_core", True)])
def test_crash(court: Court, monkeypatch, target: str, saved: bool) -> None:
    def crash(*args, **kwargs):
        raise KeyError("s3cret" + "-case")

    monkeypatch.setattr(judge_cli, target, crash)
    court.script(_leg("fail"))
    assert _outcome(court.judge(saved=saved)) == ("error", "eval", "infra", "Unexpected KeyError")
    assert "s3cret-case" not in court.stdout + court.stderr and "in crash" in court.stderr


def test_unsaved_verdict_is_error(court: Court, monkeypatch) -> None:
    def full(*args):
        raise OSError(28, "No space left on device")

    court.script(_leg("pass"), _leg("pass"))
    monkeypatch.setattr(judge_cli, "write_state", full)
    assert _outcome(court.judge(saved=False)) == ("error", "eval", "infra", "Unexpected OSError")


def test_verdict_replaces_links(court: Court, monkeypatch) -> None:
    victim = court.desk.tmp / "victim"
    victim.write_text("keep")
    board = FakeBoard([_leg("fail")])

    def linking(cmd, **kwargs):
        for name in ("verdict.json", "verdict.tmp"):
            (court.desk.out / name).symlink_to(victim)
        return board(cmd, **kwargs)

    monkeypatch.setattr(judge_cli, "board_runner", lambda lock, full_s: linking)
    assert court.judge()["status"] == "fail"
    assert victim.read_text() == "keep" and not (court.desk.out / "verdict.json").is_symlink()


def test_hidden_ids_stay_out(court: Court) -> None:
    court.script({**_leg("pass"), "debug": HIDDEN}, HIDDEN, HIDDEN)
    real = court.board.__call__

    def noisy(cmd, **kwargs):
        kwargs["stderr"].write(f"{HIDDEN} text\n")
        return real(cmd, **kwargs)

    court.patch.setattr(judge_cli, "board_runner", lambda lock, full_s: noisy)
    assert court.judge()["stage"] == "board" and HIDDEN not in court.stdout + court.stderr
    # Raw files keep them for the operator.
    for name in ("eval.tcm.1.json", "eval.mram.2.json", "eval.mram.err"):
        assert HIDDEN in (court.desk.out / name).read_text()


# --- flags and folders ------------------------------------------------------------------


@pytest.mark.parametrize("label", ["", "../x", "a/b", "a b", "-x", "A", "a.b", "a\n", "x" * 49])
def test_bad_labels(court: Court, label: str) -> None:
    assert "Use lowercase letters, digits and dashes" in court.usage(f"--label={label}")
    assert not court.desk.out.exists()


@pytest.mark.parametrize("seconds", ["0", "-5", "1.5", "soon"])
def test_bad_deadlines(court: Court, seconds: str) -> None:
    assert "--deadline-s" in court.usage(f"--deadline-s={seconds}") and not court.desk.out.exists()


@pytest.mark.parametrize("seconds", ["1", "60", "69"])
def test_short_deadline(court: Court, seconds: str) -> None:
    assert _outcome(court.judge("--deadline-s", seconds)) == SHORT
    assert court.board.calls == [] and court.desk.calls == []


def test_deadline_limits_the_board(court: Court) -> None:
    court.script(_leg("fail"))
    court.judge("--deadline-s", "100")
    call = court.board.calls[0]
    lock_s, eval_s = int(call[call.index("--timeout") + 1]), int(call[call.index("timeout") + 1])
    assert eval_s >= 60 and lock_s + eval_s <= 100


def test_time_spent_by_the_check(court: Court, monkeypatch) -> None:
    budgets = iter([(10, 60), None])
    monkeypatch.setattr(judge, "_budget", lambda spec, deadline: next(budgets))
    monkeypatch.setattr(judge_cli, "_budget", judge._budget)
    assert _outcome(court.judge()) == ("error", "board", "infra", "Board busy or eval failed")
    assert court.board.calls == []


def test_missing_folders(court: Court) -> None:
    for name in ("state", "candidate"):
        assert "does not exist" in court.usage(**{name: court.desk.tmp / "none"})
    file = court.desk.tmp / "file"
    file.touch()
    assert "Cannot use the folder" in court.usage(out=file / "sub")


@pytest.mark.parametrize("name", ["cand", "st", "h", "nn"])
def test_out_overlap(court: Court, name: str) -> None:
    assert "Must not overlap" in court.usage(out=court.desk.tmp / name / "new")
    assert not (court.desk.tmp / name / "new").exists()


@pytest.mark.parametrize("name", ["mine.txt", "verdict.json", judge_cli.CHECK_FILE, judge_cli.EVAL_FILE])
def test_out_must_be_empty(court: Court, name: str) -> None:
    out = court.desk.out
    out.mkdir(mode=0o755)
    (out / name).write_text("keep")
    out.chmod(0o755)
    assert "Folder must be new or empty" in court.usage()
    assert _files(out) == {name: b"keep"} and out.stat().st_mode & 0o777 == 0o755


def test_out_is_used_once(court: Court) -> None:
    court.desk.out.mkdir(mode=0o755)
    court.script(_leg("fail"))
    court.judge()
    assert court.desk.out.stat().st_mode & 0o777 == 0o700
    before, court.board.calls = _files(court.desk.out), []
    assert "Folder must be new or empty" in court.usage()
    assert _files(court.desk.out) == before
    # An eval's folder is no check's either.
    court.desk.calls.clear()
    assert "did not make" in court.desk.refused()


def test_one_race_winner(tmp_path: Path, monkeypatch) -> None:
    # Both saw an empty folder by then.
    gate, real, won = threading.Barrier(2, timeout=10), Path.chmod, []

    def chmod(self, mode):
        gate.wait()
        real(self, mode)

    def claim() -> None:
        try:
            judge_cli.claim_new(tmp_path / "out")
            won.append(True)
        except typer.BadParameter as exc:
            won.append(str(exc))

    monkeypatch.setattr(Path, "chmod", chmod)
    threads = [threading.Thread(target=claim) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(won, key=str) == ["Folder must be new or empty", True]


# --- the state lock ---------------------------------------------------------------------


def test_evals_never_overlap(court: Court) -> None:
    board, seen = FakeBoard([_leg("fail")]), []

    def second(cmd, **kwargs):
        # The first eval holds the board now.
        other = court.desk.tmp / "out2"
        seen.append(_outcome(court.judge("--deadline-s", "1", saved=False, out=other)))
        assert not other.exists()
        return board(cmd, **kwargs)

    court.patch.setattr(judge_cli, "board_runner", lambda lock, full_s: second)
    assert court.judge()["status"] == "fail" and seen == [BUSY]
    court.script(_leg("fail"))
    assert court.judge(out=court.desk.tmp / "out2")["status"] == "fail"


def test_wait_ends_before_the_deadline(court: Court) -> None:
    start = time.monotonic()
    with file_lock(court.desk.root / judge_cli.LOCK_FILE):
        assert _outcome(court.judge("--deadline-s", "61", saved=False)) == BUSY
    assert 1 <= time.monotonic() - start < 20 and court.desk.calls == []


def test_eval_waits_its_turn(court: Court) -> None:
    held, early = threading.Event(), []

    def hold() -> None:
        with file_lock(court.desk.root / judge_cli.LOCK_FILE):
            held.set()
            time.sleep(1)
            early.extend(court.desk.calls)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait()
    court.script(_leg("fail"))
    assert court.judge()["status"] == "fail"
    thread.join()
    assert early == [] and court.desk.calls


@pytest.mark.parametrize("change", ["spec", "ready", "unready", "files"])
def test_state_reread_after_waiting(court: Court, monkeypatch, change: str) -> None:
    lock, desk = judge_cli.file_lock, court.desk
    works = change in ("spec", "ready")
    if change == "ready":
        # Setup is still running.
        desk.edit_state(ready=False)

    def setup_ran(path, deadline):
        if change == "spec":
            desk.save("atfe")
        elif change == "ready":
            desk.edit_state(ready=True)
        elif change == "unready":
            desk.edit_state(ready=False)
        else:
            desk.state.size_ref_of("gcc").write_text("[]")
        return lock(path, deadline)

    monkeypatch.setattr(judge_cli, "file_lock", setup_ran)
    court.script(_leg("fail"))
    doc = court.judge(saved=works)
    if works:
        suffix = "-atfe" if change == "spec" else ""
        assert [leg["name"] for leg in doc["legs"]] == [f"tcm{suffix}", f"mram{suffix}"]
    else:
        assert (doc["status"], doc["stage"]) == ("refused", "setup") and desk.calls == []


def test_setup_refused_during_eval(bench: Bench, monkeypatch) -> None:  # noqa: F811
    assert bench.setup()["status"] == "ready"
    desk = Desk(bench.tmp / "desk")  # noqa: F811
    desk.root = bench.state
    monkeypatch.setattr(judge, "run_bounded", desk.run_tester)
    monkeypatch.setattr(judge, "object_sizes", lambda lib: {"k.o": 2})
    court, board, seen = Court(desk, monkeypatch), FakeBoard([_leg("fail")]), []

    def during(cmd, **kwargs):
        seen.append(bench.setup())
        return board(cmd, **kwargs)

    monkeypatch.setattr(judge_cli, "board_runner", lambda lock, full_s: during)
    assert court.judge()["status"] == "fail" and bench.steps == []
    assert [(out["status"], out["reason"]) for out in seen] == [("refused", "Another setup is using this state")]
    # Afterwards both work again.
    assert bench.setup()["status"] == "ready"


def test_interrupt_waits_for_board(tmp_path: Path) -> None:
    path, ended = tmp_path / "lock", tmp_path / "ended"
    # The board job cleans up before it exits.
    job = f"trap 'sleep 1; touch {ended}; exit 1' TERM; echo up; while :; do sleep 0.05; done"
    code = ("import signal, sys; from pathlib import Path\n"
            # Background shells start jobs with it ignored.
            "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "from helia_core_tester.judge import cli\n"
            "wait = cli.subprocess.Popen.communicate\n"
            "def told(proc):\n"
            "    print('up', flush=True)\n"
            "    return wait(proc)\n"
            "cli.subprocess.Popen.communicate = told\n"
            "with cli.file_lock(Path(sys.argv[1])) as lock:\n"
            "    cli.board_runner(lock, 60)(['sh', '-c', sys.argv[2]])\n")
    parent = subprocess.Popen([sys.executable, "-c", code, str(path), job], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True)
    # The job runs and the judge waits.
    assert [parent.stdout.readline() for _ in range(2)] == ["up\n"] * 2
    parent.send_signal(signal.SIGINT)
    with file_lock(path, time.monotonic() + 20):
        assert ended.exists()
    parent.wait()


def test_board_run_outlives_judge(tmp_path: Path) -> None:
    path = tmp_path / "lock"
    code = ("import sys; from pathlib import Path\n"
            "from helia_core_tester.judge import cli\n"
            "with cli.file_lock(Path(sys.argv[1])) as lock:\n"
            "    cli.board_runner(lock, 60)(['sh', '-c', 'echo up; sleep 2'])\n")
    parent = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True)
    assert parent.stdout.readline() == "up\n"
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    with pytest.raises(judge.LockBusy), file_lock(path, time.monotonic()):
        pass
    with file_lock(path, time.monotonic() + 20):
        pass


# --- hangs and short legs ---------------------------------------------------------------


@pytest.mark.parametrize("passed, given, code", [
    # Nothing ran yet: only a full slot counts.
    (0, 300, 124), (0, 299, 5),
    # A passing leg took 100 s.
    (100, 101, 124), (100, 99, 5), (400, 300, 124), (400, 299, 5),
])
def test_cut_short_leg(monkeypatch, passed: int, given: int, code: int) -> None:
    clock = [0.0]
    monkeypatch.setattr(judge_cli.time, "monotonic", lambda: clock[0])

    def leg(cmd, **options):
        clock[0] += passed
        return SimpleNamespace(returncode=cmd[0], communicate=lambda: ("", None))

    monkeypatch.setattr(judge_cli.subprocess, "Popen", leg)
    runner = judge_cli.board_runner(3, 300)
    # A quick failure says nothing about speed.
    runner([1, "timeout", "300"])
    if passed:
        runner([0, "timeout", "300"])
    assert runner([judge.TIMED_OUT, "timeout", str(given)]).returncode == code


def test_cut_short_is_infra(court: Court, monkeypatch) -> None:
    monkeypatch.setattr(judge_cli, "board_runner", REAL_RUNNER)
    tools = court.desk.tmp / "bin"
    tools.mkdir()
    (tools / "farm-agent").write_text("#!/bin/sh\nexit 124\n")
    (tools / "farm-agent").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    assert _outcome(court.judge("--deadline-s", "200"))[:3] == ("error", "board", "infra")
    assert _outcome(court.judge(out=court.desk.tmp / "out2"))[:3] == ("error", "run", "candidate")
