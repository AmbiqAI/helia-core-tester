"""`judge eval`: verdicts, folders, locks and board use."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from helia_core_tester.agent_loop import judge
from helia_core_tester.agent_loop.legs import HELD_LOCKS, file_lock
from helia_core_tester.cli import app
from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.toolchain import ToolchainSpec
from helia_core_tester.judge import cli as judge_cli
from helia_core_tester.judge.state import CompilerChanged, StateError
from helia_core_tester.tests.test_agent_loop import FakeBoard, _leg
from helia_core_tester.tests.test_judge_check import Desk, _files, desk  # noqa: F401
from helia_core_tester.tests.test_judge_setup import Bench, bench, fake_tools, wait_for  # noqa: F401
from helia_core_tester.tests.test_judge_verdict import CODES, COMMIT, CRASH, HANG, HIDDEN, HangBoard, _outcome, _valid

BUSY = ("error", "board", "infra", "Another judge command is using this state")
FAILED = ("error", "board", "infra", "Board busy or eval failed")
SHORT = ("error", "board", "infra", "Too little time left for a board run")


class Court:
    """Runs judge eval against a fake board."""

    def __init__(self, desk: Desk, monkeypatch) -> None:  # noqa: F811
        self.desk, self.patch = desk, monkeypatch
        monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
        monkeypatch.setattr(judge_cli, "run_board", self.run_board)
        self.bookings: list[list[str]] = []
        self.farm = self.book
        self.script()

    def script(self, *outputs) -> None:
        self.board = HangBoard(list(outputs))

    def run_board(self, cmd: list[str], **options) -> subprocess.CompletedProcess:
        """The booking, or one leg inside it."""
        if cmd[0] != "farm-agent":
            assert "farm-agent" not in cmd
            return self.board(cmd, **options)
        assert HELD_LOCKS and options["cwd"] == repo_root()
        self.bookings.append(cmd)
        return self.farm(cmd, **options)

    def book(self, cmd: list[str], **options) -> subprocess.CompletedProcess:
        """Run what follows `--`, as farm-agent would."""
        inner = cmd[cmd.index("--") + 1:]
        result = CliRunner().invoke(app, inner[inner.index("helia_core_tester") + 1:])
        options["stderr"].write(result.stderr)
        return subprocess.CompletedProcess(cmd, result.exit_code, stdout=result.stdout)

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
        "007.diff", "007.farm.err", "007.tcm.1.json", "007.tcm.2.json", "007.tcm.err", "007.mram.1.json",
        "007.mram.err"}
    # One booking, whatever the legs do.
    [call] = court.bookings
    tester = ["uv", "--directory", str(repo_root()), "run", "-q", "helia_core_tester"]
    lock_s, deadline = call[6], call[-1]
    assert 0 < int(lock_s) <= 240 and 0 < float(deadline) - time.monotonic() <= 540
    assert call == [
        "farm-agent", "run", "apollo330mP_evb", "--reason", "judge dw-s8 007", "--timeout", lock_s, "--", *tester,
        "judge", "legs", "--state", str(desk.root), "--candidate", str(out / "tree"), "--out", str(out),
        "--label", "007", "--deadline", deadline]
    assert court.board.calls == [
        ["timeout", "300", *tester, "candidate", "eval", "--kernels", str(out / "tree"), "--baseline",
         str(desk.root / "baselines" / leg)] for leg in ("tcm", "tcm", "mram")]


def test_booking_carries_the_store_switch(court: Court, monkeypatch) -> None:
    monkeypatch.setenv("HCT_BLOB_STORE", "0")
    court.script(_leg("fail"))
    court.judge()
    call = court.bookings[0]
    assert call[7:11] == ["--", "env", "HCT_BLOB_STORE=0", "uv"]


@pytest.mark.parametrize("mram, outcome", [
    ("exit 124", ("error", "run", "candidate", "eval timed out after 300 s")),
    ("echo '{\"verdict\": \"no_gain\", \"stage\": \"score\"}'",
     ("no_gain", "score", "candidate", "Score does not beat the threshold")),
])
def test_real_booking(court: Court, monkeypatch, mram: str, outcome: tuple) -> None:
    monkeypatch.setattr(judge_cli, "run_board", judge.run_board)
    log = fake_tools(monkeypatch, court.desk.tmp / "bin", f"""case "$*" in
        *baselines/tcm*) echo '{{"verdict": "pass", "stage": "score"}}';;
        *) {mram};;
        esac""")
    doc = court.judge()
    assert _outcome(doc) == outcome and [leg["status"] for leg in doc["legs"]] == ["pass", outcome[0]]
    assert [json.loads(line)[:4] for line in log.read_text().splitlines()] == [
        ["run", "apollo330mP_evb", "--reason", "judge dw-s8 eval"]]
    assert _names(court.desk.out) == ["eval.diff", "eval.farm.err", "eval.mram.1.json", "eval.mram.err",
                                      "eval.tcm.1.json", "eval.tcm.err"]


def test_legs_command_is_hidden() -> None:
    result = CliRunner().invoke(app, ["judge", "--help"])
    assert "eval" in result.stdout and "legs" not in result.stdout


# --- booking failures -------------------------------------------------------------------


GOOD = {"legs": {"tcm": _leg("pass"), "mram": _leg("pass")}, "attempts": {"tcm": 1, "mram": 1}, "infra": False}


@pytest.mark.parametrize("code, reply", [
    # Busy past the wait, or refused.
    (75, ""), (1, "held by someone"),
    (0, json.dumps(GOOD)[:-9]), (0, "null"), (0, "[]"), (0, "{}"), (0, "[" * 100_000),
    *((0, json.dumps({**GOOD, **over})) for over in (
        {"legs": None}, {"legs": {}}, {"legs": []}, {"legs": {"tcm": _leg("pass")}}, {"legs": {"tcm": 1, "mram": 1}},
        {"legs": {"tcm": {"verdict": None}, "mram": _leg("pass")}}, {"legs": {**GOOD["legs"], "sram": _leg("pass")}},
        {"legs": {"mram": _leg("pass"), "tcm": _leg("pass")}}, {"attempts": None}, {"attempts": {"tcm": "1"}},
        {"attempts": {"sram": 1}}, {"infra": None}, {"infra": 0})),
])
def test_unusable_reply(court: Court, code: int, reply: str) -> None:
    court.farm = lambda cmd, **options: subprocess.CompletedProcess(cmd, code, stdout=reply)
    doc = court.judge()
    assert _outcome(doc) == FAILED and [leg["status"] for leg in doc["legs"]] == ["error", "skipped"]
    assert len(court.bookings) == 1 and doc["metrics"] == [] and doc["extras"]["legs"] == {}


def test_reply_beats_exit_code(court: Court) -> None:
    # farm-agent fails when the return does.
    court.farm = lambda cmd, **options: subprocess.CompletedProcess(cmd, 1, stdout=json.dumps(GOOD))
    assert court.judge()["status"] == "pass"


def test_reply_may_hold_odd_bytes(tmp_path: Path) -> None:
    proc = judge.run_board(["printf", r"\377"], stdout=subprocess.PIPE, text=True, errors="replace")
    assert judge_cli.read_reply(proc.stdout, ["tcm"]) is None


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

    court.board = linking
    assert court.judge()["status"] == "fail"
    assert victim.read_text() == "keep" and not (court.desk.out / "verdict.json").is_symlink()


def test_hidden_ids_stay_out(court: Court) -> None:
    court.script({**_leg("pass"), "debug": HIDDEN}, HIDDEN, HIDDEN)
    real = court.board.__call__

    def noisy(cmd, **kwargs):
        kwargs["stderr"].write(f"{HIDDEN} text\n")
        return real(cmd, **kwargs)

    court.board = noisy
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
    # The wait and a leg fit together.
    assert 10 <= int(court.bookings[0][6]) <= 40 and 60 <= int(court.board.calls[0][1]) <= 100


def test_board_wait_counts_once(court: Court, monkeypatch) -> None:
    waited, real = [0.0], time.monotonic
    monkeypatch.setattr(judge.time, "monotonic", lambda: real() + waited[0])

    def busy_first(cmd, **options):
        waited[0] = 200.0
        return court.book(cmd, **options)

    court.farm = busy_first
    court.script(_leg("pass"), HANG)
    # The wait makes no leg look slow.
    assert _outcome(court.judge("--deadline-s", "400"))[:3] == ("error", "run", "candidate")
    assert 190 <= int(court.board.calls[0][1]) <= 200


def test_time_spent_by_the_check(court: Court, monkeypatch) -> None:
    budgets = iter([(10, 60), None])
    monkeypatch.setattr(judge, "_budget", lambda spec, deadline: next(budgets))
    monkeypatch.setattr(judge_cli, "_budget", judge._budget)
    doc = court.judge()
    assert _outcome(doc) == FAILED and doc["extras"]["attempts"] == {"tcm": 0}
    assert court.board.calls == [] and court.bookings == []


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

    court.board = second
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

    court.board = during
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
            "def told(proc, **options):\n"
            "    print('up', flush=True)\n"
            "    return wait(proc, **options)\n"
            "cli.subprocess.Popen.communicate = told\n"
            "with cli.file_lock(Path(sys.argv[1])):\n"
            "    cli.run_board(['sh', '-c', sys.argv[2]])\n")
    parent = subprocess.Popen([sys.executable, "-c", code, str(path), job], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True)
    # The job runs and the judge waits.
    assert [parent.stdout.readline() for _ in range(2)] == ["up\n"] * 2
    parent.send_signal(signal.SIGINT)
    with file_lock(path, time.monotonic() + 20):
        assert ended.exists()
    parent.wait()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_stopped_eval_stops_the_leg(court: Court, monkeypatch, tmp_path: Path, signum: int) -> None:
    up, ended, out = tmp_path / "up", tmp_path / "ended", tmp_path / "o"
    out.mkdir()
    fake_tools(monkeypatch, tmp_path / "bin", f"""trap 'sleep 1; touch {ended}; exit 1' TERM
        touch {up}; while :; do sleep 0.05; done""")
    code = ("import signal, sys, time; from pathlib import Path\n"
            "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "from helia_core_tester.judge import cli\n"
            "root, lock_file, out = map(Path, sys.argv[1:])\n"
            "state = cli.JudgeState(root)\n"
            "with cli.file_lock(lock_file):\n"
            "    cli.book_legs(state, state.load()[0], out / 'tree', 'x', out, time.monotonic() + 400,\n"
            "                  cli.run_board)\n")
    parent = subprocess.Popen([sys.executable, "-c", code, str(court.desk.root), str(tmp_path / "lock"), str(out)],
                              stderr=subprocess.DEVNULL)
    wait_for(up)
    parent.send_signal(signum)
    with file_lock(tmp_path / "lock", time.monotonic() + 20):
        assert ended.exists()
    assert parent.wait() == 128 + signum


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_stop_ends_the_leg_first(court: Court, monkeypatch, tmp_path: Path, signum: int) -> None:
    up, ended, out = tmp_path / "up", tmp_path / "ended", tmp_path / "o"
    out.mkdir()
    fake_tools(monkeypatch, tmp_path / "bin", f"""trap 'sleep 1; touch {ended}; exit 1' TERM
        touch {up}; while :; do sleep 0.05; done""")
    legs = subprocess.Popen([sys.executable, "-m", "helia_core_tester", "judge", "legs", "--state", str(court.desk.root),
                             "--candidate", str(out), "--out", str(out), "--label", "x",
                             "--deadline", str(time.monotonic() + 400)], cwd=repo_root())
    wait_for(up)
    legs.send_signal(signum)
    assert legs.wait(20) == 128 + signum and ended.exists()


def test_stalled_booking_ends(court: Court, monkeypatch, tmp_path: Path) -> None:
    ended = tmp_path / "ended"
    # The launcher hangs before any leg starts.
    stalled = ["sh", "-c", f"trap 'touch {ended}; exit 1' TERM; while :; do sleep 0.05; done"]
    limits: list[float] = []

    def farm(cmd, timeout, **options):
        limits.append(timeout)
        return judge.run_board(stalled, timeout=1, **options)

    court.farm = farm
    doc = court.judge("--deadline-s", "100")
    assert _outcome(doc) == FAILED and ended.exists() and doc["extras"]["attempts"] == {"tcm": 1}
    assert 100 < limits[0] <= 130


def test_noisy_stop_ends() -> None:
    # More than a pipe holds.
    code = ("import signal, sys, time\n"
            "def stop(*_):\n"
            "    print('x' * 300_000, flush=True)\n"
            "    sys.exit(1)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            "time.sleep(10)\n")
    began = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        judge.run_board([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, timeout=1)
    assert time.monotonic() - began < 8


def test_signal_handlers_come_back() -> None:
    before = [signal.getsignal(each) for each in judge.STOP_SIGNALS]
    assert judge.run_board(["true"]).returncode == 0
    with pytest.raises(SystemExit):
        with judge.stop_on_signal():
            signal.raise_signal(signal.SIGTERM)
    assert [signal.getsignal(each) for each in judge.STOP_SIGNALS] == before


def test_nohup_is_kept() -> None:
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with judge.stop_on_signal():
            signal.raise_signal(signal.SIGHUP)
    finally:
        signal.signal(signal.SIGHUP, old)


@pytest.mark.parametrize("job", [
    "    cli.run_board(['sh', '-c', 'echo up; sleep 2'])\n",
    # Setup's steps keep the lock, too.
    "    setup._run(['sh', '-c', 'echo up >/proc/$PPID/fd/1; sleep 2'], Path(sys.argv[1] + '.log'))\n",
])
def test_board_run_outlives_judge(tmp_path: Path, job: str) -> None:
    path = tmp_path / "lock"
    code = ("import sys; from pathlib import Path\n"
            "from helia_core_tester.agent_loop import setup\n"
            "from helia_core_tester.judge import cli\n"
            "with cli.file_lock(Path(sys.argv[1])):\n" + job)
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
        return SimpleNamespace(returncode=cmd[0], communicate=lambda timeout: ("", None))

    monkeypatch.setattr(judge_cli.subprocess, "Popen", leg)
    runner = judge_cli.fair_runner(300)
    # A quick failure says nothing about speed.
    runner([1, "timeout", "300"])
    if passed:
        runner([0, "timeout", "300"])
    assert runner([judge.TIMED_OUT, "timeout", str(given)]).returncode == code


def test_cut_short_is_infra(court: Court) -> None:
    court.script(HANG, HANG)
    assert _outcome(court.judge("--deadline-s", "200")) == FAILED and court.board.outputs == []
    court.script(HANG)
    assert _outcome(court.judge(out=court.desk.tmp / "out2"))[:3] == ("error", "run", "candidate")
    # A quick pass first makes it fair.
    court.script(_leg("pass"), HANG)
    doc = court.judge("--deadline-s", "200", out=court.desk.tmp / "out3")
    assert _outcome(doc)[:3] == ("error", "run", "candidate")
    assert [leg["status"] for leg in doc["legs"]] == ["pass", "error"]
