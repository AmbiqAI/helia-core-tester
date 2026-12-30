"""`judge rejudge`: fresh cases, reuse, refusals and secrets."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from helia_core_tester.generation.random_shapes import seed_commitment
from helia_core_tester.judge import cli as judge_cli
from helia_core_tester.judge import run as judge
from helia_core_tester.judge import setup
from helia_core_tester.judge.legs import file_lock
from helia_core_tester.judge.state import load_ready
from helia_core_tester.tests.test_agent_loop import _leg
from helia_core_tester.tests.test_judge_check import Desk
from helia_core_tester.tests.test_judge_eval import BUSY, SHORT, Court
from helia_core_tester.tests.test_judge_setup import (  # noqa: F401
    ALL_STEPS, CASE_ID, OTHER_SEED, SEED, Bench, _commit, _tree, bench,
)
from helia_core_tester.tests.test_judge_verdict import CODES, HANG, _outcome, _valid

THIRD_SEED = "f00d" * 16


class Retrial:
    """A finished setup, a candidate and a fresh seed."""

    def __init__(self, bench: Bench, monkeypatch) -> None:  # noqa: F811
        assert bench.setup()["status"] == "ready"
        self.bench, self.main, self.count = bench, bench.state, 0
        self.desk = Desk(bench.tmp / "desk")
        self.desk.root = self.main
        monkeypatch.setattr(judge, "run_bounded", self.desk.run_tester)
        monkeypatch.setattr(judge, "object_sizes", lambda lib: {"k.o": 2})
        self.court = Court(self.desk, monkeypatch)
        self.hidden, self.seed = bench.tmp / "h2", bench.tmp / "seed2"
        self.seed.write_text(OTHER_SEED + "\n")
        self.out = bench.tmp / "unused"

    def folder(self, seed: str = OTHER_SEED) -> Path:
        return self.main / "rejudge" / seed_commitment(seed.encode())[:12]

    def flags(self, **over: Path) -> dict[str, Path]:
        return {"out": self.out, "hidden-dir": self.hidden, "seed-file": self.seed, **over}

    def run(self, *extra: str, saved: bool = True, legs: tuple = (_leg("pass"), _leg("pass")), **over: Path) -> dict:
        """One valid verdict without secrets."""
        self.count += 1
        self.out = self.bench.tmp / f"out{self.count}"
        self.bench.steps.clear()
        self.bench.bookings.clear()
        self.court.bookings.clear()
        self.court.script(*legs)
        # The fake steps look in this folder.
        self.bench.state = self.folder(self.seed.read_text().strip()) if self.seed.is_file() else self.main
        try:
            result = self.desk.invoke(*extra, command="rejudge", **self.flags(**over))
        finally:
            self.bench.state = self.main
        doc = _valid(json.loads(result.stdout))
        assert result.exit_code == CODES[doc["status"]]
        file = self.out / "verdict.json"
        assert file.read_bytes() == result.stdout_bytes if saved else not self.out.exists()
        for secret in (SEED, OTHER_SEED, THIRD_SEED, CASE_ID):
            assert secret not in result.stdout + result.stderr
        self.stderr = result.stderr
        return doc

    def usage(self, **over: Path) -> str:
        self.desk.calls.clear()
        return self.desk.refused(command="rejudge", **self.flags(**over))


@pytest.fixture
def retrial(bench: Bench, monkeypatch) -> Retrial:  # noqa: F811
    return Retrial(bench, monkeypatch)


def _inputs(seed: str = OTHER_SEED) -> dict:
    return {"rejudge": {"seed_commitment": seed_commitment(seed.encode()), "hidden_cases": 4}}


def _main_files(retrial: Retrial) -> dict:
    return {name: entry for name, entry in _tree(retrial.main).items() if not name.startswith("rejudge")}


# --- fresh and reused seeds -------------------------------------------------------------


def test_first_call_records_apart(retrial: Retrial) -> None:
    bench, before, hidden = retrial.bench, _main_files(retrial), _tree(retrial.bench.hidden)
    doc = retrial.run()
    assert doc["status"] == "pass" and doc["inputs"] == _inputs() and doc["extras"]["kind"] == "hct.kernel_rejudge"
    assert bench.steps == ALL_STEPS and [cmd[4] for cmd in bench.bookings] == ["judge dw-s8 baseline"]
    assert _main_files(retrial) == before and _tree(bench.hidden) == hidden
    # A complete judge state of its own.
    state, spec, facts = load_ready(retrial.folder())
    assert facts["hidden"] == {"dir": str(retrial.hidden), "cases": 4,
                               "seed_commitment": seed_commitment(OTHER_SEED.encode())}
    assert len(facts["digests"]) == 4 and spec.base_ref == facts["base_commit"] == bench.base
    # The legs run against that state.
    [call] = retrial.court.bookings
    assert call[4] == "judge dw-s8 rejudge" and call[call.index("--state") + 1] == str(state.root)
    assert [cmd[-1] for cmd in retrial.court.board.calls] == [str(state.baseline(leg)) for leg in ("tcm", "mram")]


def test_same_seed_is_reused(retrial: Retrial) -> None:
    retrial.run()
    created = load_ready(retrial.folder())[2]["created_at"]
    (retrial.desk.candidate / "Source" / "a.c").write_text("int a = 2;\n")
    doc = retrial.run("--label", "again", legs=(_leg("no_gain"),))
    assert doc["status"] == "no_gain" and doc["inputs"] == _inputs()
    assert retrial.bench.steps == [] and retrial.bench.bookings == []
    assert [cmd[4] for cmd in retrial.court.bookings] == ["judge dw-s8 again"]
    assert load_ready(retrial.folder())[2]["created_at"] == created


def test_each_seed_gets_a_folder(retrial: Retrial) -> None:
    retrial.run()
    first = _tree(retrial.folder())
    retrial.seed.write_text(THIRD_SEED)
    # The first seed owns this hidden folder.
    doc = retrial.run()
    assert _outcome(doc) == ("refused", "setup", "infra", "Hidden folder already exists; use a new one")
    assert doc["inputs"] == {} and retrial.bench.steps == []
    retrial.hidden = retrial.bench.tmp / "h3"
    assert retrial.run()["inputs"] == _inputs(THIRD_SEED) and retrial.bench.steps == ALL_STEPS
    assert {p.name for p in (retrial.main / "rejudge").iterdir()} == {
        retrial.folder().name, retrial.folder(THIRD_SEED).name}
    assert _tree(retrial.folder()) == first


def test_same_seed_needs_its_hidden_folder(retrial: Retrial) -> None:
    retrial.run()
    doc = retrial.run(**{"hidden-dir": retrial.bench.tmp / "h3"})
    assert _outcome(doc) == ("refused", "setup", "infra", "State uses another hidden folder or seed")
    assert not (retrial.bench.tmp / "h3").exists()


def test_dropped_commit_keeps_the_base(retrial: Retrial) -> None:
    repo = retrial.bench.repo
    for args in (("checkout", "-q", "--orphan", "new"), ("commit", "-qm", "new"), ("branch", "-qD", "main"),
                 ("reflog", "expire", "--expire=now", "--all"), ("gc", "-q", "--prune=now")):
        setup._git("-c", "user.name=t", "-c", "user.email=t@t", *args, cwd=repo)
    _commit(repo, "two")
    with pytest.raises(setup.InitError):
        setup._git("cat-file", "-e", retrial.bench.base, cwd=repo)
    assert retrial.run()["status"] == "pass"
    assert (retrial.folder() / "base" / "k.c").read_text() == "one"
    assert load_ready(retrial.folder())[2]["base_commit"] == retrial.bench.base


def test_main_state_still_works(retrial: Retrial) -> None:
    (retrial.bench.repo / "alias.c").symlink_to("k.c")
    retrial.run()
    # Fresh states may hold links here.
    snapshot = retrial.folder() / "baselines" / "tcm" / "snapshot"
    snapshot.mkdir()
    (snapshot / "Source").symlink_to(retrial.bench.repo)
    assert retrial.bench.setup()["status"] == "ready" and retrial.bench.steps == []
    retrial.court.script(_leg("pass"), _leg("pass"))
    doc = retrial.court.judge(out=retrial.bench.tmp / "eval")
    assert doc["status"] == "pass" and doc["inputs"] == {} and doc["extras"]["kind"] == "hct.kernel_eval"
    assert CASE_ID not in retrial.court.stdout
    assert retrial.run()["status"] == "pass" and retrial.bench.steps == []


# --- failures ---------------------------------------------------------------------------


@pytest.mark.parametrize("at, step", enumerate(ALL_STEPS))
def test_failed_recording_resumes(retrial: Retrial, at: int, step: str) -> None:
    retrial.bench.fail = step
    doc = retrial.run()
    assert (doc["status"], doc["stage"], doc["source"]) == ("error", "setup", "infra")
    # Long paths may be cut.
    assert doc["reason"].startswith(("uv ", "Recording the baselines failed; see "))
    assert doc["inputs"] == doc["extras"] == {} and retrial.court.bookings == []
    retrial.bench.fail = ""
    assert retrial.run()["inputs"] == _inputs() and retrial.bench.steps == ALL_STEPS[at:]


def test_file_error_hides_case_ids(retrial: Retrial, monkeypatch) -> None:
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device", str(retrial.hidden / CASE_ID))

    monkeypatch.setattr(setup, "_run", full)
    assert _outcome(retrial.run()) == ("error", "setup", "infra", f"{retrial.hidden}: No space left on device")


def test_crash_hides_its_text(retrial: Retrial, monkeypatch) -> None:
    def crash(*args, **kwargs):
        raise KeyError(CASE_ID + OTHER_SEED)

    monkeypatch.setattr(setup, "_run", crash)
    assert _outcome(retrial.run()) == ("error", "eval", "infra", "Unexpected KeyError")


def test_compiler_changed_while_recording(retrial: Retrial, monkeypatch) -> None:
    drift = iter([False, True])
    monkeypatch.setattr(judge_cli, "toolchain_drift", lambda *args: next(drift))
    doc = retrial.run()
    assert _outcome(doc) == ("error", "setup", "infra", "Compiler changed since setup; run setup again")
    assert doc["inputs"] == {} and retrial.court.bookings == []


def test_inputs_without_a_verdict(retrial: Retrial) -> None:
    doc = retrial.run("--deadline-s", "61")
    assert _outcome(doc) == SHORT and doc["inputs"] == _inputs() and doc["extras"] == {}
    # The board failed after the check.
    doc = retrial.run("--deadline-s", "200", legs=(HANG, HANG))
    assert doc["source"] == "infra" and doc["inputs"] == _inputs()
    assert doc["extras"]["kind"] == "hct.kernel_rejudge"


# --- refusals ---------------------------------------------------------------------------


def _refused(retrial: Retrial, reason: str) -> None:
    before = _tree(retrial.bench.tmp)
    doc = retrial.run(saved=False)
    assert _outcome(doc) == ("refused", "setup", "infra", reason) and doc["inputs"] == {}
    # The lock file is the only trace.
    assert _tree(retrial.bench.tmp) == before and retrial.bench.steps == [] and retrial.desk.calls == []


def test_setup_seed_refused(retrial: Retrial) -> None:
    retrial.seed.write_text(f"  {SEED}\n")
    _refused(retrial, "Seed matches setup; use a fresh one")


@pytest.mark.parametrize("text", [None, "", "short"])
def test_bad_seed_refused(retrial: Retrial, text: str | None) -> None:
    retrial.seed.unlink() if text is None else retrial.seed.write_text(text)
    _refused(retrial, "Seed file missing or short")


def test_linked_folder_refused(retrial: Retrial) -> None:
    (retrial.bench.tmp / "away").mkdir()
    (retrial.main / "rejudge").symlink_to(retrial.bench.tmp / "away")
    _refused(retrial, f"Remove the link in {retrial.main}")


def test_no_hidden_shapes_refused(bench: Bench, monkeypatch) -> None:  # noqa: F811
    bench.write_spec(hidden_shapes=0)
    monkeypatch.setattr(bench, "args", lambda *extra, real=bench.args: real(*extra, hidden=False))
    _refused(Retrial(bench, monkeypatch), "Spec has no hidden shapes to redraw")


def test_unfinished_setup_refused(retrial: Retrial) -> None:
    saved = retrial.bench.saved()
    (retrial.main / "judge.json").write_text(json.dumps({**saved, "ready": False}))
    _refused(retrial, f"Judge setup of {retrial.main} is not done")


@pytest.mark.parametrize("flag", ["hidden-dir", "seed-file"])
@pytest.mark.parametrize("place", ["st", "st/rejudge", "h", "nn", "desk/cand", "unused", "way"])
def test_overlaps_are_usage_errors(retrial: Retrial, flag: str, place: str) -> None:
    tmp = retrial.bench.tmp
    # This link sits in setup's hidden folder.
    (tmp / "elsewhere").mkdir()
    (tmp / "h" / "link").symlink_to(tmp / "elsewhere")
    (tmp / "way").symlink_to(tmp / "h" / "link")
    before = _tree(tmp)
    text = retrial.usage(**{flag: tmp / place / "new"})
    assert "Must not overlap" in text and f"--{flag}" in text
    assert _tree(tmp) == before


def test_seed_in_new_hidden_folder(retrial: Retrial) -> None:
    assert "Must not overlap the hidden folder" in retrial.usage(**{"seed-file": retrial.hidden / "seed"})
    # A link there would be wiped too.
    retrial.hidden.mkdir()
    (retrial.hidden / "link").symlink_to(retrial.seed)
    assert "Must not overlap the hidden folder" in retrial.usage(**{"seed-file": retrial.hidden / "link"})
    assert not (retrial.main / "rejudge").exists() and not retrial.out.exists()


def test_eval_overlaps_still_count(retrial: Retrial) -> None:
    assert "Must not overlap the state folder" in retrial.usage(out=retrial.main / "rejudge" / "x")
    assert "Must not overlap the hidden folder" in retrial.usage(candidate=retrial.bench.hidden)


# --- the lock and the deadline ----------------------------------------------------------


def test_deadline_restarts_after_recording(retrial: Retrial, monkeypatch) -> None:
    real, late = time.monotonic, [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: real() + late[0])

    def slow(*args, **kwargs):
        late[0] += 1000
        return retrial.bench.fake_run(*args, **kwargs)

    monkeypatch.setattr(setup, "_run", slow)
    assert retrial.run()["status"] == "pass"
    left = float(retrial.court.bookings[0][-1]) - time.monotonic()
    assert late[0] >= 3000 and 500 < left <= 540


def test_fresh_state_stays_locked(retrial: Retrial) -> None:
    book, seen = retrial.court.farm, []

    def booking(cmd, **options):
        for root in (retrial.main, retrial.folder()):
            with pytest.raises(judge.LockBusy), file_lock(root / judge_cli.LOCK_FILE, 0):
                pass
            seen.append(root)
        return book(cmd, **options)

    retrial.court.farm = booking
    assert retrial.run()["status"] == "pass" and len(seen) == 2


def test_evals_wait_meanwhile(retrial: Retrial, monkeypatch) -> None:
    seen = []

    def recording(*args, **kwargs):
        if not seen:
            other = retrial.bench.tmp / "eval"
            seen.append(_outcome(retrial.court.judge("--deadline-s", "1", saved=False, out=other)))
        return retrial.bench.fake_run(*args, **kwargs)

    monkeypatch.setattr(setup, "_run", recording)
    assert retrial.run()["status"] == "pass" and seen == [BUSY]
    # Another command may hold either lock.
    with file_lock(retrial.main / judge_cli.LOCK_FILE):
        assert _outcome(retrial.run("--deadline-s", "1", saved=False)) == BUSY
    with file_lock(retrial.folder() / judge_cli.LOCK_FILE):
        assert _outcome(retrial.run()) == BUSY
