"""`judge check`: output, exit codes, folders and disasm."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
from importlib import resources
from pathlib import Path

import click
import pytest
from jsonschema import Draft202012Validator
from typer.testing import CliRunner

from helia_core_tester import __version__
from helia_core_tester.agent_loop import judge
from helia_core_tester.agent_loop.legs import file_lock
from helia_core_tester.agent_loop.workspace import LIB_REL
from helia_core_tester.cli import app
from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.candidate_check import check_candidate
from helia_core_tester.hardware.toolchain import ToolchainSpec
from helia_core_tester.judge import cli as judge_cli
from helia_core_tester.judge import state as judge_state
from helia_core_tester.judge.spec import parse_spec
from helia_core_tester.judge.state import JudgeState
from helia_core_tester.tests.test_judge_setup import _git, own_cases

SCHEMA = json.loads(resources.files("helia_core_tester.judge").joinpath("schemas/judge-check.schema.json").read_text())
COMMIT = "c" * 40
ASM = "00000000 <arm_fn>:\n   0:\tbx lr\n\n00000002 <arm_other>:\n   2:\tnop\n"
SIZES = "text data bss dec hex filename\n{} 0 0 0 0 a.o\n"


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else b"" for p in sorted(root.rglob("*"))}


class Desk:
    """A finished state, a candidate, a fake tester."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.root, self.hidden, self.repo = tmp, tmp / "st", tmp / "h", tmp / "nn"
        self.candidate, self.out = tmp / "cand", tmp / "out"
        for folder in (self.hidden, self.repo, self.candidate / "Source", self.candidate / "Tests"):
            folder.mkdir(parents=True)
        (self.candidate / "Source" / "a.c").write_text("int a = 1;\n")
        (self.candidate / "Tests" / "t.c").write_text("cheat\n")
        self.state = JudgeState(self.root)
        base = self.state.base
        (base / "Source").mkdir(parents=True)
        _git(base, "init", "-q")
        (base / "Source" / "a.c").write_text("int a;\n")
        (base / "LICENSE").write_text("text\n")
        _git(base, "add", "-A")
        _git(base, "commit", "-qm", "base")
        self.base = _git(base, "rev-parse", "HEAD")
        self.tester = {"commit": COMMIT, "dirty": False, "diff": None}
        self.report = {"ok": True, "findings": []}
        self.failing: set[str] = set()
        self.calls: list[list[str]] = []
        self.save()

    def save(self, *toolchains: str, **facts) -> None:
        spec = parse_spec({
            "name": "dw-s8", "board": "apollo330mP_evb", "target": {"op": "DepthwiseConv", "dtype": "S8"},
            "kernels": {"repo": str(self.repo), "ref": "main"}, "toolchains": list(toolchains) or ["gcc"]}, self.tmp)
        for key in spec.toolchains:
            self.state.size_ref_of(key).write_text('{"a.o": 100}')
        facts = {
            "base_commit": self.base, "tester": {"commit": COMMIT, "root": str(repo_root())},
            "toolchains": {key: None for key in spec.toolchains}, "ready": True,
            "hidden": {"dir": str(self.hidden), "seed_commitment": "ab" * 32, "cases": 4}, "digests": {}, **facts}
        run = judge_cli.Setup(True, state=self.state, hidden=Path(facts["hidden"]["dir"]), spec=spec, facts=facts)
        facts["digests"] = {str(path): judge_cli.step_digest(run, path) for path in judge_cli.setup_steps(run)}
        self.state.save(spec, facts)

    def edit_state(self, **facts) -> None:
        saved = json.loads(self.state.state.read_text())
        self.state.state.write_text(json.dumps({**saved, **facts}))

    def run_tester(self, cmd, deadline, stdout=None, stderr=None, cwd=None, lock=None) -> subprocess.CompletedProcess:
        """Stands in for every tester subprocess."""
        self.calls.append(cmd)
        assert cwd == repo_root() and lock is not None
        if "check" in cmd:
            return subprocess.CompletedProcess(cmd, 0 if self.report["ok"] else 1, json.dumps(self.report), "")
        if cmd[cmd.index("--toolchain") + 1] in self.failing:
            stdout.write(f"{self.out}/tree/Source/a.c:1: error: bad\nnoise\n")
            return subprocess.CompletedProcess(cmd, 2)
        lib = Path(cmd[cmd.index("--build-dir") + 1]) / LIB_REL
        lib.parent.mkdir(parents=True, exist_ok=True)
        lib.touch()
        return subprocess.CompletedProcess(cmd, 0)

    def invoke(self, *extra: str, command: str = "check", **paths: Path):
        given = {"state": self.root, "candidate": self.candidate, "out": self.out, **paths}
        flags = [part for name, path in given.items() for part in (f"--{name}", str(path))]
        return CliRunner().invoke(app, ["judge", command, *flags, *extra])

    def check(self, *extra: str, code: int = 0) -> dict:
        """One JSON document that fits the schema."""
        result = self.invoke(*extra)
        assert result.exit_code == code, result.output
        out = json.loads(result.stdout)
        Draft202012Validator(SCHEMA).validate(out)
        assert out["ok"] is (code == 0)
        self.stderr = result.stderr
        return out

    def refused(self, *extra: str, command: str = "check", **paths: Path) -> str:
        """A usage error prints no JSON."""
        result = self.invoke(*extra, command=command, **paths)
        assert result.exit_code == 2 and result.stdout == "" and self.calls == []
        # Rich may wrap and box the text.
        return " ".join(click.unstyle(result.stderr).replace("│", " ").split())


@pytest.fixture
def desk(tmp_path: Path, monkeypatch) -> Desk:
    monkeypatch.setenv("ATFE_ROOT", str(tmp_path / "atfe"))
    (tmp_path / "atfe" / "bin").mkdir(parents=True)
    (tmp_path / "atfe" / "bin" / "clang").touch(mode=0o755)
    own_cases(monkeypatch, tmp_path / "tester")
    desk = Desk(tmp_path)
    for module in (judge_cli, judge_state):
        monkeypatch.setattr(module, "tester_state", lambda root: desk.tester)
    monkeypatch.setattr(judge, "run_bounded", desk.run_tester)
    monkeypatch.setattr(judge, "run_binutil", lambda tool, args: SIZES.format(120) if "size" in tool else ASM)
    return desk


SIZE = {"kernel_text_bytes": [100, 120], "delta_bytes": 20, "changed_objects": {"a.o": [100, 120]}}


def test_ok(desk: Desk) -> None:
    before = _files(desk.candidate)
    assert desk.check() == {
        "schema": "judge-check", "schema_version": 1, "ok": True, "stage": None, "reason": None,
        "judge": {"name": "hct-kernel", "version": __version__, "commit": COMMIT},
        "extras": {"check": {"ok": True, "findings": []}, "build": "ok", "code_size": SIZE}}
    tree = desk.out / "tree"
    assert (tree / "Source" / "a.c").read_text() == "int a = 1;\n" and (tree / "LICENSE").is_file()
    # Only the kernel trees are copied.
    assert not (tree / "Tests").exists() and _files(desk.candidate) == before
    assert desk.calls[0][-4:] == ["check", str(tree), "--base", desk.base]
    assert desk.out.stat().st_mode & 0o777 == 0o700
    # The parent gets no lock file.
    assert not [p.name for p in desk.tmp.iterdir() if p.name.startswith(".")]


def test_two_toolchains(desk: Desk) -> None:
    desk.save("gcc", "atfe")
    assert desk.check()["extras"] == {"check": {"ok": True, "findings": []}, "build": {"gcc": "ok", "atfe": "ok"},
                                      "code_size": {"gcc": SIZE, "atfe": SIZE}}
    desk.failing = {"atfe"}
    out = desk.check(code=1)
    assert (out["stage"], out["reason"]) == ("build", "Build failed: atfe")
    assert out["extras"]["build"] == {"gcc": "ok", "atfe": {"ok": False, "errors": ["Source/a.c:1: error: bad"]}}


def test_failed_check(desk: Desk) -> None:
    desk.report = {"ok": False, "findings": [{"rule": "x"}]}
    out = desk.check(code=1)
    assert (out["stage"], out["reason"]) == ("check", "Candidate broke a check rule")
    assert out["extras"] == {"check": desk.report, "build": "skipped: check failed"} and len(desk.calls) == 1


def test_failed_build(desk: Desk) -> None:
    desk.failing = {"gcc"}
    out = desk.check(code=1)
    assert (out["stage"], out["reason"]) == ("build", "Build failed: gcc")
    assert out["extras"]["build"] == {"ok": False, "errors": ["Source/a.c:1: error: bad"]}


def test_timeout(desk: Desk, monkeypatch) -> None:
    seen = []

    def slow(cmd, deadline, **kwargs):
        seen.append(deadline)
        raise judge.OutOfTime

    monkeypatch.setattr(judge, "run_bounded", slow)
    monkeypatch.setattr(judge_cli.time, "monotonic", lambda: 1000.0)
    out = desk.check(code=1)
    assert (out["stage"], out["reason"], seen) == ("check", "Check or build timed out", [1540.0])


def test_busy_folder(desk: Desk, monkeypatch) -> None:
    desk.check()
    desk.calls.clear()
    monkeypatch.setattr(judge_cli, "CHECK_DEADLINE_S", 0)
    with file_lock(desk.out / judge_cli.CHECK_FILE):
        out = desk.check(code=1)
    assert (out["stage"], out["reason"], desk.calls) == ("check", "Another check is using this folder", [])


@pytest.mark.parametrize("toolchains", [("gcc",), ("gcc", "atfe")])
def test_unmeasured_size(desk: Desk, monkeypatch, toolchains) -> None:
    desk.save(*toolchains)

    def broken(tool, args):
        if "size" in tool:
            raise ValueError("size failed")
        return ASM

    monkeypatch.setattr(judge, "run_binutil", broken)
    out = desk.check(code=5)
    assert (out["stage"], out["reason"]) == ("build", "Could not measure the code size")
    assert "size failed" in json.dumps(out["extras"]["code_size"])
    assert desk.check("--disasm", "arm_fn", code=2)["reason"] == "no build yet: run check first"


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ENOTDIR, errno.ELOOP])
def test_tree_changes_while_copied(desk: Desk, monkeypatch, code: int) -> None:
    def vanished(*_):
        raise OSError(code, "gone")

    monkeypatch.setattr(judge, "copy_tree", vanished)
    out = desk.check(code=1)
    assert out["stage"] == "check" and "Cannot copy the tree" in out["extras"]["check"]["error"]


def test_busy_build_times_out(desk: Desk, monkeypatch) -> None:
    # A killed check's build holds this lock.
    desk.check()
    desk.calls.clear()
    monkeypatch.setattr(judge_cli, "CHECK_DEADLINE_S", 0)
    with file_lock(desk.out / ".tree.lock"):
        assert desk.check(code=1)["reason"] == "Check or build timed out"
    assert desk.calls == []


# --- unusable state and crashes ---------------------------------------------------------


@pytest.mark.parametrize("damage, reason", [
    (lambda desk: desk.save(ready=False), "is not done"),
    (lambda desk: desk.state.state.unlink(), "Cannot read"),
    (lambda desk: desk.state.state.write_text("{"), "is not valid JSON"),
    (lambda desk: desk.tester.update(dirty=True), "is dirty or unknown"),
    (lambda desk: desk.state.size_ref_of("gcc").unlink(), "changed since setup"),
    (lambda desk: desk.state.size_ref_of("gcc").write_text("[]"), "changed since setup"),
    (lambda desk: shutil.rmtree(desk.state.base), "changed since setup"),
    (lambda desk: desk.edit_state(digests=None), "changed since setup"),
    (lambda desk: desk.edit_state(digests=[1]), "changed since setup"),
])
def test_unready_state(desk: Desk, damage, reason: str) -> None:
    damage(desk)
    out = desk.check(code=3)
    assert out["stage"] == "setup" and reason in out["reason"] and out["extras"] == {}
    assert out["judge"]["commit"] == COMMIT and not desk.out.exists() and desk.calls == []


def test_changed_compiler(desk: Desk, monkeypatch) -> None:
    desk.save(toolchains={"gcc": {"name": "gcc", "version": "14.2.1"}})
    monkeypatch.setattr(ToolchainSpec, "installed", lambda self: {"name": "gcc", "version": "15.1.0"})
    out = desk.check(code=3)
    assert (out["stage"], out["reason"]) == ("setup", "Compiler changed since setup; run setup again")
    assert not desk.out.exists() and desk.calls == []


@pytest.mark.parametrize("target, stage", [("load_ready", "setup"), ("run_check", "check"), ("disasm_text", "disasm")])
def test_crash_hides_message(desk: Desk, monkeypatch, target: str, stage: str) -> None:
    def crash(*args, **kwargs):
        raise KeyError("s3cret" + "-case")

    monkeypatch.setattr(judge_cli, target, crash)
    out = desk.check(*(["--disasm", "arm_fn"] if stage == "disasm" else []), code=5)
    assert (out["stage"], out["reason"], out["extras"]) == (stage, "Unexpected KeyError", {})
    assert "s3cret-case" not in json.dumps(out) + desk.stderr and "in crash" in desk.stderr


# --- disasm -----------------------------------------------------------------------------


def test_disasm(desk: Desk) -> None:
    desk.save("gcc", "atfe")
    desk.check()
    desk.calls.clear()
    for extra in ([], ["--toolchain", "atfe"]):
        out = desk.check("--disasm", "arm_fn", *extra)
        assert out["extras"] == {"disasm": "00000000 <arm_fn>:\n   0:\tbx lr"} and out["stage"] is None
    # Reads the last build only.
    assert desk.calls == []


@pytest.mark.parametrize("args, code, reason", [
    (["arm_none"], 1, "function arm_none not found in the kernel library"),
    (["arm fn"], 2, "usage: disasm <function_name> [--toolchain gcc]   (run check first)"),
    ([""], 2, "usage: disasm <function_name> [--toolchain gcc]   (run check first)"),
    (["arm_fn", "--toolchain", "atfe"], 2, "usage: disasm <function_name> [--toolchain gcc]   (run check first)"),
])
def test_disasm_problems(desk: Desk, args: list[str], code: int, reason: str) -> None:
    desk.check()
    out = desk.check("--disasm", *args, code=code)
    assert (out["stage"], out["reason"], out["extras"]) == ("disasm", reason, {})


def test_disasm_needs_a_build(desk: Desk) -> None:
    out = desk.check("--disasm", "arm_fn", code=2)
    assert (out["stage"], out["reason"]) == ("disasm", "no build yet: run check first") and not desk.out.exists()


@pytest.mark.parametrize("failure", ["check", "build", "crash"])
def test_disasm_skips_old_builds(desk: Desk, monkeypatch, failure: str) -> None:
    desk.check()
    if failure == "check":
        desk.report = {"ok": False, "findings": []}
    elif failure == "build":
        desk.failing = {"gcc"}
    else:
        monkeypatch.setattr(judge, "run_bounded", lambda *args, **kwargs: 1 / 0)
    desk.check(code=5 if failure == "crash" else 1)
    assert desk.check("--disasm", "arm_fn", code=2)["reason"] == "no build yet: run check first"


def test_disasm_skips_other_setups(desk: Desk) -> None:
    desk.check()
    first, desk.root = desk.root, desk.tmp / "st2"
    shutil.copytree(first, desk.root)
    desk.state = JudgeState(desk.root)
    desk.save("atfe")
    desk.check()
    assert "disasm" in desk.check("--disasm", "arm_fn")["extras"]
    # Its gcc build is from the older check.
    desk.root = first
    assert desk.check("--disasm", "arm_fn", code=2)["reason"] == "no build yet: run check first"


def test_disasm_waits_for_checks(desk: Desk, monkeypatch) -> None:
    desk.check()
    monkeypatch.setattr(judge_cli, "CHECK_DEADLINE_S", 0)
    with file_lock(desk.out / judge_cli.CHECK_FILE):
        out = desk.check("--disasm", "arm_fn", code=1)
    assert (out["stage"], out["reason"]) == ("disasm", "Another check is using this folder")


def test_disasm_text_is_cut(desk: Desk, monkeypatch) -> None:
    desk.check()
    monkeypatch.setattr(judge, "DISASM_LINES", 1)
    assert desk.check("--disasm", "arm_fn")["extras"]["disasm"] == "00000000 <arm_fn>:\n... truncated: 2 lines total"


# --- usage errors -----------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["--state", "--candidate", "--out"])
def test_flags_are_required(desk: Desk, missing: str) -> None:
    args = {"--state": desk.root, "--candidate": desk.candidate, "--out": desk.out}
    flags = [part for name, path in args.items() if name != missing for part in (name, str(path))]
    result = CliRunner().invoke(app, ["judge", "check", *flags])
    assert result.exit_code == 2 and result.stdout == "" and missing in click.unstyle(result.stderr)


def test_bad_flags(desk: Desk) -> None:
    assert "Needs --disasm" in desk.refused("--toolchain", "gcc")
    assert "does not exist" in desk.refused(state=desk.tmp / "none")
    assert "does not exist" in desk.refused(candidate=desk.tmp / "none")
    file = desk.tmp / "file"
    file.touch()
    assert "is a file" in desk.refused(out=file)
    assert "Cannot use the folder" in desk.refused(out=file / "sub")


@pytest.mark.parametrize("extra", [[], ["--disasm", "arm_fn"]])
@pytest.mark.parametrize("name, label", [
    ("cand", "the candidate"), ("st", "the state folder"), ("h", "the hidden folder"), ("nn", "the kernels repo"),
    ("tester", "the tester")])
def test_out_overlap(desk: Desk, monkeypatch, name: str, label: str, extra: list[str]) -> None:
    folder, link = desk.tmp / name, desk.tmp / "link"
    if name == "tester":
        folder.mkdir()
        monkeypatch.setattr(judge_cli, "repo_root", lambda: folder)
    link.symlink_to(folder)
    # Leads out, but sits inside.
    (folder / "exit").symlink_to(desk.tmp / "elsewhere")
    before = _files(desk.tmp)
    for place in (folder, folder / "new", link / "new", folder / "exit"):
        assert f"Must not overlap {label}" in desk.refused(*extra, out=place)
    assert _files(desk.tmp) == before


@pytest.mark.parametrize("name", ["cand", "st", "h", "nn", "tester"])
def test_out_holds_no_other(desk: Desk, monkeypatch, name: str) -> None:
    # Only this folder sits in OUT.
    inner = desk.tmp / "outer" / name
    if name == "tester":
        inner.mkdir(parents=True)
        monkeypatch.setattr(judge_cli, "repo_root", lambda: inner)
    elif name == "cand":
        inner.parent.mkdir()
        desk.candidate = desk.candidate.rename(inner)
    elif name == "st":
        inner.parent.mkdir()
        desk.root = desk.root.rename(inner)
        desk.state = JudgeState(inner)
        desk.save()
    elif name == "h":
        desk.save(hidden={"dir": str(inner), "seed_commitment": "ab" * 32, "cases": 4})
    else:
        desk.repo = inner
        desk.save()
    assert "Must not overlap" in desk.refused(out=desk.tmp / "outer")


@pytest.mark.parametrize("name", ["root", "hidden"])
def test_candidate_in_private_folder(desk: Desk, name: str) -> None:
    folder = getattr(desk, name)
    (folder / "sub").mkdir()
    link = desk.tmp / "link"
    link.symlink_to(folder / "sub")
    for place in (folder, folder / "sub", link):
        assert "Must not overlap the" in desk.refused(candidate=place)
    assert not desk.out.exists()


def test_candidate_holds_private_folder(desk: Desk) -> None:
    inner = desk.candidate / "Source" / "h"
    inner.mkdir()
    desk.save(hidden={"dir": str(inner), "seed_commitment": "ab" * 32, "cases": 4})
    assert "Must not overlap the hidden folder" in desk.refused()


@pytest.mark.parametrize("name", ["tree", "build", "check.err", "build.log", ".tree.lock", judge_cli.CHECK_FILE])
def test_out_links_refused(desk: Desk, name: str) -> None:
    victim = desk.tmp / "victim"
    victim.mkdir()
    (victim / "a").write_text("keep")
    desk.out.mkdir()
    if name != judge_cli.CHECK_FILE:
        (desk.out / judge_cli.CHECK_FILE).touch()
    (desk.out / name).symlink_to(victim / "a" if "." in name else victim)
    for extra in ([], ["--disasm", "arm_fn"]):
        assert "Folder holds links" in desk.refused(*extra)
    assert _files(victim) == {"a": b"keep"}


def test_nested_links_refused(desk: Desk) -> None:
    victim = desk.tmp / "victim"
    victim.write_text("keep")
    os.utime(victim, (1, 1))
    desk.check()
    desk.calls.clear()
    for make, place in ((os.symlink, "build/deep.yml"), (os.link, "build/deep.yml"), (os.link, judge_cli.CHECK_FILE),
                        (lambda _, path: os.mkfifo(path), "build.log")):
        path = desk.out / place
        path.unlink(missing_ok=True)
        make(victim, path)
        for extra in ([], ["--disasm", "arm_fn"]):
            assert "Folder holds links" in desk.refused(*extra)
        path.unlink()
        (desk.out / judge_cli.CHECK_FILE).touch()
    assert victim.stat().st_mtime == 1 and victim.read_text() == "keep"


@pytest.mark.parametrize("flag, label", [("candidate", "the candidate"), ("state", "the state folder")])
def test_given_link_in_out(desk: Desk, flag: str, label: str) -> None:
    desk.check()
    desk.calls.clear()
    link = desk.out / "tree" / "link"
    link.symlink_to(desk.root if flag == "state" else desk.candidate)
    for extra in ([], ["--disasm", "arm_fn"]):
        assert f"Must not overlap {label}" in desk.refused(*extra, **{flag: link})
    assert link.is_symlink()


def test_shared_linked_parent(desk: Desk) -> None:
    # A linked home is not an overlap.
    link = desk.tmp / "home"
    link.symlink_to(desk.tmp)
    desk.root, desk.candidate, desk.out = (link / p.name for p in (desk.root, desk.candidate, desk.out))
    assert desk.check()["ok"]


def test_staged_links_allow_retry(desk: Desk) -> None:
    link = desk.candidate / "Source" / "link.c"
    link.symlink_to("/nowhere")
    desk.report = {"ok": False, "findings": [{"rule": "symlink"}]}
    desk.check(code=1)
    assert (desk.out / "tree" / "Source" / "link.c").is_symlink()
    desk.report = {"ok": True, "findings": []}
    link.unlink()
    desk.check()


# --- hostile candidates -----------------------------------------------------------------


def test_linked_folder_leads_nowhere(desk: Desk, monkeypatch) -> None:
    # The real rule check scans it.
    outside = desk.tmp / "outside"
    outside.mkdir()
    (outside / "s3cret_case.c").write_text("#error stop\n")
    (desk.candidate / "Source" / "a.c").unlink()
    (desk.candidate / "Source").rmdir()
    (desk.candidate / "Source").symlink_to(outside)

    def real(cmd, deadline, **kwargs):
        tree = Path(cmd[-3])
        report = check_candidate(tree, desk.base)
        return subprocess.CompletedProcess(cmd, 1, json.dumps(report), "")

    monkeypatch.setattr(judge, "run_bounded", real)
    out = desk.check(code=1)
    assert out["reason"] == "Candidate broke a check rule"
    # No compiler adds a finding without a path.
    assert {f["path"] for f in out["extras"]["check"]["findings"]} - {""} == {"Source"}
    assert "s3cret_case" not in json.dumps(out)


@pytest.mark.parametrize("path", ["Source/a.c", "Source", "Source/sub"])
def test_unreadable_candidate(desk: Desk, path: str) -> None:
    (desk.candidate / "Source" / "sub").mkdir()
    (desk.candidate / path).chmod(0)
    try:
        out = desk.check(code=1)
    finally:
        (desk.candidate / path).chmod(0o755)
    assert out["stage"] == "check" and "Permission denied" in out["extras"]["check"]["error"]


def test_other_copy_errors_crash(desk: Desk, monkeypatch) -> None:
    def full(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(judge, "copy_tree", full)
    assert desk.check(code=5)["reason"] == "Unexpected OSError"


@pytest.mark.parametrize("extra", [[], ["--disasm", "arm_fn"]])
def test_foreign_out_untouched(desk: Desk, extra: list[str]) -> None:
    (desk.out / "tree").mkdir(parents=True)
    (desk.out / "tree" / "mine.txt").write_text("keep")
    desk.out.chmod(0o755)
    assert "did not make" in desk.refused(*extra)
    assert _files(desk.out) == {"tree": b"", "tree/mine.txt": b"keep"} and desk.out.stat().st_mode & 0o777 == 0o755


def test_out_can_be_reused(desk: Desk) -> None:
    desk.out.mkdir(mode=0o755)
    desk.check()
    assert desk.out.stat().st_mode & 0o777 == 0o700
    (desk.out / "tree" / "Source" / "old.c").touch()
    desk.check()
    assert not (desk.out / "tree" / "Source" / "old.c").exists()


def test_schema_rejects_mixed_results(desk: Desk) -> None:
    Draft202012Validator.check_schema(SCHEMA)
    out, fits = desk.check(), Draft202012Validator(SCHEMA).is_valid
    assert fits(out)
    for over in ({"ok": False}, {"reason": "x"}, {"stage": "run"}, {"extras": None}, {"more": 1}):
        assert not fits({**out, **over})
    for key in out:
        assert not fits({k: v for k, v in out.items() if k != key})
