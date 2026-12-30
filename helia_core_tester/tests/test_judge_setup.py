"""`judge setup`: checks, output, resume and secrets."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator
from typer.testing import CliRunner

from helia_core_tester import __version__
from helia_core_tester.agent_loop.setup import pin_tester
from helia_core_tester.cli import app
from helia_core_tester.core.path_layout import generated_tests_dir
from helia_core_tester.generation.random_shapes import hidden_root, hidden_secret, seed_commitment
from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.candidate_eval import RunSpec
from helia_core_tester.hardware.toolchain import ToolchainSpec
from helia_core_tester.judge import cli as judge_cli
from helia_core_tester.judge import setup
from helia_core_tester.judge import state as judge_state
from helia_core_tester.judge.legs import file_lock
from helia_core_tester.judge.setup import InitError
from helia_core_tester.judge.spec import parse_spec
from helia_core_tester.judge.state import JudgeState, StateError, load_ready
from helia_core_tester.tests.test_agent_loop import booked_steps
from helia_core_tester.tests.test_judge_cli import SPEC

SCHEMA = json.loads(resources.files("helia_core_tester.judge").joinpath("schemas/judge-setup.schema.json").read_text())
SEED = "5eed" * 16
OTHER_SEED = "0dd5" * 16
COMMIT = "c" * 40
GCC = {"name": "gcc", "version": "14.2.1"}
CASE_ID = "hsecretcase"
CODES = {"ready": 0, "invalid": 2, "refused": 3, "error": 5}


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", "-C", str(repo), *args], env=env, check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(repo: Path, text: str) -> str:
    (repo / "k.c").write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", text)
    return _git(repo, "rev-parse", "HEAD")


def _tree(root: Path) -> dict[str, tuple[int, bytes]]:
    """Every path with its mode and bytes."""
    return {str(p.relative_to(root)): (p.lstat().st_mode, p.read_bytes() if p.is_file() else b"")
            for p in sorted(root.rglob("*"))}


def fake_tools(monkeypatch, folder: Path, candidate: str) -> Path:
    """PATH gets a farm-agent and uv; returns the farm log.

    `candidate` is shell for `candidate ...`; `judge ...` runs for real.
    """
    folder.mkdir()
    log = folder / "farm.log"
    (folder / "farm-agent").write_text(f"""#!{sys.executable}
import json, os, signal, subprocess, sys
with open({str(log)!r}, "a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
# Jobs start elsewhere, with few variables.
env = {{name: os.environ[name] for name in ("PATH", "HOME") if name in os.environ}}
job = subprocess.Popen(sys.argv[sys.argv.index("--") + 1:], cwd="/", env=env)
signal.signal(signal.SIGTERM, lambda *_: job.terminate())
sys.exit(job.wait())
""")
    (folder / "uv").write_text(f"""#!/bin/sh
cd "$2" && shift 5
[ "$1" = judge ] && exec {sys.executable} -m helia_core_tester "$@"
{candidate}
""")
    for name in ("farm-agent", "uv"):
        (folder / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
    return log


def wait_for(path: Path) -> None:
    end = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < end, f"no {path.name}"
        time.sleep(0.05)


class Bench:
    """A kernels repo, a spec and fake steps."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.repo, self.spec = tmp, tmp / "nn", tmp / "dw.yaml"
        self.state, self.hidden, self.seed = tmp / "st", tmp / "h", tmp / "seed"
        self.repo.mkdir()
        _git(self.repo, "init", "-q", "-b", "main")
        self.base = _commit(self.repo, "one")
        self.seed.write_text(SEED + "\n")
        self.tester = {"commit": COMMIT, "dirty": False, "diff": None}
        # Log names of the steps run.
        self.steps: list[str] = []
        self.bookings: list[list[str]] = []
        self.fail = ""
        self.generated = 4
        self.write_spec()

    def write_spec(self, **over) -> None:
        # JSON is valid YAML.
        self.spec.write_text(json.dumps({
            "name": "dw-s8", "board": "apollo330mP_evb", "target": {"op": "DepthwiseConv", "dtype": "S8"},
            "kernels": {"repo": "nn", "ref": "main"}, "hidden_shapes": 4, "repeats": 2, **over}))

    def fake_run(self, cmd, log, cwd=None, env=None) -> None:
        if cmd[0] == "farm-agent":
            assert log == self.state.resolve() / "logs" / "baselines.log"
            self.bookings.append(cmd)
            for step, step_log in booked_steps(cmd):
                # The shell opens the log first.
                step_log.parent.mkdir(exist_ok=True)
                step_log.touch()
                self.fake_run(step, step_log)
            return
        self.steps.append(log.name)
        assert json.loads((self.state / "judge.json").read_text())["ready"] is False
        if self.fail == log.name:
            raise InitError(f"{cmd[0]} exited 1; see {log}")
        if "generate" in cmd:
            hidden = Path(cmd[cmd.index("--hidden-dir") + 1])
            # Claimed, private and empty by now.
            assert hidden.stat().st_mode & 0o777 == 0o700 and [p.name for p in hidden.iterdir()] == [setup.OWNER_FILE]
            root = hidden_root(hidden, "cortex-m55")
            root.mkdir(parents=True)
            secret = hidden_secret(Path(cmd[cmd.index("--hidden-seed-file") + 1]).read_text())
            summary = {"seed_commitment": seed_commitment(secret), "cases": 6, "case": CASE_ID}
            (root / "summary.json").write_text(json.dumps(summary))
            # Generation dropped two of six.
            for n in range(self.generated):
                case = generated_tests_dir(hidden, "cortex-m55", "int") / "op" / f"{CASE_ID}{n}"
                case.mkdir(parents=True)
                (case / "descriptor.yaml").write_text("")
        if "baseline" in cmd:
            out = Path(cmd[cmd.index("--out") + 1])
            base = _git(self.state / "base", "rev-parse", "HEAD")
            for session in ("s0", "s1"):
                bundle = out / "bundles" / session
                bundle.mkdir(parents=True)
                hidden = self.generated if "--hidden-set" in cmd else 0
                rows = [("v0", "false"), *((f"{CASE_ID}{n}", "true") for n in range(hidden))]
                (bundle / "case_summary.csv").write_text(
                    "case_id,hidden,median_cycles\n" + "".join(f"{case},{flag},10\n" for case, flag in rows))
                (bundle / "outputs").mkdir()
                (bundle / "outputs" / "v0.bin").write_text("golden")
                (bundle / "cases.json").write_text(json.dumps([{"case_id": c, "input_digest": "d"} for c, _ in rows]))
                (bundle / "session_summary.json").write_text(json.dumps({"case_count": len(rows), "selection": {
                    "hidden_set": {"seed_commitment": "", "cases": hidden}} if hidden else {}}))
                (bundle / "session_manifest.json").write_text(json.dumps({
                    "target": {"board": "apollo330mP_evb", "placement": {"name": cmd[cmd.index("--placement") + 1]}},
                    "build": {"toolchain": GCC, "kernels": {"commit": base}}}))
            copy = out / "kernels.git"
            _git(self.tmp, "init", "-q", "--bare", str(copy))
            # Background upkeep would change the digest.
            _git(copy, "-c", "maintenance.auto=false", "fetch", "-q", "--depth", "1", f"file://{self.state}/base", f"{base}:refs/heads/base")
            (out / "baseline.json").write_text(json.dumps({
                "schema": "hct.candidate_baseline", "schema_version": 1, "base_commit": base,
                "sessions": ["s0", "s1"], "run": RunSpec("apollo330mP_evb", self.repo).to_json()}))

    def args(self, *extra: str, hidden: bool = True) -> list[str]:
        secrets = ["--hidden-dir", str(self.hidden), "--seed-file", str(self.seed)] if hidden else []
        return ["--spec", str(self.spec), "--state", str(self.state), *secrets, *extra]

    def call(self, args: list[str]) -> dict:
        """One JSON object, valid and without secrets."""
        result = CliRunner().invoke(app, ["judge", "setup", *args])
        assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
        out = json.loads(result.stdout)
        Draft202012Validator(SCHEMA).validate(out)
        assert result.exit_code == CODES[out["status"]]
        for secret in (SEED, OTHER_SEED, CASE_ID):
            assert secret not in result.stdout + result.stderr
        self.stderr = result.stderr
        return out

    def setup(self, *extra: str) -> dict:
        self.steps.clear()
        self.bookings.clear()
        return self.call(self.args(*extra))

    def saved(self) -> dict:
        return json.loads((self.state / "judge.json").read_text())


ALL_STEPS = ["hidden.log", "baseline-tcm.log", "baseline-mram.log", "size-ref.log"]


def own_cases(monkeypatch, tester: Path) -> None:
    """Read public cases here, not the checkout's."""
    for name in ("discover_generated_tests", "unbridged_families"):
        real = getattr(judge_cli, name)
        monkeypatch.setattr(judge_cli, name, lambda root, real=real, **options: real(tester, **options))


@pytest.fixture
def bench(tmp_path: Path, monkeypatch) -> Bench:
    bench = Bench(tmp_path)
    own_cases(monkeypatch, tmp_path / "tester")
    for module in (judge_cli, judge_state):
        monkeypatch.setattr(module, "tester_state", lambda root: bench.tester)
    monkeypatch.setattr(setup, "_run", bench.fake_run)
    monkeypatch.setattr(ToolchainSpec, "installed", lambda self: GCC)
    monkeypatch.setattr(setup, "kernel_lib", lambda build: build)
    monkeypatch.setattr(setup, "object_sizes", lambda lib: {"k.o": 1})
    return bench


def test_schema_is_strict() -> None:
    Draft202012Validator.check_schema(SCHEMA)

    def walk(node) -> None:
        if isinstance(node, dict):
            if "properties" in node and "type" in node:
                assert node["additionalProperties"] is False and set(node["required"]) == set(node["properties"])
            for child in node.values():
                walk(child)
    walk(SCHEMA)


def test_setup_records_ready(bench: Bench) -> None:
    out = bench.setup()
    commitment = seed_commitment(SEED.encode())
    assert out == {
        "schema": "judge-setup", "schema_version": 1, "status": "ready", "reason": None,
        "judge": {"name": "hct-kernel", "version": __version__, "commit": COMMIT},
        "state": str(bench.state),
        "extras": {"dry_run": False, "base_commit": bench.base, "legs": ["tcm", "mram"], "toolchains": {"gcc": GCC},
                   "hidden": {"cases": 4, "seed_commitment": commitment},
                   "baselines": {"tcm": {"sessions": 2}, "mram": {"sessions": 2}}},
    }
    assert bench.steps == ALL_STEPS and "Recording baselines on apollo330mP_evb: tcm, mram..." in bench.stderr
    assert [cmd[4] for cmd in bench.bookings] == ["judge dw-s8 baseline"]
    state, spec, facts = load_ready(bench.state)
    assert facts.pop("created_at") and len(facts.pop("digests")) == 4
    assert facts == {
        "base_commit": bench.base, "tester": {"commit": COMMIT, "root": str(repo_root())}, "toolchains": {"gcc": GCC},
        "hidden": {"dir": str(bench.hidden), "seed_commitment": commitment, "cases": 4}, "ready": True}
    assert (state.base / "k.c").read_text() == "one" and state.size_ref.is_file()
    assert bench.state.stat().st_mode & 0o777 == 0o700 and SEED not in (bench.state / "judge.json").read_text()

    # A rerun skips done steps.
    created = bench.saved()["created_at"]
    assert bench.setup() == out and bench.steps == [] and bench.bookings == []
    assert bench.saved()["created_at"] == created and load_ready(bench.state)


def test_setup_without_hidden(bench: Bench) -> None:
    bench.write_spec(hidden_shapes=0)
    out = bench.call(bench.args(hidden=False))
    assert out["status"] == "ready" and out["extras"]["hidden"] is None
    assert load_ready(bench.state)[2]["hidden"] is None and not bench.hidden.exists()


def test_full_sha_and_moved_ref(bench: Bench) -> None:
    bench.write_spec(kernels={"repo": "nn", "ref": bench.base})
    _commit(bench.repo, "two")
    out = bench.setup()
    assert out["status"] == "ready" and out["extras"]["base_commit"] == bench.base
    # A branch keeps its first commit.
    bench.write_spec()
    bench.state, bench.hidden = bench.tmp / "st2", bench.tmp / "h2"
    bench.fail = "baseline-tcm.log"
    first = bench.setup()["extras"]["base_commit"]
    _commit(bench.repo, "three")
    bench.fail = ""
    out = bench.setup()
    assert out["status"] == "ready" and out["extras"]["base_commit"] == first != bench.base
    assert (bench.state / "base" / "k.c").read_text() == "two"


@pytest.mark.parametrize("at, step", enumerate(ALL_STEPS))
def test_failure_then_resume(bench: Bench, at: int, step: str) -> None:
    bench.fail = step
    out = bench.setup()
    assert out["status"] == "error" and out["reason"].endswith(f"see {bench.state}/logs/{step}")
    assert out["extras"]["base_commit"] == bench.base and bench.steps == ALL_STEPS[:at + 1]
    assert (out["extras"]["baselines"]["tcm"] is None) == (at < 2)
    with pytest.raises(StateError, match="is not done"):
        load_ready(bench.state)
    bench.fail = ""
    assert bench.setup()["status"] == "ready"
    assert bench.steps == ALL_STEPS[at:] and load_ready(bench.state)


def _real_state(tmp: Path) -> tuple[JudgeState, object]:
    """A saved spec in a folder that needs quotes."""
    state = JudgeState(tmp / "it's a $HOME; st")
    state.root.mkdir()
    spec = parse_spec({**SPEC, "kernels": {"repo": str(tmp), "ref": "main"}, "hidden_shapes": 0}, tmp)
    state.save(spec, {})
    return state, spec


FIND_OUT = """echo "$@"; while [ "$1" != --out ]; do shift; done
[ "${2##*/}" = tcm ] && { mkdir -p "$2"; echo '{}' > "$2/baseline.json"; exit 0; }
"""


def test_real_booking_keeps_finished_legs(tmp_path: Path, monkeypatch) -> None:
    state, spec = _real_state(tmp_path)
    log = fake_tools(monkeypatch, tmp_path / "bin", FIND_OUT + "echo broke >&2; exit 5")
    done: list[str] = []
    for legs in (["tcm", "mram"], ["mram"]):
        done.clear()
        with pytest.raises(InitError) as failed:
            setup.make_baselines(state, spec, None, lambda _: None, on_done=lambda path: done.append(path.name))
        assert str(failed.value).endswith(f"see {state.logs}/baseline-mram.log") and done == ["tcm"]
        assert (state.logs / "baseline-mram.log").read_text().splitlines()[-1] == "broke"
        booked = [step[1].name for step in booked_steps(["farm-agent", *json.loads(log.read_text().splitlines()[-1])])]
        assert booked == [f"baseline-{leg}.log" for leg in legs]
    assert f"--kernels {state.base} " in (state.logs / "baseline-tcm.log").read_text()
    assert len(log.read_text().splitlines()) == 2


@pytest.mark.parametrize("finished", [False, True])
def test_booking_failure_names_its_log(tmp_path: Path, monkeypatch, finished: bool) -> None:
    state, spec = _real_state(tmp_path)

    def booking(cmd: list[str], **options) -> subprocess.CompletedProcess:
        # Busy, or only the return failed.
        for step, _ in booked_steps(cmd) if finished else []:
            out = Path(step[step.index("--out") + 1])
            out.mkdir()
            (out / "baseline.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 75)

    monkeypatch.setattr(setup, "run_board", booking)
    state.logs.mkdir()
    (state.logs / "baseline-tcm.log").write_text("old")
    done: list[str] = []
    with pytest.raises(InitError) as failed:
        setup.make_baselines(state, spec, None, lambda _: None, on_done=lambda path: done.append(path.name))
    assert str(failed.value).endswith(f"see {state.logs}/baselines.log")
    assert done == (["tcm", "mram"] if finished else [])


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_stopped_setup_returns_the_board(tmp_path: Path, monkeypatch, signum: int) -> None:
    state, _ = _real_state(tmp_path)
    up, ended = tmp_path / "up", tmp_path / "ended"
    fake_tools(monkeypatch, tmp_path / "bin", FIND_OUT + f"""trap 'sleep 1; touch {ended}; exit 1' TERM
        touch {up}; while :; do sleep 0.05; done""")
    code = ("import signal, sys; from pathlib import Path\n"
            "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "from helia_core_tester.judge import setup\n"
            "from helia_core_tester.judge.state import JudgeState\n"
            "state = JudgeState(Path(sys.argv[1]))\n"
            "setup.make_baselines(state, state.load()[0], None, on_done=lambda path: print('done', path.name))\n")
    parent = subprocess.Popen([sys.executable, "-c", code, str(state.root)], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
    wait_for(up)
    parent.send_signal(signum)
    out, _ = parent.communicate(timeout=30)
    # The board came back after the job.
    assert ended.exists() and parent.returncode == 128 + signum
    assert out.splitlines()[-1] == "done tcm"


def test_change_while_booked_is_caught(bench: Bench) -> None:
    assert bench.setup()["status"] == "ready"
    (bench.state / "baselines/mram/baseline.json").unlink()
    real = bench.fake_run

    def damage(cmd, log, **options) -> None:
        # The tcm baseline is done and waiting.
        (bench.state / "baselines/tcm/bundles/s0/cases.json").write_text("[]")
        real(cmd, log, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(setup, "_run", damage)
        out = bench.setup()
    assert out["status"] == "error" and out["reason"].endswith("baselines/tcm changed during setup")


def test_base_tree_failure_resumes(bench: Bench, monkeypatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(judge_cli, "shallow_tree", lambda *a: (_ for _ in ()).throw(InitError("git fetch: broke")))
        out = bench.setup()
    assert (out["status"], out["reason"], bench.steps) == ("error", "git fetch: broke", [])
    assert bench.saved()["ready"] is False and bench.setup()["status"] == "ready"


def test_rerun_clears_ready_first(bench: Bench) -> None:
    assert bench.setup()["status"] == "ready"
    (bench.state / "size-ref.json").unlink()
    bench.fail = "size-ref.log"
    assert bench.setup()["status"] == "error" and bench.saved()["ready"] is False


def test_partial_hidden_set_is_refilled(bench: Bench) -> None:
    bench.fail = "hidden.log"
    bench.setup()
    (bench.hidden / "partial").mkdir()
    (bench.hidden / "stray").write_text("")
    inode = bench.hidden.stat().st_ino
    bench.fail = ""
    assert bench.setup()["status"] == "ready"
    # Never absent, so nobody else claims it.
    assert bench.hidden.stat().st_ino == inode and not (bench.hidden / "partial").exists()


def test_tester_change_mid_setup(bench: Bench, monkeypatch) -> None:
    monkeypatch.setattr(setup, "object_sizes", lambda lib: bench.tester.update(commit="d" * 40) or {"k.o": 1})
    out = bench.setup()
    assert out["status"] == "error" and out["reason"].startswith("Tester is at")
    assert bench.saved()["ready"] is False


# --- invalid ----------------------------------------------------------------------------


def test_missing_flags_print_json(bench: Bench) -> None:
    assert bench.call([])["reason"] == "--spec is required"
    out = bench.call(["--spec", str(bench.spec)])
    assert (out["status"], out["reason"], out["state"]) == ("invalid", "--state is required", None)


def test_unknown_flag_is_a_usage_error() -> None:
    result = CliRunner().invoke(app, ["judge", "setup", "--nope"])
    assert result.exit_code == 2 and result.stdout == "" and "No such option" in result.stderr


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
def test_invalid_inputs(bench: Bench, dry: list[str]) -> None:
    plain = ["--spec", str(bench.spec), "--state", str(bench.state), *dry]
    # The spec check comes before everything.
    bench.tester["dirty"] = True
    before = _tree(bench.tmp)
    for flags in ([], ["--seed-file", str(bench.seed)], ["--hidden-dir", str(bench.hidden)]):
        out = bench.call(plain + flags)
        assert (out["status"], out["reason"]) == ("invalid", "hidden_shapes needs --hidden-dir and --seed-file")
    assert bench.call(["--spec", str(bench.tmp / "none.yaml"), *dry])["status"] == "invalid"
    assert _tree(bench.tmp) == before
    bench.write_spec(hidden_shapes=0)
    for flags in (["--seed-file", str(bench.seed)], ["--hidden-dir", str(bench.hidden)]):
        out = bench.call(plain + flags)
        assert (out["status"], out["reason"]) == (
            "invalid", "--hidden-dir and --seed-file need hidden_shapes above 0")
    bench.write_spec(evals=3)
    assert bench.setup(*dry)["reason"] == "spec: unknown key 'evals'"
    assert not bench.state.exists()


# --- refused ----------------------------------------------------------------------------


@pytest.mark.parametrize("dirty, commit", [(True, COMMIT), (None, COMMIT), (None, None)])
def test_unclean_tester(bench: Bench, dirty, commit) -> None:
    bench.tester.update(dirty=dirty, commit=commit)
    before = _tree(bench.tmp)
    out = bench.setup()
    assert out["status"] == "refused" and "is dirty or unknown" in out["reason"]
    # A dry run allows it.
    assert bench.setup("--dry-run")["status"] == "ready"
    assert _tree(bench.tmp) == before


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
@pytest.mark.parametrize("over, reason", [
    ({"state": "nn/st"}, "State folder must sit outside"),
    ({"state": "link/st"}, "State folder must sit outside"),
    ({"state": "."}, "State folder must sit outside"),
    ({"state": str(repo_root() / "artifacts" / "st")}, "State folder must sit outside"),
    ({"state": str(repo_root().parent)}, "State folder must sit outside"),
    ({"hidden": "st/h"}, "Hidden folder must sit outside"),
    ({"hidden": "nn/h"}, "Hidden folder must sit outside"),
    ({"hidden": "link/h"}, "Hidden folder must sit outside"),
    ({"hidden": str(repo_root() / "h")}, "Hidden folder must sit outside"),
    ({"hidden": "."}, "Hidden folder must sit outside"),
    ({"seed": "nn/seed"}, "Seed file must sit outside"),
    ({"seed": "st/seed"}, "Seed file must sit outside"),
    ({"seed": "nn/linked"}, "Seed file must sit outside"),
    ({"seed": "h/seed"}, "Seed file must sit outside the hidden folder"),
    ({"seed": "h/linked"}, "Seed file must sit outside the hidden folder"),
    ({"seed": "none"}, "Seed file missing or short"),
    ({"seed": "short"}, "Seed file missing or short"),
    ({"seed": "binary"}, "Seed file missing or short"),
])
def test_bad_paths_refused(bench: Bench, dry: list[str], over: dict, reason: str) -> None:
    (bench.tmp / "link").symlink_to(bench.repo)
    (bench.tmp / "short").write_text("5eed")
    (bench.tmp / "binary").write_bytes(b"\xff" * 64)
    if over.get("seed", "").endswith("linked"):
        (bench.tmp / over["seed"]).parent.mkdir(exist_ok=True)
        (bench.tmp / over["seed"]).symlink_to(bench.seed)
    for name, value in over.items():
        setattr(bench, name, bench.tmp / value)
    before = _tree(bench.tmp)
    out = bench.setup(*dry)
    assert out["status"] == "refused" and out["reason"].startswith(reason)
    assert _tree(bench.tmp) == before and not bench.steps


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
def test_fresh_refusals(bench: Bench, dry: list[str]) -> None:
    # Even an empty hidden folder is taken.
    bench.hidden.mkdir()
    assert bench.setup(*dry)["reason"] == "Hidden folder already exists; use a new one"
    bench.hidden.rmdir()
    bench.write_spec(kernels={"repo": "nn", "ref": "nope"})
    out = bench.setup(*dry)
    assert out["status"] == "refused" and out["reason"].startswith("git rev-parse")
    bench.write_spec()
    bench.state.mkdir(mode=0o755)
    (bench.state / "keep").write_text("mine")
    before = _tree(bench.tmp)
    out = bench.setup(*dry)
    assert out["status"] == "refused" and out["reason"].endswith("is not empty")
    assert _tree(bench.tmp) == before
    (bench.state / "keep").unlink()
    # An empty folder becomes private.
    assert bench.setup(*dry)["status"] == "ready"
    assert bench.state.stat().st_mode & 0o777 == (0o755 if dry else 0o700)


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
@pytest.mark.parametrize("change, reason", [
    ("spec", "holds a different spec"), ("commit", "Another tester or commit"), ("root", "Another tester or commit"),
    ("hidden", "another hidden folder or seed"), ("seed", "another hidden folder or seed"),
    ("facts", "another hidden folder or seed"), ("base", "not a full SHA"), ("json", "not valid JSON"),
])
def test_resume_refusals(bench: Bench, dry: list[str], change: str, reason: str) -> None:
    assert bench.setup()["status"] == "ready"
    data = bench.saved()
    if change == "spec":
        bench.write_spec(repeats=3)
    elif change == "commit":
        bench.tester["commit"] = "d" * 40
    elif change == "hidden":
        bench.hidden = bench.tmp / "h2"
    elif change == "seed":
        bench.seed.write_text(OTHER_SEED)
    elif change == "json":
        (bench.state / "judge.json").write_text("{oops")
    else:
        data.update({"root": {"tester": {"commit": COMMIT, "root": "/other"}}, "facts": {"hidden": "x"},
                     "base": {"base_commit": "main"}}[change])
        (bench.state / "judge.json").write_text(json.dumps(data))
    before = _tree(bench.tmp)
    out = bench.setup(*dry)
    assert out["status"] == "refused" and reason in out["reason"] and not bench.steps
    assert _tree(bench.tmp) == before


def test_hidden_folder_has_one_owner(bench: Bench) -> None:
    bench.fail = "hidden.log"
    assert bench.setup()["status"] == "error"
    first, bench.state = bench.state, bench.tmp / "st2"
    # Claimed, though still empty.
    assert [path.name for path in bench.hidden.iterdir()] == [setup.OWNER_FILE]
    assert bench.setup()["reason"] == "Hidden folder already exists; use a new one"
    bench.state, bench.fail = first, ""
    assert bench.setup()["status"] == "ready"


def test_unrecorded_claim_is_never_wiped(bench: Bench, monkeypatch) -> None:
    def crash(*args) -> None:
        raise OSError(28, "disk full")

    with monkeypatch.context() as patch:
        patch.setattr(judge_state.JudgeState, "save", crash)
        assert bench.setup()["reason"] == "disk full"
    # The failed save gave the folder back.
    assert not bench.hidden.exists()
    bench.hidden.mkdir()
    (bench.hidden / "keep").write_text("")
    out = bench.setup()
    assert out["status"] == "refused" and (bench.hidden / "keep").is_file()


def test_failed_first_save_resumes(bench: Bench, monkeypatch) -> None:
    def full(path, data) -> None:
        path.with_suffix(".tmp").write_text("{")
        raise OSError(28, "disk full")

    with monkeypatch.context() as patch:
        patch.setattr(judge_state, "write_state", full)
        assert bench.setup()["status"] == "error"
    assert bench.setup()["status"] == "ready" and load_ready(bench.state)


def test_failed_resume_save_keeps_hidden(bench: Bench, monkeypatch) -> None:
    bench.setup()

    def full(*args) -> None:
        raise OSError(28, "disk full")

    with monkeypatch.context() as patch:
        patch.setattr(judge_state, "write_state", full)
        assert bench.setup()["status"] == "error"
    assert (bench.hidden / "done").is_file() and bench.setup()["status"] == "ready"


@pytest.mark.parametrize("path, steps", [
    ("baselines/tcm/baseline.json", ["baseline-tcm.log", "size-ref.log"]), ("size-ref.json", ["size-ref.log"]),
])
@pytest.mark.parametrize("text", ["", "{", "{}"])
def test_half_written_record_is_redone(bench: Bench, path: str, steps: list[str], text: str) -> None:
    bench.setup()
    (bench.state / path).write_text(text)
    out = bench.setup()
    assert out["status"] == "ready" and bench.steps == steps
    assert out["extras"]["baselines"]["tcm"] == {"sessions": 2} and json.loads((bench.state / path).read_text())


@pytest.mark.parametrize("lost", ["descriptor.yaml", "summary.json"])
def test_emptied_hidden_set_is_redone(bench: Bench, lost: str) -> None:
    bench.setup()
    for path in bench.hidden.rglob(lost):
        path.unlink()
    out = bench.setup()
    assert out["extras"]["hidden"]["cases"] == 4 and bench.steps == ["hidden.log"]


def test_partly_lost_hidden_set_is_redone(bench: Bench) -> None:
    bench.setup()
    next(bench.hidden.rglob("descriptor.yaml")).unlink()
    out = bench.setup()
    # The good baselines stay.
    assert out["extras"]["hidden"]["cases"] == 4 and bench.steps == ["hidden.log"]


def test_another_hidden_set_redoes_baselines(bench: Bench) -> None:
    bench.setup()
    next(bench.hidden.rglob("descriptor.yaml")).unlink()
    bench.generated = 3
    out = bench.setup()
    assert out["extras"]["hidden"]["cases"] == 3 and bench.steps == ALL_STEPS


@pytest.mark.parametrize("step", ["tcm", "size-ref.json"])
def test_unsealed_step_is_redone(bench: Bench, monkeypatch, step: str) -> None:
    real = judge_cli.seal_step

    def stop(run, path: Path) -> None:
        if path.name == step:
            raise OSError(28, "disk full")
        real(run, path)

    with monkeypatch.context() as patch:
        patch.setattr(judge_cli, "seal_step", stop)
        assert bench.setup()["status"] == "error"
    assert bench.setup()["status"] == "ready"
    # Sealed steps are kept.
    assert bench.steps == (ALL_STEPS[1:] if step == "tcm" else ["size-ref.log"])


@pytest.mark.parametrize("lost", ["st/baselines/tcm/bundles/s1/cases.json", "h/artifacts"])
def test_loss_during_setup_is_not_ready(bench: Bench, monkeypatch, lost: str) -> None:
    real = judge_cli.seal_step

    def lose(run, path: Path) -> None:
        real(run, path)
        if path.name == "mram":
            target = bench.tmp / lost
            shutil.rmtree(target) if target.is_dir() else target.unlink()

    with monkeypatch.context() as patch:
        patch.setattr(judge_cli, "seal_step", lose)
        out = bench.setup()
    assert out["status"] == "error" and out["reason"].endswith("changed during setup")
    assert bench.saved()["ready"] is False and bench.setup()["status"] == "ready"


def test_baseline_run_without_output(bench: Bench, monkeypatch) -> None:
    real = bench.fake_run
    monkeypatch.setattr(setup, "_run", lambda cmd, log, **kw: None if cmd[0] == "farm-agent" else real(cmd, log, **kw))
    out = bench.setup()
    assert (out["status"], out["reason"]) == ("error", "The tcm baseline is unusable")
    assert bench.saved()["ready"] is False


def test_dry_run_shows_damage(bench: Bench) -> None:
    bench.setup()
    (bench.state / "baselines/tcm/bundles/s1/case_summary.csv").write_text("")
    baselines = bench.setup("--dry-run")["extras"]["baselines"]
    assert baselines == {"tcm": None, "mram": {"sessions": 2}} and not bench.steps


def test_eval_leftovers_change_nothing(bench: Bench) -> None:
    bench.setup()
    out = bench.state / "baselines/tcm"
    for name in ("logs", "snapshot"):
        (out / name).mkdir()
        (out / name / "eval").write_text("")
    # A candidate may hold links.
    (out / "snapshot" / "Source").symlink_to(bench.repo)
    assert bench.setup()["status"] == "ready" and bench.steps == []


@pytest.mark.parametrize("name", ["case_summary.csv", "cases.json", "session_manifest.json", "session_summary.json"])
@pytest.mark.parametrize("cut", ["all", "half", "last"])
def test_damaged_bundle_is_redone(bench: Bench, name: str, cut: str) -> None:
    bench.setup()
    path = bench.state / "baselines/tcm/bundles/s1" / name
    good = path.read_text()
    path.write_text(good[:{"all": 0, "half": len(good) // 2, "last": -1}[cut]])
    assert bench.setup()["status"] == "ready"
    assert bench.steps == ["baseline-tcm.log", "size-ref.log"] and path.read_text() == good


@pytest.mark.parametrize("name, old, new", [
    ("bundles/{}/session_manifest.json", None, "{}"),
    ("bundles/{}/session_summary.json", '"seed_commitment": ""', '"seed_commitment": "x"'),
    ("bundles/{}/case_summary.csv", ",10", ",NaN"),
    ("baseline.json", '["s0", "s1"]', '["s0", "s0"]'),
    ("baseline.json", '["s0", "s1"]', '["s0"]'),
    ("bundles/{}/outputs/v0.bin", None, None),
])
def test_changed_baseline_is_redone(bench: Bench, name: str, old: str | None, new: str | None) -> None:
    bench.setup()
    # Every repeat alike, so none disagree.
    for session in ("s0", "s1"):
        path = bench.state / "baselines/tcm" / name.format(session)
        if new is None:
            path.unlink()
        else:
            text = path.read_text()
            assert old is None or old in text or session == "s1"
            path.write_text(new if old is None else text.replace(old, new))
    assert bench.setup()["status"] == "ready"
    assert bench.steps == ["baseline-tcm.log", "size-ref.log"]


def test_all_damaged_at_once(bench: Bench) -> None:
    bench.setup()
    next(bench.hidden.rglob("descriptor.yaml")).unlink()
    for path in bench.state.glob("baselines/*/baseline.json"):
        path.write_text("{")
    out = bench.setup()
    assert out["extras"]["hidden"]["cases"] == 4 and bench.steps == ALL_STEPS


def test_changed_hidden_file_is_redone(bench: Bench) -> None:
    bench.setup()
    next(bench.hidden.rglob("descriptor.yaml")).write_text("changed")
    assert bench.setup()["status"] == "ready" and bench.steps == ["hidden.log"]


@pytest.mark.parametrize("damage", ["gone", "ref", "object", "commit"])
def test_unusable_kernel_copy_is_redone(bench: Bench, damage: str) -> None:
    bench.setup()
    out = bench.state / "baselines/tcm"
    copy = out / "kernels.git"
    if damage == "gone":
        shutil.rmtree(copy)
    elif damage == "ref":
        _git(copy, "update-ref", "-d", "refs/heads/base")
    elif damage == "object":
        for path in copy.glob("objects/**/*"):
            if path.is_file():
                path.chmod(0o600)
                path.write_bytes(b"")
    else:
        meta = json.loads((out / "baseline.json").read_text())
        (out / "baseline.json").write_text(json.dumps({**meta, "base_commit": "d" * 40}))
    assert bench.setup()["status"] == "ready" and bench.steps == ["baseline-tcm.log", "size-ref.log"]


def test_empty_hidden_set_is_not_ready(bench: Bench) -> None:
    bench.generated = 0
    out = bench.setup()
    assert out["status"] == "error" and out["extras"]["hidden"]["cases"] is None


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
@pytest.mark.parametrize("hard", [False, True])
@pytest.mark.parametrize("name", ["judge.tmp", "judge.json", ".setup.lock", "logs/hidden.log", "baselines/tcm", "base",
                                  "size-ref-build/nsx_app/nsx.yml", "baselines/tcm/bundles/s0/x"])
def test_linked_records_are_refused(bench: Bench, dry: list[str], name: str, hard: bool) -> None:
    target = bench.tmp / "precious"
    target.write_text("keep")
    link = bench.state / name
    link.parent.mkdir(parents=True)
    link.hardlink_to(target) if hard else link.symlink_to(target)
    out = bench.setup(*dry)
    assert out["status"] == "refused" and out["reason"].startswith(f"Remove the link in {bench.state}")
    assert target.read_text() == "keep" and not bench.steps


def test_kernels_may_hold_links(bench: Bench) -> None:
    (bench.repo / "alias.c").symlink_to("k.c")
    _commit(bench.repo, "two")
    assert bench.setup()["status"] == "ready" and (bench.state / "base" / "alias.c").is_symlink()
    assert bench.setup()["status"] == "ready" and not bench.steps


def test_state_save_ignores_links(tmp_path: Path) -> None:
    (tmp_path / "precious").write_text("keep")
    (tmp_path / "judge.tmp").symlink_to(tmp_path / "precious")
    judge_state.write_state(tmp_path / "judge.json", {"a": 1})
    assert (tmp_path / "precious").read_text() == "keep"
    assert json.loads((tmp_path / "judge.json").read_text()) == {"a": 1} and not (tmp_path / "judge.tmp").exists()


def test_seed_through_hidden_link_refused(bench: Bench) -> None:
    bench.fail = "hidden.log"
    bench.setup()
    outside = bench.tmp / "outside"
    outside.mkdir()
    (outside / "seed").write_text(SEED)
    (bench.hidden / "link").symlink_to(outside)
    (bench.tmp / "way").symlink_to(bench.hidden / "link")
    before = _tree(bench.tmp)
    out = bench.call([*bench.args(), "--seed-file", str(bench.tmp / "way" / "seed")])
    assert (out["status"], out["reason"]) == ("refused", "Seed file must sit outside the hidden folder")
    assert _tree(bench.tmp) == before


def test_missing_bundle_is_redone(bench: Bench) -> None:
    bench.setup()
    (bench.state / "baselines/mram/bundles/s1/cases.json").unlink()
    assert bench.setup()["status"] == "ready" and "baseline-mram.log" in bench.steps


def test_unusable_result_is_not_ready(bench: Bench, monkeypatch) -> None:
    monkeypatch.setattr(setup, "object_sizes", lambda lib: {})
    out = bench.setup()
    assert out["status"] == "error" and bench.saved()["ready"] is False


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
@pytest.mark.parametrize("owner", [None, "/another/state"])
def test_replaced_hidden_folder_is_refused(bench: Bench, dry: list[str], owner: str | None) -> None:
    bench.fail = "baseline-tcm.log"
    bench.setup()
    shutil.rmtree(bench.hidden)
    bench.hidden.mkdir()
    (bench.hidden / "keep").write_text("")
    if owner:
        (bench.hidden / setup.OWNER_FILE).write_text(owner)
    bench.fail = ""
    before = _tree(bench.hidden)
    out = bench.setup(*dry)
    assert (out["status"], out["reason"]) == ("refused", judge_cli.HIDDEN_TAKEN)
    assert _tree(bench.hidden) == before and not bench.steps


def test_deleted_hidden_folder_is_remade(bench: Bench) -> None:
    bench.setup()
    shutil.rmtree(bench.hidden)
    assert bench.setup()["status"] == "ready" and bench.steps == ["hidden.log"]


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
@pytest.mark.parametrize("flag", ["--state", "--hidden-dir", "--seed-file"])
@pytest.mark.parametrize("hops", [1, 2])
def test_links_in_a_repo_are_refused(bench: Bench, dry: list[str], flag: str, hops: int) -> None:
    outside = bench.tmp / "outside"
    outside.mkdir()
    (outside / "x").write_text(SEED) if flag == "--seed-file" else None
    (bench.repo / "private").symlink_to(outside)
    first = bench.repo / "private"
    if hops == 2:
        # Outside, through the repo, and out again.
        (bench.tmp / "way").symlink_to(first)
        first = bench.tmp / "way"
    before = _tree(outside)
    out = bench.call([*bench.args(*dry), flag, str(first / "x")])
    assert out["status"] == "refused" and "must sit outside" in out["reason"]
    assert _tree(outside) == before and not bench.steps


def test_harmless_links_work(bench: Bench) -> None:
    (bench.tmp / "real").mkdir()
    (bench.tmp / "way").symlink_to(bench.tmp / "real")
    bench.state = bench.tmp / "way" / "st"
    out = bench.setup()
    assert (out["status"], out["state"]) == ("ready", str(bench.tmp / "real" / "st"))


def test_state_link_in_hidden_refused(bench: Bench) -> None:
    bench.fail = "hidden.log"
    bench.setup()
    (bench.hidden / "st").symlink_to(bench.state)
    bench.state = bench.hidden / "st"
    out = bench.setup()
    assert out["status"] == "refused" and "outside the hidden folder" in out["reason"]


def test_linked_folder_is_not_emptied(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "keep").write_text("")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    setup.empty_folder(tmp_path / "link")
    assert (tmp_path / "real" / "keep").is_file()


def test_tester_starts_anywhere(tmp_path: Path) -> None:
    # The farm: home folder, system PATH only.
    path = os.pathsep.join({str(Path(shutil.which(tool)).parent) for tool in ("uv", "git")})
    env = {"PATH": path, "HOME": os.environ["HOME"]}
    code = "import shutil, helia_core_tester; print(helia_core_tester.__file__, shutil.which('pytest'))"
    cmd = judge_state.JudgeState(tmp_path / "st").tester_cmd()
    done = subprocess.run([*cmd[:-1], "python", "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    module, pytest_path = done.stdout.split()
    assert Path(module).parents[1] == repo_root() and Path(pytest_path).is_file()


def test_late_hidden_claim_is_refused(bench: Bench, monkeypatch) -> None:
    claim = judge_cli.claim_hidden

    def raced(run) -> None:
        bench.hidden.mkdir()
        claim(run)

    monkeypatch.setattr(judge_cli, "claim_hidden", raced)
    out = bench.setup()
    assert out["status"] == "refused" and "already exists" in out["reason"]
    assert not bench.steps and not (bench.state / "judge.json").exists()


def test_busy_state_refused(bench: Bench) -> None:
    bench.state.mkdir()
    with file_lock(bench.state / judge_cli.LOCK_FILE, time.monotonic()):
        out = bench.setup()
        assert (out["status"], out["reason"]) == ("refused", "Another setup is using this state")
        assert not bench.steps and not bench.hidden.exists()
    assert bench.setup()["status"] == "ready"


def test_state_rechecked_under_lock(bench: Bench, monkeypatch) -> None:
    lock = judge_cli.file_lock

    def other_wins(path, deadline):
        # Another spec lands before our lock.
        monkeypatch.setattr(judge_cli, "file_lock", lock)
        bench.write_spec(repeats=3)
        hidden, bench.hidden = bench.hidden, bench.tmp / "h2"
        assert bench.setup()["status"] == "ready"
        bench.hidden = hidden
        bench.steps.clear()
        return lock(path, deadline)

    monkeypatch.setattr(judge_cli, "file_lock", other_wins)
    args = bench.args()
    out = bench.call(args)
    assert out["status"] == "refused" and "different spec" in out["reason"]
    assert not bench.steps and load_ready(bench.state)[1].repeats == 3


# --- dry run, paths and secrets ---------------------------------------------------------


def test_dry_run_writes_nothing(bench: Bench) -> None:
    before = _tree(bench.tmp)
    out = bench.setup("--dry-run")
    assert out["status"] == "ready" and out["extras"] == {
        "dry_run": True, "base_commit": bench.base, "legs": ["tcm", "mram"], "toolchains": None,
        "hidden": {"cases": None, "seed_commitment": seed_commitment(SEED.encode())},
        "baselines": {"tcm": None, "mram": None}}
    assert _tree(bench.tmp) == before and not bench.steps
    # A finished state stays ready.
    bench.setup()
    before = _tree(bench.tmp)
    extras = bench.setup("--dry-run")["extras"]
    assert extras["baselines"]["tcm"] == {"sessions": 2}
    assert extras["toolchains"] == {"gcc": GCC} and extras["hidden"]["cases"] == 4
    assert _tree(bench.tmp) == before and load_ready(bench.state)


def test_relative_paths(bench: Bench, monkeypatch) -> None:
    (bench.tmp / "cwd").mkdir()
    monkeypatch.chdir(bench.tmp / "cwd")
    out = bench.call(["--spec", "../dw.yaml", "--state", "../st", "--hidden-dir", "../h", "--seed-file", "../seed"])
    assert out["status"] == "ready" and out["state"] == str(bench.state)
    assert bench.saved()["hidden"]["dir"] == str(bench.hidden) and not list((bench.tmp / "cwd").iterdir())


def test_failed_step_keeps_secrets(bench: Bench, monkeypatch) -> None:
    leaky = bench.tmp / "leaky.py"
    leaky.write_text(f"import sys; print(open({str(bench.seed)!r}).read(), {CASE_ID!r}); sys.exit(1)")
    monkeypatch.undo()
    for module in (judge_cli, judge_state):
        monkeypatch.setattr(module, "tester_state", lambda root: bench.tester)
    monkeypatch.setattr(judge_state.JudgeState, "tester_cmd", lambda self: [sys.executable, str(leaky)])
    out = bench.setup()
    assert out["status"] == "error" and out["reason"].endswith("logs/hidden.log")
    # Only the private log has it.
    assert SEED in (bench.state / "logs" / "hidden.log").read_text()


def test_unexpected_error_hides_its_text(bench: Bench, monkeypatch) -> None:
    def broken(*args, **kwargs) -> None:
        raise ValueError(SEED)

    monkeypatch.setattr(setup, "make_size_ref", broken)
    out = bench.setup()
    assert (out["status"], out["reason"]) == ("error", "Unexpected ValueError")
    assert "in broken" in bench.stderr


@pytest.mark.parametrize("error", [PermissionError(13, "Permission denied"), shutil.Error([("a", "b", CASE_ID)])])
def test_file_errors_hide_case_ids(bench: Bench, monkeypatch, error: OSError) -> None:
    bench.setup()
    real = Path.read_bytes

    def denied(path: Path) -> bytes:
        if CASE_ID in str(path):
            error.filename = str(path) if error.errno else None
            raise error
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", denied)
    # The call checks both streams for ids.
    out = bench.setup()
    assert out["status"] == "error"
    assert out["reason"] == (f"{bench.hidden}: Permission denied" if error.errno else "Error")


def test_link_refusal_hides_case_ids(bench: Bench) -> None:
    bench.setup()
    folder = bench.state / "baselines/tcm/bundles/s0/outputs" / CASE_ID
    folder.mkdir(parents=True)
    (folder / "x").symlink_to(bench.seed)
    out = bench.setup()
    assert (out["status"], out["reason"]) == ("refused", f"Remove the link in {bench.state / 'baselines'}")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every folder")
def test_unreadable_folder_is_refused(bench: Bench) -> None:
    bench.setup()
    (bench.hidden / "done").unlink()
    logs, target = bench.state / "logs", bench.tmp / "outside"
    target.write_text("keep")
    logs.mkdir(exist_ok=True)
    (logs / "hidden.log").symlink_to(target)
    logs.chmod(0o300)
    try:
        out = bench.setup()
    finally:
        logs.chmod(0o700)
    assert (out["status"], out["reason"]) == ("refused", f"{logs}: Permission denied")
    assert target.read_text() == "keep" and bench.steps == []


def test_other_file_errors_name_the_file(bench: Bench) -> None:
    (bench.tmp / "file").write_text("")
    bench.state = bench.tmp / "file" / "st"
    out = bench.setup()
    assert out["status"] == "refused" and str(bench.tmp / "file") in out["reason"]


def test_interrupt_is_left_alone(bench: Bench, monkeypatch) -> None:
    def stop(*args) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(judge_cli, "load_spec", stop)
    with pytest.raises(KeyboardInterrupt):
        judge_cli.setup_command(bench.spec, bench.state, None, None, False)


def test_pin_tester_shares_check(monkeypatch) -> None:
    monkeypatch.setattr(judge_state, "tester_state", lambda root: {"commit": COMMIT, "dirty": True, "diff": None})
    # A given commit does not skip it.
    for sha in (None, COMMIT):
        with pytest.raises(InitError, match=r"^Tester .* is dirty or unknown; commit it\.$"):
            pin_tester(SimpleNamespace(tester=Path("/none")), sha)


@pytest.mark.parametrize("change", ["edit", "remove", "add", "damage", "family"])
def test_changed_cases_refused(bench: Bench, monkeypatch, change: str) -> None:
    root = generated_tests_dir(bench.tmp / "tester", "cortex-m55", "int") / "ConvolutionFunctions"

    def write(name: str, dtype: str = "S8", text: str = "1") -> None:
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "descriptor.yaml").write_text(
            f"name: {name}\noperator: DepthwiseConv\nactivation_dtype: {dtype}\nweight_dtype: S8\n# {text}\n")

    write("v0")
    write("other", "S16")
    assert bench.setup()["status"] == "ready"
    monkeypatch.setattr(judge_cli, "toolchain_drift", lambda *_: False)
    # Cases this judge never reads may change.
    write("other", "S16", "2")
    judge_cli.check_files(*load_ready(bench.state))
    if change == "remove":
        shutil.rmtree(root / "v0")
    elif change == "family":
        # Boards skip this one, but still list it.
        shutil.copytree(root / "v0", root.parent / "NewFunctions" / "v2")
    elif change == "damage":
        (root / "v0" / "descriptor.yaml").write_text("a: [")
    else:
        write("v0" if change == "edit" else "v1", text="2")
    with pytest.raises(StateError, match="changed since setup"):
        judge_cli.check_files(*load_ready(bench.state))
    # Setup measures again, then works.
    assert bench.setup()["status"] == "ready"
    judge_cli.check_files(*load_ready(bench.state))
