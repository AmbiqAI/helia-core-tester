from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from helia_core_tester.agent_loop import config
from helia_core_tester.agent_loop.workspace import Workspace
from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.toolchain import ToolchainSpec
from helia_core_tester.judge import setup
from helia_core_tester.judge import spec as judge_spec
from helia_core_tester.judge import state as judge_state
from helia_core_tester.judge.spec import SPEC_KEYS, ConfigError, JudgeSpec, load_spec, parse_spec
from helia_core_tester.judge.state import JudgeState, StateError, load_ready
from helia_core_tester.tests.test_agent_loop import booked_steps

EXAMPLES = sorted((repo_root() / "assets" / "campaigns").glob("*.example.yaml"))
SPEC = {"name": "dw-s8", "board": "apollo330mP_evb", "target": {"op": "DepthwiseConv", "dtype": "S8"},
        "kernels": {"repo": "nn", "ref": "a" * 40}}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_spec_matches_campaign(path: Path, tmp_path: Path, monkeypatch) -> None:
    # Some examples need an ATfE clang.
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "clang").touch(mode=0o755)
    monkeypatch.setenv("ATFE_ROOT", str(tmp_path))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = parse_spec({k: v for k, v in data.items() if k in SPEC_KEYS}, path.parent)
    campaign = config.load_campaign(path)
    assert campaign.spec() == spec and campaign.runs == spec.runs and campaign.leg_names == spec.leg_names
    # A saved spec compares equal.
    assert JudgeSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec


@pytest.mark.parametrize("key", ["evals", "cost_usd", "model", "start_patch", "start_notes", "secrets_dir",
                                 "submit_deadline_s", "max_infra_errors", "size_evals"])
def test_spec_rejects_driver_keys(key: str) -> None:
    with pytest.raises(ConfigError, match=f"^spec: unknown key '{key}'$"):
        parse_spec({**SPEC, key: 1}, Path("/cfg"))


def test_labels_name_the_file() -> None:
    bad = {**SPEC, "repeats": "x"}
    with pytest.raises(ConfigError, match="^spec.repeats: wrong type$"):
        parse_spec(bad, Path("/cfg"))
    with pytest.raises(ConfigError, match="^campaign.repeats: wrong type$"):
        config.parse_campaign({**bad, "secrets_dir": "/s"}, Path("/cfg"))


def test_saved_campaign_stays_put() -> None:
    campaign = config.parse_campaign({**SPEC, "secrets_dir": "/s"}, Path("/cfg"))
    # Key order reaches campaign.json.
    assert json.dumps(campaign.to_json()) == json.dumps({
        "name": "dw-s8", "board": "apollo330mP_evb", "op": "DepthwiseConv", "dtype": "S8", "kernels_repo": "/cfg/nn",
        "base_ref": "a" * 40, "secrets_dir": "/s", "legs": ["tcm", "mram"], "case_ids": [],
        "bench_id": "apollo330mP_evb", "evals": 12, "cost_usd": 25.0, "model": "claude-opus-5-5", "hidden_shapes": 12,
        "repeats": 3, "start_patch": None, "start_notes": "", "min_score": None, "lock_timeout_s": 600,
        "eval_timeout_s": 300, "submit_deadline_s": 540, "retries": 1, "max_infra_errors": 5})


@pytest.mark.parametrize("load", [load_spec, config.load_campaign])
@pytest.mark.parametrize("raw", [b"name: [oops", b"\xff\xfe\xfd", b"name: 2024-99-99", None])
def test_unreadable_file_names_itself(tmp_path: Path, load, raw: bytes | None) -> None:
    path = tmp_path / "file.yaml"
    if raw is not None:
        path.write_bytes(raw)
    with pytest.raises(ConfigError, match="file.yaml: "):
        load(path)


@pytest.mark.parametrize("module", [judge_spec, judge_state])
def test_spec_skips_agent_loop(module) -> None:
    code = f"import sys, {module.__name__}; print([m for m in sys.modules if 'agent_loop' in m])"
    done = subprocess.run([sys.executable, "-c", code], cwd=repo_root(), capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_judge_never_imports_agent_loop() -> None:
    sources = sorted(Path(judge_spec.__file__).parent.glob("*.py"))
    assert len(sources) > 1
    # Lazy and relative imports count too.
    assert [p.name for p in sources if "agent_loop" in p.read_text(encoding="utf-8")] == []


# --- state ------------------------------------------------------------------------------


COMMIT = "c" * 40
HIDDEN = {"dir": "/h", "seed_commitment": "ab" * 32, "cases": 4}


def _saved(root: Path, **over) -> tuple[JudgeState, JudgeSpec, dict]:
    """A finished judge state on disk."""
    state, spec = JudgeState(root), parse_spec({**SPEC, "min_score": 1.5}, Path("/cfg"))
    facts = {"base_commit": "a" * 40, "tester": {"commit": COMMIT, "root": str(repo_root())},
             "toolchains": {"gcc": {"name": "gcc", "version": "14.2.1"}}, "ready": True,
             "hidden": HIDDEN, **over}
    root.mkdir(exist_ok=True)
    state.save(spec, facts)
    return state, spec, facts


def _running(monkeypatch, commit: str | None = COMMIT, dirty: bool | None = False) -> None:
    monkeypatch.setattr(judge_state, "tester_state", lambda root: {"commit": commit, "dirty": dirty, "diff": None})


def test_state_round_trip(tmp_path: Path, monkeypatch) -> None:
    state, spec, facts = _saved(tmp_path / "st")
    assert state.load() == (spec, facts)
    data = json.loads((tmp_path / "st" / "judge.json").read_text())
    assert (data["schema"], data["schema_version"]) == ("hct.judge_state", 1)
    assert data["spec"] == spec.to_json() and data["base_commit"] == "a" * 40
    # No temp file stays behind.
    assert [p.name for p in state.root.iterdir()] == ["judge.json"]
    _running(monkeypatch)
    assert load_ready(state.root) == (state, spec, facts)


def test_paths_match_workspace(tmp_path: Path) -> None:
    state, ws = JudgeState(tmp_path), Workspace(tmp_path)
    assert (state.base, state.logs) == (ws.base, ws.logs) == (tmp_path / "base", tmp_path / "logs")
    assert state.baseline("tcm") == ws.baseline("tcm") == tmp_path / "baselines" / "tcm"
    for toolchain, suffix in (("gcc", ""), ("atfe", "-atfe")):
        assert state.size_ref_of(toolchain) == ws.size_ref_of(toolchain) == tmp_path / f"size-ref{suffix}.json"
        assert state.size_build_of(toolchain) == ws.size_build_of(toolchain) == tmp_path / f"size-ref-build{suffix}"
    assert state.tester == repo_root() and state.tester_cmd() == [
        "uv", "--directory", str(repo_root()), "run", "-q", "helia_core_tester"]


@pytest.mark.parametrize("over, commit, dirty, message", [
    ({"ready": False}, COMMIT, False, "is not done"),
    ({"ready": None}, COMMIT, False, "is not done"),
    ({"tester": {"commit": COMMIT, "root": "/other"}}, COMMIT, False, "Another tester"),
    ({"tester": None}, COMMIT, False, "Another tester"),
    ({}, "d" * 40, False, "Tester is at d{12}, not c{12}$"),
    ({"tester": {"root": str(repo_root())}}, COMMIT, False, "Tester is at"),
    ({}, COMMIT, True, "dirty or unknown"),
    ({}, COMMIT, None, "dirty or unknown"),
    ({}, None, None, "dirty or unknown"),
])
def test_load_ready_refuses(tmp_path: Path, monkeypatch, over, commit, dirty, message) -> None:
    _saved(tmp_path / "st", **over)
    _running(monkeypatch, commit, dirty)
    with pytest.raises(StateError, match=message):
        load_ready(tmp_path / "st")


HEAD = {"schema": "hct.judge_state", "schema_version": 1}


@pytest.mark.parametrize("raw, message", [
    (None, "Cannot read"),
    (b"{oops", "not valid JSON"),
    (b"\xff\xfe", "not valid JSON"),
    (b"[]", "not a judge state"),
    (b'{"schema": "hct.agent_loop"}', "not a judge state"),
    (json.dumps({**HEAD, "schema_version": 2}).encode(), "unsupported version"),
    (json.dumps(HEAD).encode(), "bad spec"),
    (json.dumps({**HEAD, "spec": None}).encode(), "bad spec"),
    (json.dumps({**HEAD, "spec": {"name": "x"}}).encode(), "bad spec"),
    (json.dumps({**HEAD, "spec": {"kernels_repo": "/nn", "evals": 3}}).encode(), "bad spec"),
])
def test_bad_state_file(tmp_path: Path, raw: bytes | None, message: str) -> None:
    if raw is not None:
        (tmp_path / "judge.json").write_bytes(raw)
    with pytest.raises(StateError, match=message):
        JudgeState(tmp_path).load()


@pytest.mark.parametrize("over", [
    {"toolchains": None}, {"toolchains": "gcc"}, {"toolchains": ["nope"]}, {"legs": [1]}, {"case_ids": {}},
    {"kernels_repo": None}, {"kernels_repo": 3}, {"name": 3}, {"repeats": "3"}, {"repeats": True}, {"repeats": None},
    {"min_score": "1"}, {"evals": 3}, {"repeats": 0}, {"legs": ["nope"]}, {"legs": []}, {"board": "nope"},
    {"op": "a b"}, {"kernels_repo": "nn"}, {"name": "Bad Name"}, {"hidden_shapes": -1},
])
def test_damaged_spec_refused(tmp_path: Path, over: dict) -> None:
    state, spec, facts = _saved(tmp_path / "st")
    data = json.loads(state.state.read_text())
    data["spec"].update(over)
    state.state.write_text(json.dumps(data))
    with pytest.raises(StateError, match="bad spec"):
        load_ready(state.root)


@pytest.mark.parametrize("over", [
    {"toolchains": "gcc"}, {"toolchains": None}, {"toolchains": {}}, {"toolchains": {"gcc": "14.2"}},
    {"base_commit": None}, {"base_commit": 3}, {"base_commit": "main"}, {"base_commit": "a" * 39},
    {"hidden": None}, {"hidden": "/h"}, {"hidden": {}}, *({"hidden": {**HIDDEN, **bad}} for bad in (
        {"dir": "h"}, {"dir": None}, {"seed_commitment": 3}, {"seed_commitment": "xyz"},
        {"cases": None}, {"cases": 0}, {"cases": True}, {"cases": "4"})),
])
def test_damaged_facts_refused(tmp_path: Path, monkeypatch, over: dict) -> None:
    _saved(tmp_path / "st", **over)
    _running(monkeypatch)
    with pytest.raises(StateError, match="bad setup facts"):
        load_ready(tmp_path / "st")


def test_ready_without_hidden(tmp_path: Path, monkeypatch) -> None:
    state, spec, facts = _saved(tmp_path / "st")
    spec = dataclasses.replace(spec, hidden_shapes=0)
    state.save(spec, {**facts, "hidden": None, "toolchains": {"gcc": None}})
    _running(monkeypatch)
    assert load_ready(state.root)[1] == spec
    # A hidden set needs hidden shapes.
    state.save(spec, facts)
    with pytest.raises(StateError, match="bad setup facts"):
        load_ready(state.root)


# --- shared setup steps -----------------------------------------------------------------


@pytest.mark.parametrize("driver", ["judge", "agent-loop"])
def test_setup_judge_fits_both(tmp_path: Path, monkeypatch, driver: str) -> None:
    data = {**SPEC, "kernels": {"repo": str(tmp_path / "nn"), "ref": "a" * 40}, "hidden_shapes": 4}
    if driver == "judge":
        paths, spec, extra = JudgeState(tmp_path / "st"), parse_spec(data, tmp_path), {"reason_prefix": "judge"}
    else:
        # The old call has no prefix.
        paths, extra = Workspace(tmp_path / "st"), {}
        spec = config.parse_campaign({**data, "secrets_dir": str(tmp_path / "s")}, tmp_path)
    # Replaced after parsing: no clang needed.
    spec = dataclasses.replace(spec, toolchains=("gcc", "atfe"))
    paths.root.mkdir()
    hidden, seed = tmp_path / "h", tmp_path / "seed"
    seed.write_text("5e" * 32)
    calls: list[tuple[list[str], str, Path, dict | None]] = []

    bookings: list[tuple[list[str], str]] = []

    def fake_run(cmd, log, cwd=None, env=None) -> None:
        if cmd[0] == "farm-agent":
            bookings.append((cmd, log.name))
            for step, step_log in booked_steps(cmd):
                fake_run(step, step_log, cwd)
            return
        calls.append((cmd, log.name, cwd, env))
        if "generate" in cmd:
            hidden.mkdir()
        if "baseline" in cmd:
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "baseline.json").write_text("{}")

    def compiler(key: str) -> dict[str, str]:
        return {"name": key, "version": "1.0"}

    monkeypatch.setattr(setup, "_run", fake_run)
    monkeypatch.delenv("HCT_BLOB_STORE", raising=False)
    monkeypatch.setattr(setup, "recorded_toolchain", lambda out: compiler("atfe" if "atfe" in out.name else "gcc"))
    monkeypatch.setattr(ToolchainSpec, "require", lambda self: None)
    monkeypatch.setattr(ToolchainSpec, "installed", lambda self: compiler(self.key))
    monkeypatch.setattr(setup, "kernel_lib", lambda build: build)
    monkeypatch.setattr(setup, "object_sizes", lambda lib: {lib.name: 1})

    facts = {"base_commit": "a" * 40}
    setup.setup_judge(paths, spec, facts, hidden, seed, lambda _: None, **extra)

    legs = ["tcm", "mram", "tcm-atfe", "mram-atfe"]
    assert [log for _, log, _, _ in calls] == [
        "hidden.log", *(f"baseline-{leg}.log" for leg in legs), "size-ref.log", "size-ref-atfe.log"]
    # Never import from the caller's folder.
    assert all(cwd == paths.tester for _, _, cwd, _ in calls)
    prefix = paths.tester_cmd()
    generate, baselines, builds = calls[0], calls[1:5], calls[5:]
    assert generate[0][:len(prefix) + 1] == [*prefix, "generate"]
    assert generate[3] == {"CMSIS_NN_ROOT": str(paths.base)}
    # One booking records every leg.
    [(booking, log)] = bookings
    assert log == "baselines.log" and booking[:-1] == [
        "farm-agent", "run", "apollo330mP_evb", "--reason", f"{driver} dw-s8 baseline", "--timeout",
        str(spec.lock_timeout_s), "--", "timeout", "86400", "sh", "-c"]
    for leg, (cmd, *_) in zip(legs, baselines):
        assert cmd[:len(prefix) + 2] == [*prefix, "candidate", "baseline"]
        assert cmd[cmd.index("--out") + 1] == str(paths.baseline(leg))
        assert cmd[cmd.index("--kernels") + 1] == str(paths.base) and cmd[-2:] == ["--hidden-set", str(hidden)]
    for cmd, *_ in builds:
        assert cmd[:len(prefix) + 2] == [*prefix, "hardware", "build"]
    assert json.loads(paths.size_ref_of("atfe").read_text()) == {"size-ref-build-atfe": 1}
    assert paths.load() == (spec, facts)
    assert facts["toolchains"] == {"gcc": compiler("gcc"), "atfe": compiler("atfe")}

    # Only the missing leg runs again.
    calls.clear()
    (paths.baseline("mram") / "baseline.json").unlink()
    setup.setup_judge(paths, spec, facts, hidden, seed, lambda _: None, **extra)
    assert [log for _, log, _, _ in calls] == ["baseline-mram.log"] and len(bookings) == 2
    # Nothing stale: no booking.
    setup.setup_judge(paths, spec, facts, hidden, seed, lambda _: None, **extra)
    assert len(calls) == 1 and len(bookings) == 2
