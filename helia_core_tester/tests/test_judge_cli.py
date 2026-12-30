from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
import yaml

from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.toolchain import ToolchainSpec
from helia_core_tester.judge import setup
from helia_core_tester.judge import state as judge_state
from helia_core_tester.judge.spec import SPEC_KEYS, ConfigError, JudgeSpec, Leg, load_spec, parse_spec
from helia_core_tester.judge.state import JudgeState, StateError, load_ready
from helia_core_tester.tests.judge_helpers import atfe_root, booked_steps, fill_keys  # noqa: F401

EXAMPLES = sorted((repo_root() / "assets" / "campaigns").glob("*.example.yaml"))
SPEC = {"name": "dw-s8", "board": "apollo330mP_evb", "target": {"op": "DepthwiseConv", "dtype": "S8"},
        "kernels": {"repo": "nn", "ref": "a" * 40}}


def _parse(**over) -> JudgeSpec:
    return parse_spec(fill_keys(SPEC, over), Path("/cfg"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_examples_parse(path: Path, atfe_root: Path) -> None:  # noqa: F811
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = parse_spec({k: v for k, v in data.items() if k in SPEC_KEYS}, path.parent)
    # A saved spec compares equal.
    assert JudgeSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec


def test_spec_defaults() -> None:
    spec = _parse()
    # Key order reaches judge.json.
    assert json.dumps(spec.to_json()) == json.dumps({
        "name": "dw-s8", "board": "apollo330mP_evb", "op": "DepthwiseConv", "dtype": "S8", "kernels_repo": "/cfg/nn",
        "base_ref": "a" * 40, "legs": ["tcm", "mram"], "case_ids": [], "bench_id": "apollo330mP_evb",
        "hidden_shapes": 12, "repeats": 3, "min_score": None, "lock_timeout_s": 600, "eval_timeout_s": 300,
        "retries": 1, "toolchains": ["gcc"]})
    assert JudgeSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec


@pytest.mark.parametrize("over, message", [
    ({"colour": "red"}, "unknown key 'colour'"),
    ({"board": None}, "missing 'board'"),
    ({"op": None}, "target: missing 'op'"),
    ({"target": "Convolve"}, "spec.target: wrong type"),
    ({"kernels": {"repo": "nn"}}, "kernels: missing 'ref'"),
    ({"name": "Bad Name"}, "^name: "),
    ({"board": "nope"}, "^board: "),
    ({"legs": ["tcm", "tcm"]}, "^legs: unique values"),
    ({"legs": ["psram"]}, "^legs: unique values"),
    ({"legs": [{}]}, "^legs: unique values"),
    ({"board": "apollo3p_evb", "legs": ["mram"]}, "no cached MRAM"),
    ({"board": "apollo3p_evb", "legs": ["tcm", "sram"]}, "no cached MRAM"),
    ({"toolchains": ["gcc", "gcc"]}, "^toolchains: unique values"),
    ({"toolchains": ["icc"]}, "^toolchains: unique values"),
    ({"toolchains": [{}]}, "^toolchains: unique values"),
    ({"toolchains": ["atfe"]}, "^toolchains: .*ATFE_ROOT"),
    ({"op": "Conv 2d"}, "target.op: one word"),
    ({"case_ids": ["ok", "a b"]}, "target.case_ids: plain case ids"),
    ({"repeats": 0}, "repeats: must be >= 1"),
    ({"repeats": True}, "repeats: wrong type"),
    ({"eval_timeout_s": 59}, "eval_timeout_s: must be >= 60"),
    ({"op": "FullyConnected"}, "hidden_shapes: No random shapes"),
    ({"op": "TransposeConv"}, "hidden_shapes: No random shapes"),
    ({"op": "Softmax", "dtype": "S16"}, "or set 0"),
    ({"min_score": math.inf}, "min_score: must be finite"),
    ({"bench_id": "a b"}, "bench_id: one word"),
])
def test_spec_rejects(over: dict, message: str, monkeypatch) -> None:
    monkeypatch.delenv("ATFE_ROOT", raising=False)
    with pytest.raises(ConfigError, match=message):
        _parse(**over)


@pytest.mark.parametrize("op, dtype, shapes", [
    ("DepthwiseConv", "S16", 6), ("Softmax", "S8", 6), ("TransposeConv", "S16", 6), ("FullyConnected", "S8", 0)])
def test_hidden_shapes_per_op(op: str, dtype: str, shapes: int) -> None:
    spec = _parse(op=op, dtype=dtype, hidden_shapes=shapes)
    assert (spec.op, spec.dtype, spec.hidden_shapes) == (op, dtype, shapes)


def test_legs_per_toolchain(atfe_root: Path) -> None:  # noqa: F811
    assert _parse(toolchains=["gcc", "atfe"]).runs == (
        Leg("tcm", "tcm", "gcc"), Leg("mram", "mram", "gcc"), Leg("tcm-atfe", "tcm", "atfe"),
        Leg("mram-atfe", "mram", "atfe"))
    assert _parse(toolchains=["atfe"], legs=["tcm"]).leg_names == ("tcm-atfe",)


def test_default_legs_follow_the_board() -> None:
    assert _parse(legs=["tcm", "mram", "sram"]).leg_names == ("tcm", "mram", "sram")
    assert _parse(board="apollo3p_evb").leg_names == ("tcm",)


@pytest.mark.parametrize("key", ["evals", "cost_usd", "model", "start_patch", "start_notes", "secrets_dir",
                                 "submit_deadline_s", "max_infra_errors", "size_evals"])
def test_spec_rejects_driver_keys(key: str) -> None:
    with pytest.raises(ConfigError, match=f"^spec: unknown key '{key}'$"):
        parse_spec({**SPEC, key: 1}, Path("/cfg"))


def test_errors_name_the_key() -> None:
    with pytest.raises(ConfigError, match="^spec: expected a mapping$"):
        parse_spec([], Path("/cfg"))
    with pytest.raises(ConfigError, match="^spec.repeats: wrong type$"):
        _parse(repeats="x")


@pytest.mark.parametrize("raw", [b"name: [oops", b"\xff\xfe\xfd", b"name: 2024-99-99", None])
def test_unreadable_file_names_itself(tmp_path: Path, raw: bytes | None) -> None:
    path = tmp_path / "file.yaml"
    if raw is not None:
        path.write_bytes(raw)
    with pytest.raises(ConfigError, match="file.yaml: "):
        load_spec(path)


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


def test_state_paths(tmp_path: Path) -> None:
    state = JudgeState(tmp_path)
    assert (state.base, state.logs) == (tmp_path / "base", tmp_path / "logs")
    assert state.baseline("tcm") == tmp_path / "baselines" / "tcm"
    for toolchain, suffix in (("gcc", ""), ("atfe", "-atfe")):
        assert state.size_ref_of(toolchain) == tmp_path / f"size-ref{suffix}.json"
        assert state.size_build_of(toolchain) == tmp_path / f"size-ref-build{suffix}"
    assert state.tester == repo_root() and state.tester_cmd() == [
        "uv", "--directory", str(repo_root()), "run", "-q", "helia_core_tester"]


def test_clean_commit_names_the_tester(monkeypatch) -> None:
    _running(monkeypatch, dirty=True)
    with pytest.raises(StateError, match=r"^Tester /t is dirty or unknown; commit it\.$"):
        judge_state.clean_commit(Path("/t"))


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
    (b'{"schema": "hct.other"}', "not a judge state"),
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


def test_setup_judge_steps(tmp_path: Path, monkeypatch) -> None:
    data = {**SPEC, "kernels": {"repo": str(tmp_path / "nn"), "ref": "a" * 40}, "hidden_shapes": 4}
    paths, spec, extra = JudgeState(tmp_path / "st"), parse_spec(data, tmp_path), {"reason_prefix": "judge"}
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
        "farm-agent", "run", "apollo330mP_evb", "--reason", "judge dw-s8 baseline", "--timeout",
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
