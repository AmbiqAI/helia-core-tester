"""Setup steps: trees, hidden set, baselines, sizes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from helia_core_tester.judge import setup
from helia_core_tester.judge.spec import ConfigError, JudgeSpec, Leg
from helia_core_tester.judge.state import JudgeState
from helia_core_tester.tests.judge_helpers import JudgeFolder, atfe_root, booked_steps, make_spec, ws  # noqa: F401
from helia_core_tester.tests.test_harness_lock import _git as git, _repo


def test_shallow_tree_rebuilds_partial(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "nn", {"Source/a.c": "int a;\n"})
    sha = git(repo, "rev-parse", "HEAD").strip()
    dest = tmp_path / "agent"
    dest.mkdir()
    (dest / "junk").write_text("half done")
    setup.shallow_tree(repo, sha, dest)
    assert setup.tree_at(dest, sha) and not (dest / "junk").exists()
    (dest / "Source" / "a.c").write_text("edited\n")
    assert not setup.tree_at(dest, sha)


def test_hidden_set_targets_spec_op(tmp_path: Path, monkeypatch) -> None:
    spec = make_spec(op="DepthwiseConv")
    ws = JudgeState(tmp_path / "ws")
    hidden, seed = tmp_path / "h", tmp_path / "seed"
    # The shortest seed allowed.
    seed.write_text("5e" * 8)
    calls = []
    monkeypatch.setattr(setup, "resolve_board", lambda _: type("B", (), {"cpu": "cortex-m55"}))

    def fake_run(cmd, log, env=None, **_):
        calls.append((cmd, env))
        hidden.mkdir(parents=True)

    monkeypatch.setattr(setup, "_run", fake_run)
    setup.make_hidden(ws, spec, hidden, seed)
    cmd, env = calls[0]
    assert cmd[cmd.index("--op") + 1] == "DepthwiseConv" and cmd[cmd.index("--dtype") + 1] == "S8"
    # The symbol probe reads the base tree.
    assert env == {"CMSIS_NN_ROOT": str(ws.base)}
    assert cmd[cmd.index("--hidden-dir") + 1] == str(hidden)
    # The seed travels by path only.
    assert cmd[cmd.index("--hidden-seed-file") + 1] == str(seed) and "5e" * 8 not in " ".join(cmd)
    assert (hidden / "done").is_file() and hidden.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("text", [None, b"", b"x" * 15 + b"\n", b"\xff" * 64])
def test_hidden_set_needs_seed(tmp_path: Path, monkeypatch, text: bytes | None) -> None:
    ws, hidden, seed = JudgeState(tmp_path / "ws"), tmp_path / "h", tmp_path / "seed"
    if text is not None:
        seed.write_bytes(text)
    hidden.mkdir()
    (hidden / "partial").write_text("")
    calls = []
    monkeypatch.setattr(setup, "_run", lambda *a, **k: calls.append(a))
    with pytest.raises(setup.InitError, match="Seed file missing or short"):
        setup.make_hidden(ws, make_spec(), hidden, seed)
    # Refused before the wipe.
    assert not calls and (hidden / "partial").is_file()
    # A finished set needs no seed.
    (hidden / "done").write_text("")
    setup.make_hidden(ws, make_spec(), hidden, seed)
    assert not calls


@pytest.mark.parametrize("hidden, seed", [("ws", "seed"), ("ws/tester", "seed"), (".", "seed"), ("nn/src", "seed"),
                                          ("h", "h/seed"), ("link/tester", "seed"), ("h", "h/linked")])
@pytest.mark.parametrize("root", ["ws", "link"])
def test_hidden_wipe_is_guarded(tmp_path: Path, monkeypatch, root: str, hidden: str, seed: str) -> None:
    ws, spec = JudgeState(tmp_path / root), make_spec(kernels={"repo": str(tmp_path / "nn"), "ref": "v7.40.0"})
    (tmp_path / "ws").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "ws")
    folder, seed_file = tmp_path / hidden, tmp_path / seed
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "keep").write_text("")
    if seed == "h/linked":
        seed_file.symlink_to(tmp_path / "real")
    seed_file.write_text("5e" * 32)
    calls = []
    monkeypatch.setattr(setup, "_run", lambda *a, **k: calls.append(a))
    with pytest.raises(ConfigError, match="must sit outside"):
        setup.make_hidden(ws, spec, folder, seed_file)
    assert not calls and (folder / "keep").is_file() and seed_file.is_file()


@pytest.mark.parametrize("shapes", [0, 4])
def test_hidden_flag_follows_shapes(tmp_path: Path, monkeypatch, shapes: int) -> None:
    ws, spec = JudgeState(tmp_path / "ws"), make_spec(hidden_shapes=shapes)
    sets, cmds, facts, lines = [], [], {}, []
    monkeypatch.setattr(setup, "make_hidden", lambda ws, spec, hidden, seed: sets.append((hidden, seed)))
    monkeypatch.setattr(setup, "make_size_ref", lambda *args: None)
    monkeypatch.setattr(setup, "recorded_toolchain", lambda out: None)
    monkeypatch.setattr(setup, "_run", lambda cmd, log, cwd=None: cmds.append(cmd))
    ws.root.mkdir()
    paths = (tmp_path / "h", tmp_path / "elsewhere") if shapes else (None, None)
    setup.setup_judge(ws, spec, facts, *paths, lines.append)
    assert sets == ([paths] if shapes else []) and len(cmds) == 1
    steps = [cmd for cmd, _ in booked_steps(cmds[0])]
    assert len(steps) == len(spec.runs)
    for cmd in steps:
        assert cmd[-2:] == ["--hidden-set", str(paths[0])] if shapes else "--hidden-set" not in cmd
    # The compiler facts are saved.
    assert facts == {"toolchains": {"gcc": None}} and ws.load() == (spec, facts)
    assert lines[-1] == "Building the gcc size reference..."


@pytest.mark.parametrize("shapes", [0, 4])
def test_hidden_folder_must_match_shapes(tmp_path: Path, monkeypatch, shapes: int) -> None:
    ws, hidden = JudgeState(tmp_path / "ws"), None if shapes else tmp_path / "h"
    monkeypatch.setattr(setup, "_run", lambda *args, **options: pytest.fail("no step may run"))
    with pytest.raises(setup.InitError, match="must match hidden_shapes"):
        setup.setup_judge(ws, make_spec(hidden_shapes=shapes), {}, hidden, None, print)


def test_baselines_take_the_spec_cases(ws: JudgeFolder) -> None:
    spec = make_spec(case_ids=["c1", "c2"])
    cmd = setup.baseline_command(ws, spec, spec.runs[0], None)
    assert cmd[-4:] == ["--case-id", "c1", "--case-id", "c2"]


def test_size_ref_per_toolchain(ws: JudgeFolder, atfe_root: Path, monkeypatch) -> None:
    spec = make_spec(toolchains=["gcc", "atfe"])
    cmds = []
    monkeypatch.setattr(setup, "_run", lambda cmd, log, cwd=None: cmds.append((cmd, log)))
    monkeypatch.setattr(setup, "kernel_lib", lambda build: build)
    monkeypatch.setattr(setup, "object_sizes", lambda lib: {lib.name: 1})
    for toolchain in spec.toolchains:
        setup.make_size_ref(ws, spec, toolchain)
    # gcc gets no flag: older testers lack it.
    assert ["--toolchain" in c for c, _ in cmds] == [False, True] and cmds[1][0][-3] == "atfe"
    assert [Path(c[c.index("--build-dir") + 1]).name for c, _ in cmds] == ["size-ref-build", "size-ref-build-atfe"]
    assert [log.name for _, log in cmds] == ["size-ref.log", "size-ref-atfe.log"]
    assert json.loads(ws.size_ref_of("atfe").read_text()) == {"size-ref-build-atfe": 1}
    assert json.loads(ws.size_ref_of("gcc").read_text()) == {"size-ref-build": 1}


def test_baseline_rerecords_on_new_compiler(ws: JudgeFolder, atfe_root: Path, monkeypatch) -> None:
    out = ws.baseline("tcm-atfe")
    bundle = out / "bundles" / "s1"
    bundle.mkdir(parents=True)
    (out / "baseline.json").write_text("{}")
    manifest: dict = {"build": {}}
    monkeypatch.setattr(setup, "read_baseline", lambda path: {"sessions": ["s1"]})
    leg, spec = Leg("tcm-atfe", "tcm", "atfe"), make_spec(toolchains=["gcc", "atfe"])
    monkeypatch.setattr(JudgeSpec, "runs", (leg,))
    for version, stale in ((None, False), ("21.0.0", True), ("22.1.0", False)):
        manifest["build"]["toolchain"] = version and {"name": "atfe", "version": version}
        (bundle / "session_manifest.json").write_text(json.dumps(manifest))
        assert setup.baseline_stale(out, leg) == stale
    ws.size_ref_of("atfe").write_text("{}")
    cmds, lines = [], []
    monkeypatch.setattr(setup, "_run", lambda cmd, log, cwd=None: cmds.append(cmd))
    setup.make_baselines(ws, spec, None, lines.append)
    # Nothing stale: no booking, nothing said.
    assert not cmds and not lines
    manifest["build"]["toolchain"]["version"] = "21.0.0"
    (bundle / "session_manifest.json").write_text(json.dumps(manifest))
    setup.make_baselines(ws, spec, None, lines.append)
    [(cmd, _)] = booked_steps(cmds[0])
    assert cmd[cmd.index("--toolchain") + 1] == "atfe" and cmd[cmd.index("--placement") + 1] == "tcm"
    assert "re-recording" in lines[0] and not bundle.exists() and not ws.size_ref_of("atfe").exists()
