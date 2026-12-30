"""Fakes and rows shared by judge tests."""

from __future__ import annotations

import dataclasses
import json
import shlex
import subprocess
import time
from pathlib import Path

import pytest

from helia_core_tester.judge import run as judge
from helia_core_tester.judge.spec import JudgeSpec, parse_spec
from helia_core_tester.judge.state import JudgeState

SPEC_BASE = {
    "name": "dw-s8", "board": "apollo330mP_evb", "target": {"op": "DepthwiseConv", "dtype": "S8"},
    "kernels": {"repo": "nn", "ref": "v7.40.0"},
}
DW_ROWS = [
    {"case_id": "dw1", "timed_symbol": "arm_depthwise_conv_wrapper_s8", "inner_symbol": "arm_depthwise_conv_s8_opt",
     "cycles_per_mac": "3.5", "hidden": "false"},
    {"case_id": "dw2", "timed_symbol": "arm_depthwise_conv_wrapper_s8", "inner_symbol": "arm_depthwise_conv_s8_opt",
     "cycles_per_mac": "2.5", "hidden": "false"},
    {"case_id": "dw3", "timed_symbol": "arm_depthwise_conv_s8_opt_3x3", "inner_symbol": "", "cycles_per_mac": "2.1",
     "hidden": "false"},
    {"case_id": "h0123", "timed_symbol": "arm_depthwise_conv_wrapper_s8", "inner_symbol": "secret_route",
     "cycles_per_mac": "9.9", "hidden": "true"},
]
CONV_ROWS = [
    {"case_id": "c1", "timed_symbol": "arm_convolve_wrapper_s8", "inner_symbol": "arm_convolve_1x1_s8_fast",
     "cycles_per_mac": "0.6", "hidden": "false"},
    {"case_id": "c2", "timed_symbol": "arm_convolve_wrapper_s8", "inner_symbol": "arm_convolve_s8",
     "cycles_per_mac": "0.9", "hidden": "false"},
]
TC_ROWS = [{"case_id": "a", "timed_symbol": "arm_transpose_conv_s16", "inner_symbol": "", "cycles_per_mac": "9.0"}]
SOFTMAX_ROWS = [{"case_id": "a", "timed_symbol": "arm_softmax_s8", "inner_symbol": "", "cycles_per_mac": "",
                 "cycles_per_op": "780.0"}]
CRASH = {"verdict": "error", "stage": "run", "reason": "hardware run exited 5"}
HANG = subprocess.CompletedProcess([], judge.TIMED_OUT, stdout="")


def fill_keys(base: dict, over: dict) -> dict:
    """A copy of base with keys replaced."""
    data = json.loads(json.dumps(base))
    for key, value in over.items():
        if key in ("op", "dtype", "case_ids"):
            data["target"][key] = value
        else:
            data[key] = value
    return data


def make_spec(**over) -> JudgeSpec:
    return parse_spec(fill_keys(SPEC_BASE, over), Path("/cfg"))


class JudgeFolder(JudgeState):
    """A judge state with candidate folders."""

    @property
    def agent(self) -> Path:
        return self.root / "agent"

    @property
    def check_dir(self) -> Path:
        return self.root / "check"

    @property
    def submit_dir(self) -> Path:
        return self.root / "submit"


def make_trees(root: Path) -> None:
    """Base, candidate and staged kernel trees."""
    for tree in ("base", "agent", "submit/tree"):
        (root / tree / "Source").mkdir(parents=True)
        (root / tree / "Source" / "a.c").write_text("int a;\n")
    # The fake check skips staging.
    (root / "submit" / "tree" / "Source" / "a.c").write_text("int a = 1;\n")


@pytest.fixture
def ws(tmp_path: Path) -> JudgeFolder:
    w = JudgeFolder(tmp_path / "ws")
    make_trees(w.root)
    w.save(make_spec(retries=1), {"base_commit": "b" * 40})
    return w


@pytest.fixture
def atfe_root(tmp_path: Path, monkeypatch) -> Path:
    """A fake ATFE_ROOT with bin/clang."""
    clang = tmp_path / "atfe" / "bin" / "clang"
    clang.parent.mkdir(parents=True)
    clang.write_text("#!/bin/sh\necho 22.1.0\n")
    clang.chmod(0o755)
    monkeypatch.setenv("ATFE_ROOT", str(clang.parent.parent))
    return clang.parent.parent


def _case(cid: str, touched, cycles: int, speedup: float) -> dict:
    return {"case_id": cid, "touched": touched, "baseline_cycles": int(cycles * speedup), "candidate_cycles": cycles,
            "speedup": speedup, "band_pct": 1.0, "cycles_per_mac_candidate": 1.5}


def _leg(verdict: str, stage: str = "score") -> dict:
    return {"verdict": verdict, "stage": stage, "score": 0.01, "cases": [_case("c1", True, 90, 1.1)],
            "families": {"depthwise": {"geomean_speedup": 1.1}}}


class FakeBoard:
    """Answers each leg call from a script."""

    def __init__(self, outputs: list) -> None:
        self.outputs, self.calls = list(outputs), []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        out = self.outputs.pop(0)
        text = out if isinstance(out, str) else json.dumps(out)
        return subprocess.CompletedProcess(cmd, 0 if out else 1, stdout=text)


class HangBoard(FakeBoard):
    """Hands finished processes straight back."""

    def __call__(self, cmd, **kwargs):
        if isinstance(self.outputs[0], subprocess.CompletedProcess):
            return self.outputs.pop(0)
        return super().__call__(cmd, **kwargs)


def _ok_check(ws, spec, base, candidate, area, deadline=None):
    return True, {"check": {"ok": True}, "build": "ok", "code_size": {"delta_bytes": 64}}


def _keyed_check(ws, spec, base, candidate, area, deadline=None):
    return True, {"check": {"ok": True}, "build": {"gcc": "ok", "atfe": "ok"},
                  "code_size": {"gcc": {"delta_bytes": 64}, "atfe": {"delta_bytes": 48}}}


def _judge(ws, out: Path, board: FakeBoard, checker=_ok_check) -> judge.Judged:
    spec, facts = ws.load()
    out.mkdir()
    return judge.judge_tree(ws, spec, facts, ws.agent, ws.submit_dir, "x1", out, time.monotonic() + 500, board, checker)


def replace_spec(ws: JudgeState, **over) -> None:
    """Save the state with spec fields changed."""
    spec, facts = ws.load()
    ws.save(dataclasses.replace(spec, **over), facts)


def legs_run(board: FakeBoard) -> list[str]:
    """Each leg call's baseline name."""
    return [Path(cmd[cmd.index("--baseline") + 1]).name for cmd in board.calls]


def booked_steps(cmd: list[str]) -> list[tuple[list[str], Path]]:
    """Each command one booking runs, and its log."""
    assert cmd[0] == "farm-agent" and cmd[-5:-1] == ["timeout", "86400", "sh", "-c"]
    trap, _, script = cmd[-1].partition("; ")
    assert trap == "trap 'exit 143' TERM HUP INT" and "farm-agent" not in script
    steps = [shlex.split(step) for step in script.split(" && ")]
    assert all(words[-3] == ">" and words[-1] == "2>&1" for words in steps)
    return [(words[:-3], Path(words[-2])) for words in steps]
