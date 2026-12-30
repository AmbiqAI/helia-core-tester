"""Campaign workspaces for tests of the loop."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from helia_core_tester.agent_loop import loop
from helia_core_tester.agent_loop.config import Campaign, parse_campaign
from helia_core_tester.agent_loop.workspace import Workspace
from helia_core_tester.tests.judge_helpers import SPEC_BASE, FakeBoard, _ok_check, fill_keys, make_trees

BASE = {**SPEC_BASE, "secrets_dir": "/secret/dw"}
PATHS = {"submit": Path("/w/bin/submit"), "check": Path("/w/bin/check"), "disasm": Path("/w/bin/disasm"),
         "results": Path("/w/agent-results")}
START_DIFF = b"--- base/Source/a.c\n+++ agent/Source/ConvolutionFunctions/arm_convolve_s8.c\n@@ -1 +1 @@\n-a\n+b\n"


def _campaign(**over) -> Campaign:
    return parse_campaign(fill_keys(BASE, over), Path("/cfg"))


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    w = Workspace(tmp_path / "ws")
    make_trees(w.root)
    camp = _campaign(evals=2, retries=1, max_infra_errors=3, secrets_dir=str(tmp_path / "secret"))
    w.save(camp, {"base_commit": "b" * 40, "tester_commit": "c" * 40})
    return w


def _submit(ws: Workspace, board: FakeBoard, capsys, checker=_ok_check) -> tuple[int, dict]:
    rc = loop.submit(ws, runner=board, checker=checker)
    return rc, json.loads(capsys.readouterr().out)


def _replace(ws: Workspace, **over) -> None:
    campaign, facts = ws.load()
    ws.save(dataclasses.replace(campaign, **over), facts)


def _two_toolchains(ws: Workspace) -> None:
    _replace(ws, toolchains=("gcc", "atfe"))
