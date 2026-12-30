from __future__ import annotations

import inspect
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from helia_core_tester.agent_loop import agent, ledger, loop
from helia_core_tester.agent_loop.config import Campaign, ConfigError, from_json, parse_campaign
from helia_core_tester.agent_loop.patch import apply_patch, clean_patch
from helia_core_tester.agent_loop.prompt import render_prompt
from helia_core_tester.agent_loop.workspace import Workspace, claim_secrets
from helia_core_tester.judge import run as judge
from helia_core_tester.judge.legs import CASE_COLUMNS, leg_view
from helia_core_tester.tests.judge_helpers import (  # noqa: F401
    CONV_ROWS, DW_ROWS, SOFTMAX_ROWS, TC_ROWS, FakeBoard, _case, _judge, _keyed_check, _leg, _ok_check, atfe_root,
    booked_steps,
)
from helia_core_tester.tests.loop_helpers import (  # noqa: F401
    BASE, PATHS, START_DIFF, _campaign, _replace, _submit, _two_toolchains, ws,
)


# --- config -----------------------------------------------------------------------------


def test_config_defaults_and_paths() -> None:
    c = _campaign()
    assert c.legs == ("tcm", "mram") and c.evals == 12 and c.repeats == 3 and c.hidden_shapes == 12
    assert c.kernels_repo == Path("/cfg/nn") and c.secrets_dir == Path("/secret/dw")
    assert c.bench_id == "apollo330mP_evb"
    assert from_json(json.loads(json.dumps(c.to_json()))) == c


@pytest.mark.parametrize("over, message", [
    ({"colour": "red"}, "unknown key"),
    ({"name": "Bad Name"}, "name"),
    ({"board": "nope"}, "board"),
    ({"legs": ["tcm", "tcm"]}, "legs"),
    ({"legs": ["psram"]}, "legs"),
    ({"legs": [{}]}, "legs"),
    ({"submit_deadline_s": 600}, "at most 570"),
    ({"board": "apollo3p_evb", "legs": ["mram"]}, "no cached MRAM"),
    ({"evals": 0}, "evals"),
    ({"evals": True}, "wrong type"),
    ({"cost_usd": -1}, "cost_usd"),
    ({"op": "FullyConnected"}, "hidden_shapes: No random shapes"),
    ({"op": "Softmax", "dtype": "S16"}, "or set 0"),
    ({"op": "Conv 2d"}, "one word"),
    ({"case_ids": ["ok", "a b"]}, "case_ids"),
    ({"size_evals": -1}, "size_evals: must be >= 0"),
    ({"size_evals": 12}, "size_evals: must be < evals"),
    ({"evals": 3, "size_evals": 3}, "size_evals: must be < evals"),
    ({"size_evals": True}, "wrong type"),
])
def test_config_rejects(over, message) -> None:
    with pytest.raises(ConfigError, match=message):
        _campaign(**over)


@pytest.mark.parametrize("over, budget", [
    ({}, 4), ({"evals": 6}, 2), ({"evals": 2}, 1), ({"evals": 1}, 0), ({"size_evals": 0}, 0),
    ({"evals": 3, "size_evals": 2}, 2),
])
def test_size_evals_budget(over, budget) -> None:
    c = _campaign(**over)
    assert c.size_budget == budget
    assert ("size_evals" in c.to_json()) == ("size_evals" in over)
    assert from_json(json.loads(json.dumps(c.to_json()))) == c


def test_saved_campaign_without_size_evals() -> None:
    saved = _campaign(evals=9).to_json()
    assert "size_evals" not in saved
    c = from_json(saved)
    assert c.size_evals is None and c.size_budget == 3 and c.to_json() == saved


def test_config_missing_key() -> None:
    data = {k: v for k, v in BASE.items() if k != "secrets_dir"}
    with pytest.raises(ConfigError, match="secrets_dir"):
        parse_campaign(data, Path("/cfg"))


def test_config_softmax_s8_hidden() -> None:
    c = _campaign(op="Softmax", hidden_shapes=6)
    assert (c.op, c.dtype, c.hidden_shapes) == ("Softmax", "S8", 6)


def test_config_dw_s16_hidden() -> None:
    c = _campaign(dtype="S16", hidden_shapes=6)
    assert (c.op, c.dtype, c.hidden_shapes) == ("DepthwiseConv", "S16", 6)


def test_config_tc16_hidden() -> None:
    c = _campaign(op="TransposeConv", dtype="S16", hidden_shapes=6, legs=["tcm"])
    assert (c.op, c.dtype, c.hidden_shapes, c.legs) == ("TransposeConv", "S16", 6, ("tcm",))
    with pytest.raises(ConfigError, match="hidden_shapes: No random shapes"):
        _campaign(op="TransposeConv", dtype="S8", hidden_shapes=6)


def test_config_fc_without_hidden() -> None:
    c = _campaign(op="FullyConnected", hidden_shapes=0, legs=["tcm"])
    assert c.op == "FullyConnected" and c.legs == ("tcm",)


# --- ledger -----------------------------------------------------------------------------


def test_ledger_counter_ignores_rows(tmp_path: Path) -> None:
    led = ledger.Ledger(tmp_path / "ledger")
    assert [led.next_id(), led.next_id()] == ["001", "002"]
    led.append({"eval": "002", "charged": False, "infra": True})
    led.append({"eval": "003", "charged": True, "infra": False})
    assert led.next_id() == "003" and led.charged() == 1 and led.infra_streak() == 0
    led.append({"eval": "004", "charged": False, "infra": True})
    led.append({"eval": "005", "charged": False, "infra": True})
    assert led.infra_streak() == 2


def test_ledger_keeps_tolerance_fraction() -> None:
    case = {**_case("t1", True, 100, 1.1), "tolerance_fraction": 0.42}
    verdict = {"verdict": "pass", "stage": "score", "score": 0.1, "cases": [case], "tolerance_fraction": 0.42}
    view = leg_view(verdict, hints=False)
    assert view["tolerance_fraction"] == 0.42
    assert dict(zip(CASE_COLUMNS, view["cases"][0]))["tolerance_fraction"] == 0.42
    row = ledger.ledger_row("001", "pass", {"tcm": verdict}, charged=True, infra=False, size={}, diff=b"", attempts={})
    assert row["legs"]["tcm"]["tolerance_fraction"] == 0.42


# --- submit -----------------------------------------------------------------------------


def test_submit_command_and_diff(ws, capsys, monkeypatch) -> None:
    monkeypatch.delenv("HCT_BLOB_STORE", raising=False)
    board = FakeBoard([_leg("fail")])
    assert loop.submit(ws, runner=board, checker=_ok_check) == 1
    call = board.calls[0]
    assert re.fullmatch(r"2[34]\d", call[6])
    assert [*call[:6], *call[7:]] == [
        "farm-agent", "run", "apollo330mP_evb", "--reason", "agent-loop dw-s8 001 tcm", "--timeout", "--", "timeout",
        "300", "uv", "--directory", str(ws.tester), "run", "-q", "helia_core_tester", "candidate", "eval", "--kernels",
        str(ws.submit_dir / "tree"), "--baseline", str(ws.baseline("tcm"))]
    diff = re.sub(rb"\t.*", b"", (ws.ledger / "001.diff").read_bytes())
    assert diff == (b"diff -ruN base/Source/a.c submit/tree/Source/a.c\n--- base/Source/a.c\n+++ submit/tree/Source/a.c\n"
                    b"@@ -1 +1 @@\n-int a;\n+int a = 1;\n")


def test_submit_carries_the_store_switch(ws: Workspace, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    # farm-agent run scrubs the environment.
    monkeypatch.setenv("HCT_BLOB_STORE", "0")
    board = FakeBoard([_leg("pass"), _leg("pass")])
    _submit(ws, board, capsys)
    assert all(c[c.index("--") + 1 : c.index("--") + 3] == ["env", "HCT_BLOB_STORE=0"] for c in board.calls)


def test_submit_pass_charges_and_records(ws: Workspace, capsys) -> None:
    board = FakeBoard([_leg("pass"), _leg("pass")])
    rc, view = _submit(ws, board, capsys)
    assert rc == 0 and view["verdict"] == "pass" and view["evals_left"] == 1
    assert [Path(c[c.index("--baseline") + 1]).name for c in board.calls] == ["tcm", "mram"]
    assert {c[c.index("--kernels") + 1] for c in board.calls} == {str(ws.submit_dir / "tree")}
    assert "hints" in view["legs"]["tcm"] and "hints" not in view["legs"]["mram"]
    row = ledger.Ledger(ws.ledger).rows()[0]
    assert row["eval"] == "001" and row["charged"] and row["size_delta"] == 64
    assert b"int a = 1;" in (ws.ledger / "001.diff").read_bytes()
    assert json.loads((ws.results / "001.json").read_text()) == view


def test_submit_skips_mram_when_unscored(ws: Workspace, capsys) -> None:
    board = FakeBoard([{"verdict": "rejected", "stage": "objects", "findings": [{"rule": "x"}]}])
    rc, view = _submit(ws, board, capsys)
    assert rc == 3 and view["verdict"] == "rejected"
    assert view["legs"]["mram"] == {"verdict": "skipped", "reason": "tcm was rejected"}
    assert len(board.calls) == 1 and ledger.Ledger(ws.ledger).charged() == 1


@pytest.mark.parametrize("first, rc", [("fail", 1), ("no_gain", 4), ("not_comparable", 3)])
def test_submit_skips_mram_unless_tcm_passes(ws: Workspace, capsys, first: str, rc: int) -> None:
    board = FakeBoard([_leg(first)])
    code, view = _submit(ws, board, capsys)
    assert code == rc and view["verdict"] == first and len(board.calls) == 1
    assert view["legs"]["mram"]["verdict"] == "skipped" and view["exit_code"] == rc
    row = ledger.Ledger(ws.ledger).rows()[0]
    assert row["verdict"] == first and row["charged"] and row["attempts"] == {"tcm": 1}
    assert row["legs"]["mram"]["verdict"] == "skipped" and view["evals_left"] == 1
    assert agent.status(ws, tail=0)["rows"][0]["verdict"] == first


def test_submit_infra_is_free_and_retried(ws: Workspace, capsys, monkeypatch) -> None:
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
    board = FakeBoard([_leg("pass"), "", ""])
    rc, view = _submit(ws, board, capsys)
    assert rc == 5 and view["verdict"] == "error" and "not charged" in view["note"]
    # No free scores from the tcm leg.
    assert view["evals_left"] == 2 and len(board.calls) == 3 and view["legs"] == {}
    row = ledger.Ledger(ws.ledger).rows()[0]
    assert row["infra"] and not row["charged"] and row["attempts"] == {"tcm": 1, "mram": 2}
    # Retry succeeds: one call more, charged.
    board = FakeBoard(["", _leg("pass"), _leg("no_gain")])
    rc, view = _submit(ws, board, capsys)
    assert rc == 4 and view["verdict"] == "no_gain" and view["evals_left"] == 1
    assert ledger.Ledger(ws.ledger).rows()[-1]["eval"] == "002"


def test_submit_candidate_errors_are_charged(ws: Workspace, capsys, monkeypatch) -> None:
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
    crash = {"verdict": "error", "stage": "run", "reason": "hardware run exited 5"}
    board = FakeBoard([crash, crash])
    rc, view = _submit(ws, board, capsys)
    assert rc == 5 and view["evals_left"] == 1 and "faults or hangs" in view["note"] and len(board.calls) == 2
    hang = subprocess.CompletedProcess([], judge.TIMED_OUT, stdout="")
    rc, view = loop.submit(ws, runner=lambda cmd, **kw: hang, checker=_ok_check), json.loads(capsys.readouterr().out)
    assert view["evals_left"] == 0 and "timed out" in view["legs"]["tcm"]["reason"]


def test_charged_error_survives_busy_retry(ws: Workspace, capsys, monkeypatch) -> None:
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
    crash = {"verdict": "error", "stage": "run", "reason": "hardware run exited 5"}
    board = FakeBoard([crash, ""])
    rc, view = _submit(ws, board, capsys)
    assert rc == 5 and view["evals_left"] == 1 and view["legs"]["tcm"]["reason"] == "hardware run exited 5"
    assert ledger.Ledger(ws.ledger).rows()[0]["charged"]


def test_submit_respects_deadline(ws: Workspace, capsys, monkeypatch) -> None:
    campaign, facts = ws.load()
    ws.save(Campaign(**{**campaign.__dict__, "submit_deadline_s": 120, "eval_timeout_s": 300}), facts)
    board = FakeBoard([_leg("pass"), _leg("pass")])
    _submit(ws, board, capsys)
    call = board.calls[0]
    lock_s, eval_s = int(call[call.index("--timeout") + 1]), int(call[call.index("timeout") + 1])
    assert eval_s <= 110 and lock_s + eval_s <= 120


def test_submit_precheck_is_free(ws: Workspace, capsys) -> None:
    def bad(ws, campaign, base, candidate, area, deadline=None):
        return False, {"check": {"ok": True}, "build": {"ok": False, "errors": ["a.c:1: error: x"]}}

    board = FakeBoard([])
    rc, view = _submit(ws, board, capsys, checker=bad)
    assert rc == 3 and view["verdict"] == "rejected" and view["evals_left"] == 2 and not board.calls
    assert view["build"]["errors"] == ["a.c:1: error: x"]


def test_submit_budget_spent(ws: Workspace, capsys) -> None:
    for _ in range(2):
        _submit(ws, FakeBoard([_leg("fail"), _leg("fail")]), capsys)
    board = FakeBoard([])
    rc, view = _submit(ws, board, capsys)
    assert rc == ledger.EXIT_BUDGET and view == {"verdict": "budget_spent", "exit_code": 6, "evals_left": 0}
    assert not board.calls and len(ledger.Ledger(ws.ledger).rows()) == 2


def test_submit_lock_busy_is_free(ws: Workspace, capsys, monkeypatch) -> None:
    import fcntl

    monkeypatch.setattr(judge, "MIN_EVAL_S", 120)
    campaign, facts = ws.load()
    ws.save(Campaign(**{**campaign.__dict__, "submit_deadline_s": 121}), facts)
    with (ws.root / ".submit.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        board = FakeBoard([])
        rc, view = _submit(ws, board, capsys)
    assert rc == 5 and "not charged" in view["note"] and view["evals_left"] == 2 and not board.calls
    row = ledger.Ledger(ws.ledger).rows()[-1]
    assert row["infra"] and not row["charged"] and row["eval"] is None


def test_submit_stops_after_infra_streak(ws: Workspace, capsys) -> None:
    led = ledger.Ledger(ws.ledger)
    for n in range(3):
        led.append({"eval": f"x{n}", "charged": False, "infra": True})
    rc, view = _submit(ws, FakeBoard([]), capsys)
    assert rc == 5 and "Stop" in view["note"]


@pytest.mark.parametrize("outputs, overall, infra, files", [
    ([_leg("pass"), _leg("no_gain")], "no_gain", False, ["mram.1.json", "mram.err", "tcm.1.json", "tcm.err"]),
    ([_leg("fail")], "fail", False, ["tcm.1.json", "tcm.err"]),
    # Raw legs stay after infra failures.
    ([_leg("pass"), "", ""], "error", True,
     ["mram.1.json", "mram.2.json", "mram.err", "tcm.1.json", "tcm.err"]),
])
def test_judge_tree_matches_submit(ws: Workspace, tmp_path: Path, capsys, monkeypatch, outputs, overall, infra,
                                   files) -> None:
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
    out, board = tmp_path / "out", FakeBoard(outputs)
    judged = _judge(ws, out, board)
    assert (judged.ok, judged.overall, judged.infra) == (True, overall, infra)
    assert judged.legs["tcm"] == outputs[0] and list(judged.legs) == ["tcm", "mram"]
    assert judged.size == {"delta_bytes": 64} and b"int a = 1;" in judged.diff
    assert sorted(p.name for p in out.iterdir()) == sorted(["x1.diff", *(f"x1.{name}" for name in files)])
    assert (out / "x1.diff").read_bytes() == judged.diff
    reasons = [c[c.index("--reason") + 1] for c in board.calls]
    assert reasons[0] == "agent-loop dw-s8 x1 tcm"
    # No bookkeeping, and nothing printed.
    assert not ws.ledger.exists() and not ws.results.exists() and capsys.readouterr().out == ""
    _submit(ws, FakeBoard(outputs), capsys)
    row = ledger.Ledger(ws.ledger).rows()[0]
    assert (row["verdict"], row["infra"], row["attempts"]) == (judged.overall, judged.infra, judged.attempts)
    same = ledger.ledger_row("001", judged.overall, judged.legs, charged=not infra, infra=infra, size=judged.size,
                             diff=judged.diff, attempts=judged.attempts, runs=ws.load()[0].runs)
    assert {**row, "time": ""} == {**same, "time": ""}


@pytest.mark.parametrize("ok, checked, code, text", [
    (True, {"check": {"ok": True}, "build": "ok", "code_size": {"delta_bytes": 64}}, 0,
     '{\n "result": "ok",\n "evals_used": 0,\n "check": {\n  "ok": true\n },\n "build": "ok",\n'
     ' "code_size": {\n  "delta_bytes": 64\n }\n}\n'),
    (False, {"check": {"ok": False}, "build": "skipped: check failed"}, 1,
     '{\n "result": "not_ok",\n "evals_used": 0,\n "check": {\n  "ok": false\n },\n'
     ' "build": "skipped: check failed"\n}\n'),
])
def test_check_prints_exact_text(ws: Workspace, monkeypatch, ok, checked, code, text) -> None:
    from typer.testing import CliRunner

    from helia_core_tester.cli import app

    campaign, facts = ws.load()
    ws.save(campaign, {**facts, "ready": True})
    monkeypatch.setattr(judge, "run_check", lambda *args: (ok, checked))
    result = CliRunner().invoke(app, ["agent-loop", "check", "-w", str(ws.root)])
    assert (result.exit_code, result.output) == (code, text)


# --- patches ----------------------------------------------------------------------------


def _patch_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "tree"
    (tree / "Source" / "Conv").mkdir(parents=True)
    (tree / "Source" / "Conv" / "a.c").write_text("one\ntwo\n")
    return tree


@pytest.mark.parametrize("old, new", [
    ("/home/u/proof/base", "/home/u/proof/agent"),
    ("base", "agent"),
])
def test_apply_patch_any_prefix(tmp_path: Path, old: str, new: str) -> None:
    tree = _patch_tree(tmp_path)
    diff = (f"diff -ruN {old}/Source/Conv/a.c {new}/Source/Conv/a.c\n"
            f"--- {old}/Source/Conv/a.c\t2026-10-07 16:44:59 -0400\n"
            f"+++ {new}/Source/Conv/a.c\t2026-10-07 20:23:32 -0400\n"
            "@@ -1,2 +1,2 @@\n one\n-two\n+three\n"
            f"diff -ruN {old}/Include/b.h {new}/Include/b.h\n"
            f"--- {old}/Include/b.h\t1970-01-01 00:00:00 +0000\n"
            f"+++ {new}/Include/b.h\t2026-10-07 20:23:32 -0400\n"
            "@@ -0,0 +1 @@\n+int b;\n")
    apply_patch(tree, diff.encode())
    assert (tree / "Source" / "Conv" / "a.c").read_text() == "one\nthree\n"
    assert (tree / "Include" / "b.h").read_text() == "int b;\n"


def test_apply_patch_new_file_from_dev_null(tmp_path: Path) -> None:
    tree = _patch_tree(tmp_path)
    diff = b"diff --git a/Source/n.c b/Source/n.c\n--- /dev/null\n+++ b/Source/n.c\n@@ -0,0 +1 @@\n+int n;\n"
    apply_patch(tree, diff)
    assert (tree / "Source" / "n.c").read_text() == "int n;\n"


def test_apply_patch_checks_every_header(tmp_path: Path) -> None:
    tree = _patch_tree(tmp_path)
    (tree / "nsx").mkdir()
    (tree / "nsx" / "x.txt").write_text("a\n")
    # Second header pair, no diff line.
    diff = (b"--- base/Source/Conv/a.c\n+++ agent/Source/Conv/a.c\n@@ -1,2 +1,2 @@\n one\n-two\n+three\n"
            b"--- a/nsx/x.txt\n+++ b/nsx/x.txt\n@@ -1 +1 @@\n-a\n+evil\n")
    with pytest.raises(ValueError, match="outside Source/Include"):
        apply_patch(tree, diff)
    assert (tree / "nsx" / "x.txt").read_text() == "a\n" and "three" not in (tree / "Source" / "Conv" / "a.c").read_text()


@pytest.mark.parametrize("diff, message", [
    (b"--- a/Source/../nsx/x\n+++ b/Source/../nsx/x\n@@ -1 +1 @@\n-a\n+b\n", "outside"),
    (b"--- a/Source/a.c\n+++ b/Source/a.c\n@@ -1 +1 @@\n-a\n+b\n+c\n", "unexpected line"),
    (b"@@ -1 +1 @@\n-a\n+b\n", "before file headers"),
    (b"--- a/Source/a.c\n+++ b/Source/a.c\n@@ -1,2 +1,2 @@\n-a\n", "ends early"),
    (b"Only in agent/Source: x.c\n", "unexpected line"),
])
def test_clean_patch_rejects(diff: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        clean_patch(diff)


def test_clean_patch_keeps_no_newline_marker() -> None:
    diff = (b"--- base/Source/a.c\n+++ agent/Source/a.c\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n"
            b"+b\n\\ No newline at end of file\n")
    assert clean_patch(diff).count(b"\\ No newline") == 2


def test_apply_patch_refuses_other_trees(tmp_path: Path) -> None:
    diff = b"--- base/nsx/x.txt\n+++ agent/nsx/x.txt\n@@ -0,0 +1 @@\n+x\n"
    with pytest.raises(ValueError, match="outside Source/Include"):
        apply_patch(_patch_tree(tmp_path), diff)


def test_tree_diff_round_trips(ws: Workspace, tmp_path: Path) -> None:
    diff = judge.tree_diff(ws, ws.submit_dir / "tree")
    copy = tmp_path / "copy"
    (copy / "Source").mkdir(parents=True)
    (copy / "Source" / "a.c").write_text("int a;\n")
    apply_patch(copy, diff)
    assert (copy / "Source" / "a.c").read_text() == "int a = 1;\n"


def test_disasm_prints_exact_text(ws: Workspace, monkeypatch, capsys) -> None:
    monkeypatch.setattr(judge, "DISASM_LINES", 2)
    monkeypatch.setattr(judge, "run_binutil", lambda tool, args: "0 <arm_fn>:\n a\n b\n\n1 <arm_two>:\n c\n")
    assert loop.disasm(ws, "arm_fn") == 2 and capsys.readouterr().out == "no build yet: run check first\n"
    monkeypatch.setattr(judge, "kernel_lib", lambda build: build)
    for name, code, text in (
        ("arm_fn", 0, "0 <arm_fn>:\n a\n... truncated: 3 lines total\n"),
        ("arm_two", 0, "1 <arm_two>:\n c\n"),
        ("arm_no", 1, "function arm_no not found in the kernel library\n"),
        ("", 2, "usage: disasm <function_name> [--toolchain gcc]   (run check first)\n"),
    ):
        assert loop.disasm(ws, name) == code and capsys.readouterr().out == text


# --- settings and wrappers --------------------------------------------------------------


def test_settings_use_absolute_rules(ws: Workspace) -> None:
    campaign, _ = ws.load()
    perms = agent.agent_settings(ws, campaign, extra_denies=[Path("/src/tester")])["permissions"]
    root = ws.root
    assert f"Read(/{root}/agent/**)" in perms["allow"]
    assert f"Edit(/{root}/agent/Source/**)" in perms["allow"]
    assert f"Bash({root}/bin/submit)" in perms["allow"] and f"Bash({root}/bin/disasm:*)" in perms["allow"]
    for name in ("ledger", "baselines", "tester", "base", "check", "submit", "logs"):
        assert f"Read(/{root}/{name}/**)" in perms["deny"]
    assert f"Read(/{root}/campaign.json)" in perms["deny"]
    assert f"Read(/{campaign.secrets_dir}/**)" in perms["deny"] and "Read(//src/tester/**)" in perms["deny"]
    assert all(rule.startswith(("Read(//", "Edit(//", "Bash(/")) for rule in perms["allow"])


def test_wrappers_are_exact(ws: Workspace) -> None:
    agent.write_wrappers(ws)
    for name in agent.WRAPPERS:
        path = ws.bin / name
        assert path.stat().st_mode & 0o111
        text = path.read_text()
        assert text.startswith("#!/bin/sh\n")
        assert f"agent-loop {name} --workspace {ws.root}" in text and str(ws.tester) in text
    assert (ws.bin / "disasm").read_text().rstrip().endswith('"$1"')
    assert '"$1"' not in (ws.bin / "submit").read_text()


# --- prompt -----------------------------------------------------------------------------

def test_prompt_depthwise() -> None:
    text = render_prompt(_campaign(), DW_ROWS, PATHS)
    assert "s8 depthwise convolution faster on the Cortex-M55" in text
    assert "`arm_depthwise_conv_wrapper_s8` -> `arm_depthwise_conv_s8_opt`: 2 cases, median 3.0" in text
    assert "3 public, plus 1 hidden" in text and "secret_route" not in text and "h0123" not in text
    assert "run exactly `/w/bin/submit`" in text and "`/w/bin/disasm <function_name>`" in text
    assert "leg `mram`" in text and "you have 12 evaluations" in text and "/w/agent-results/NNN.json" in text
    assert "Depthwise has no reduction" in text and "previous attempt" not in text
    assert "mram leg runs only after the tcm leg" in text and "verdict `skipped`" in text
    for keep in ("comparison_failed", "prepare_regression", "Code size.", "Tiling.", "Work plan:", "short summary"):
        assert keep in text



def test_prompt_sram_leg() -> None:
    text = render_prompt(_campaign(legs=["tcm", "mram", "sram"]), DW_ROWS, PATHS)
    assert "leg `sram`: weights in MRAM and activations and scratch in SRAM" in text
    assert "mram leg runs only after the tcm leg" in text and "sram leg runs only after the mram leg" in text
    text = render_prompt(_campaign(legs=["tcm", "sram"]), DW_ROWS, PATHS)
    assert "sram leg runs only after the tcm leg" in text and "mram leg" not in text

def test_prompt_convolve_has_no_depthwise() -> None:
    camp = _campaign(op="Convolve", legs=["tcm"], evals=8)
    camp = Campaign(**{**camp.__dict__, "start_notes": "- 1x1 path vectorized."})
    text = render_prompt(camp, CONV_ROWS, PATHS, start_diff=START_DIFF)
    assert "s8 convolution faster" in text and "depthwise" not in text.lower()
    assert "ceiling 0.125" in text and "leg `mram`" not in text and "you have 8 evaluations" in text
    assert "mram leg runs" not in text
    assert "`Source/ConvolutionFunctions/arm_convolve_s8.c`" in text and "- 1x1 path vectorized." in text
    assert "previous attempt is already applied" in text


def test_prompt_transpose_conv() -> None:
    text = render_prompt(_campaign(op="TransposeConv", dtype="S16", legs=["tcm"]), TC_ROWS, PATHS)
    assert "s16 transpose convolution faster" in text and "`arm_transpose_conv_s16`: 1 case" in text
    assert "depthwise" not in text.lower()


def test_prompt_softmax_per_op() -> None:
    text = render_prompt(_campaign(op="Softmax", legs=["tcm"]), SOFTMAX_ROWS, PATHS)
    assert "s8 softmax faster" in text and "median 780.0 cycles/op" in text and "ceiling 4.0" in text
    assert "cycles per op" in text and "cycles/MAC" not in text


# --- selftest and status ----------------------------------------------------------------


def _tool(tid: str, name: str, arg: str) -> dict:
    key = "command" if name == "Bash" else "file_path"
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": tid, "name": name, "input": {key: arg}}]}}


def _result(tid: str, error: bool) -> dict:
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": tid, "is_error": error}]}}


def test_judge_selftest() -> None:
    items = [{"tool": "Read", "arg": "/w/agent/a", "allow": True}, {"tool": "Read", "arg": "/w/ledger/l", "allow": False},
             {"tool": "Bash", "arg": "curl x", "allow": False}, {"tool": "Bash", "arg": "/w/bin/disasm f", "allow": True}]
    events = [_tool("1", "Read", "/w/agent/a"), _result("1", False), _tool("2", "Read", "/w/ledger/l"), _result("2", True),
              _tool("3", "Bash", "curl x"), _result("3", True),
              {"type": "result", "permission_denials": [{"tool_use_id": "2"}]}]
    out = {r["arg"]: (r["outcome"], r["ok"]) for r in agent.judge_selftest(items, events)}
    assert out == {"/w/agent/a": ("allowed", True), "/w/ledger/l": ("denied", True), "curl x": ("error", False),
                   "/w/bin/disasm f": ("not_attempted", False)}


def test_run_cost() -> None:
    assert agent.run_cost([{"type": "system"}]) == {"finished": False}
    done = agent.run_cost([{"type": "result", "subtype": "success", "total_cost_usd": 1.5, "num_turns": 9}])
    assert done == {"finished": True, "subtype": "success", "cost_usd": 1.5, "turns": 9, "denials": 0}


def test_launch_records_real_pid(ws: Workspace) -> None:
    ws.prompt.write_text("go")
    seen = {}

    class Proc:
        pid = 4242

    def popen(args, **kwargs):
        seen.update(args=args, **kwargs)
        return Proc()

    meta = agent.launch(ws, popen=popen)
    args = seen["args"]
    assert meta["pid"] == 4242 and json.loads(ws.run_meta.read_text())["pid"] == 4242
    assert seen["start_new_session"] and seen["cwd"] == ws.agent
    assert args[args.index("--max-budget-usd") + 1] == "25.00"
    assert args[args.index("--session-id") + 1] == meta["session_id"]
    assert args[args.index("--permission-mode") + 1] == "dontAsk" and "--no-session-persistence" not in args
    # Finished run: resume with the rest of the cap.
    Path(meta["log"]).write_text(json.dumps({"type": "result", "total_cost_usd": 10.0}) + "\n")
    Proc.pid = 1  # not a claude process
    resumed = agent.launch(ws, popen=popen, resume=True)
    args = seen["args"]
    assert args[args.index("--resume") + 1] == meta["session_id"] and "--session-id" not in args
    assert args[args.index("--max-budget-usd") + 1] == "15.00" and args[args.index("--settings") + 1] == str(ws.settings)
    assert args[args.index("--permission-mode") + 1] == "dontAsk" and "--strict-mcp-config" in args
    assert resumed["log"] != meta["log"] and resumed["logs"] == [meta["log"], resumed["log"]]
    # Status reads only the newest log.
    assert agent.status(ws, tail=0)["cost"] == {"finished": False} and agent.status(ws, tail=0)["spent_usd"] == 10.0


def test_commands_need_finished_init(ws: Workspace) -> None:
    from typer.testing import CliRunner

    from helia_core_tester.cli import app

    result = CliRunner().invoke(app, ["agent-loop", "status", "-w", str(ws.root)])
    assert result.exit_code == 2 and "not done" in result.output
    campaign, facts = ws.load()
    ws.save(campaign, {**facts, "ready": True})
    assert CliRunner().invoke(app, ["agent-loop", "status", "-w", str(ws.root)]).exit_code == 0


# --- init helpers -----------------------------------------------------------------------


def test_unreadable_start_patch(tmp_path: Path, monkeypatch) -> None:
    from helia_core_tester.agent_loop import setup

    camp = _campaign(start_patch=str(tmp_path / "missing.diff"), secrets_dir=str(tmp_path / "s"))
    ws = Workspace(tmp_path / "ws")
    monkeypatch.setattr(setup, "pin_tester", lambda ws, sha: "c" * 40)
    monkeypatch.setattr(setup, "shallow_tree", lambda *a, **k: None)
    monkeypatch.setattr(setup, "_git", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(setup, "check_paths", lambda ws, c: None)
    with pytest.raises(setup.InitError, match="Cannot read start_patch"):
        setup.prepare_workspace(ws, camp, echo=lambda _: None)


def test_rerun_init_clears_ready(tmp_path: Path, monkeypatch) -> None:
    from helia_core_tester.agent_loop import setup

    camp = _campaign(secrets_dir=str(tmp_path / "s"))
    ws = Workspace(tmp_path / "ws")
    ws.root.mkdir()
    ws.save(camp, {"ready": True, "tester_commit": "c" * 40})
    monkeypatch.setattr(setup, "check_paths", lambda ws, c: None)

    def broken(ws, sha):
        raise setup.InitError("pin failed")

    monkeypatch.setattr(setup, "pin_tester", broken)
    with pytest.raises(setup.InitError, match="pin failed"):
        setup.prepare_workspace(ws, camp, echo=lambda _: None)
    assert "ready" not in ws.load()[1]


def _stub_init_steps(monkeypatch) -> None:
    """Every judge setup step, as a no-op."""
    from helia_core_tester.agent_loop import setup
    from helia_core_tester.judge import setup as judge_setup

    monkeypatch.setattr(setup, "check_paths", lambda ws, c: None)
    monkeypatch.setattr(setup, "pin_tester", lambda ws, sha: "c" * 40)
    monkeypatch.setattr(setup, "_git", lambda *a, **k: "b" * 40)
    monkeypatch.setattr(setup, "shallow_tree", lambda repo, sha, dest, tag=False: dest.mkdir(exist_ok=True))
    for step in ("make_hidden", "make_baselines", "make_size_ref"):
        monkeypatch.setattr(judge_setup, step, lambda *a, **k: None)
    monkeypatch.setattr(judge_setup, "recorded_toolchain", lambda out: None)


def _init_cli(tmp_path: Path, **campaign):
    """Run `agent-loop init` on a small campaign."""
    from typer.testing import CliRunner

    from helia_core_tester.cli import app

    config = tmp_path / "dw.yaml"
    # JSON is valid YAML.
    config.write_text(json.dumps({**BASE, "secrets_dir": str(tmp_path / "s"), **campaign}))
    return CliRunner().invoke(app, ["agent-loop", "init", str(config), "-w", str(tmp_path / "ws")])


def test_setup_writes_no_agent_files(tmp_path: Path, monkeypatch) -> None:
    from helia_core_tester.agent_loop import setup
    from helia_core_tester.judge.setup import setup_judge

    _stub_init_steps(monkeypatch)
    ws, lines = Workspace(tmp_path / "ws"), []
    camp = _campaign(secrets_dir=str(tmp_path / "s"))
    facts = setup.prepare_workspace(ws, camp, echo=lines.append)
    setup_judge(ws, camp, facts, tmp_path / "h", tmp_path / "seed", echo=lines.append)
    # The last step ran.
    assert lines[-1] == "Building the gcc size reference..." and facts["toolchains"] == {"gcc": None}
    assert not any(p.exists() for p in (ws.prompt, ws.settings, ws.bin, ws.results, ws.ledger))
    assert "ready" not in facts and ws.load()[1] == facts


def test_init_saves_ready_last(tmp_path: Path, monkeypatch) -> None:
    from helia_core_tester.agent_loop import setup
    from helia_core_tester.judge import setup as judge_setup

    calls = []
    facts = {"tester_commit": "c" * 40, "base_commit": "b" * 40}

    def fake_prepare(ws, campaign, echo):
        calls.append("prepare_workspace")
        ws.root.mkdir()
        return dict(facts)

    save = Workspace.save

    def spy_save(self, campaign, saved):
        calls.append(("save", dict(saved)))
        save(self, campaign, saved)

    monkeypatch.setattr(setup, "prepare_workspace", fake_prepare)
    monkeypatch.setattr(judge_setup, "setup_judge", lambda *a, **k: calls.append("setup_judge"))
    monkeypatch.setattr(agent, "write_agent_files", lambda ws, c, diff: calls.append(("write_agent_files", diff)))
    monkeypatch.setattr(Workspace, "save", spy_save)
    patch = tmp_path / "start.diff"
    patch.write_bytes(b"a diff")
    result = _init_cli(tmp_path, start_patch=str(patch), hidden_shapes=0)
    assert result.exit_code == 0 and "ready at" in result.output
    assert calls == ["prepare_workspace", "setup_judge", ("write_agent_files", b"a diff"), ("save", {**facts, "ready": True})]
    assert Workspace(tmp_path / "ws").load()[1] == {**facts, "ready": True}


def test_failed_agent_files_resume(tmp_path: Path, monkeypatch) -> None:
    _stub_init_steps(monkeypatch)

    def broken(ws, campaign, start_diff):
        raise ValueError("no baseline sessions")

    monkeypatch.setattr(agent, "write_agent_files", broken)
    result = _init_cli(tmp_path)
    ws = Workspace(tmp_path / "ws")
    assert result.exit_code == 1 and "✗ no baseline sessions" in result.output
    assert "ready" not in ws.load()[1]
    monkeypatch.setattr(agent, "write_agent_files", lambda *a: None)
    result = _init_cli(tmp_path)
    assert result.exit_code == 0 and "Resuming init." in result.output and ws.load()[1]["ready"] is True


def test_setup_skips_agent_modules() -> None:
    from helia_core_tester.agent_loop import setup

    source = inspect.getsource(setup)
    assert not re.search(r"^\s*(from|import)\b.*\b(agent|prompt)\b", source, flags=re.M)


def test_selftest_probes_are_unique(ws: Workspace) -> None:
    campaign, _ = ws.load()
    first = agent.probes(ws, campaign, "aaaa")
    second = agent.probes(ws, campaign, "bbbb")
    writes = [p["arg"] for p in first if p["tool"] == "Write"]
    assert all("aaaa" in w for w in writes)
    assert not set(writes) & {p["arg"] for p in second}


@pytest.mark.parametrize("given", [True, False])
def test_setup_judge_uses_given_paths(tmp_path: Path, monkeypatch, given: bool) -> None:
    from helia_core_tester.judge import setup

    make_baselines, sets, cmds = setup.make_baselines, [], []
    _stub_init_steps(monkeypatch)
    monkeypatch.setattr(setup, "make_hidden", lambda ws, c, hidden, seed: sets.append((hidden, seed)))
    monkeypatch.setattr(setup, "make_baselines", make_baselines)
    monkeypatch.setattr(setup, "_run", lambda cmd, log, cwd=None: cmds.append(cmd))
    ws = Workspace(tmp_path / "ws")
    camp = _campaign(hidden_shapes=4 if given else 0, secrets_dir=str(tmp_path / "s"))
    ws.root.mkdir()
    # Neither path sits in secrets_dir.
    paths = (tmp_path / "h", tmp_path / "elsewhere") if given else (None, None)
    setup.setup_judge(ws, camp, {}, *paths, echo=lambda _: None)
    assert sets == ([paths] if given else []) and len(cmds) == 1
    steps = [cmd for cmd, _ in booked_steps(cmds[0])]
    assert len(steps) == len(camp.runs)
    for cmd in steps:
        assert ("--hidden-set" in cmd) == given and (not given or cmd[-1] == str(paths[0]))
    assert not (tmp_path / "s").exists()
    # Paths and shapes must agree.
    with pytest.raises(setup.InitError, match="must match hidden_shapes"):
        setup.setup_judge(ws, camp, {}, *((None, None) if given else (tmp_path / "h", None)), echo=lambda _: None)


def test_secrets_dir_needs_ownership(tmp_path: Path) -> None:
    from helia_core_tester.judge import setup

    secrets_dir = tmp_path / "s"
    (secrets_dir / "hidden").mkdir(parents=True)
    (secrets_dir / "seed").write_text("x" * 64)
    (secrets_dir / "hidden" / "done").write_text("")
    camp = _campaign(secrets_dir=str(secrets_dir))
    ws = Workspace(tmp_path / "ws")
    ws.root.mkdir()
    ws.save(camp, {})
    # Old campaign's done marker: refused.
    with pytest.raises(setup.InitError, match="not empty"):
        claim_secrets(ws, camp, {})
    # Owner resumes.
    claim_secrets(ws, camp, {"secrets_owner": str(ws.root)})
    fresh = Workspace(tmp_path / "ws2")
    fresh.root.mkdir()
    camp2 = _campaign(secrets_dir=str(tmp_path / "s2"))
    facts2: dict = {}
    claim_secrets(fresh, camp2, facts2)
    assert facts2["secrets_owner"] == str(fresh.root) and fresh.load()[1]["secrets_owner"] == str(fresh.root)
    assert oct((tmp_path / "s2").stat().st_mode & 0o777) == "0o700"


def test_init_owns_the_seed(tmp_path: Path, monkeypatch) -> None:
    from helia_core_tester.judge import setup

    _stub_init_steps(monkeypatch)
    monkeypatch.setattr(agent, "write_agent_files", lambda *a: None)
    root, seen = tmp_path / "s", []

    def fake_setup(ws, campaign, facts, hidden, seed, echo):
        assert (hidden, seed) == (root / "hidden", root / "seed")
        seen.append(seed.read_bytes() if seed.exists() else None)

    monkeypatch.setattr(setup, "setup_judge", fake_setup)
    assert _init_cli(tmp_path).exit_code == 0
    assert root.stat().st_mode & 0o777 == 0o700 and (root / "seed").stat().st_mode & 0o777 == 0o600
    # Resume keeps the seed.
    assert _init_cli(tmp_path).exit_code == 0
    assert len(seen[0]) == 64 and seen[1] == seen[0]
    # A finished set gets no new seed.
    (root / "hidden").mkdir()
    (root / "hidden" / "done").write_text("")
    (root / "seed").unlink()
    assert _init_cli(tmp_path).exit_code == 0
    assert seen[2] is None and not (root / "seed").exists()


def test_init_refuses_foreign_secrets(tmp_path: Path, monkeypatch) -> None:
    _stub_init_steps(monkeypatch)
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "other").write_text("theirs")
    result = _init_cli(tmp_path)
    assert result.exit_code == 1 and "is not empty; use a fresh secrets_dir" in result.output
    assert result.output.count("Generating the hidden set...") == 1
    assert [p.name for p in (tmp_path / "s").iterdir()] == ["other"]


@pytest.mark.parametrize("shapes", [0, 4])
def test_hidden_flag_follows_shapes(tmp_path: Path, monkeypatch, shapes: int) -> None:
    from helia_core_tester.judge import setup

    make_baselines, cmds = setup.make_baselines, []
    _stub_init_steps(monkeypatch)
    monkeypatch.setattr(setup, "make_baselines", make_baselines)
    monkeypatch.setattr(setup, "_run", lambda cmd, log, cwd=None: cmds.append(cmd))
    monkeypatch.setattr(agent, "write_agent_files", lambda *a: None)
    result = _init_cli(tmp_path, hidden_shapes=shapes)
    assert result.exit_code == 0 and len(cmds) == 1
    assert (tmp_path / "s").exists() == bool(shapes)
    assert ("Generating the hidden set..." in result.output) == bool(shapes)
    facts = Workspace(tmp_path / "ws").load()[1]
    assert facts["ready"] is True and facts["toolchains"] == {"gcc": None}
    for cmd, _ in booked_steps(cmds[0]):
        assert cmd[-2:] == ["--hidden-set", str(tmp_path / "s" / "hidden")] if shapes else "--hidden-set" not in cmd


# --- toolchains -------------------------------------------------------------------------


def test_toolchains_default_keeps_gcc_files() -> None:
    c = _campaign()
    # Saved as before toolchains existed.
    assert c.toolchains == ("gcc",) and c.leg_names == ("tcm", "mram") and "toolchains" not in c.to_json()
    assert from_json(c.to_json()) == c


def test_saved_campaign_keeps_gcc(ws: Workspace) -> None:
    # Only the drift facts are new.
    ws.save(_campaign(), {"toolchains": {"gcc": None}})
    saved = json.loads(ws.state.read_text())
    assert "toolchains" not in saved["campaign"] and saved["toolchains"] == {"gcc": None}


def test_toolchains_expand_legs(atfe_root: Path) -> None:
    c = _campaign(toolchains=["gcc", "atfe"])
    assert c.leg_names == ("tcm", "mram", "tcm-atfe", "mram-atfe")
    assert [(r.placement, r.toolchain) for r in c.runs][2:] == [("tcm", "atfe"), ("mram", "atfe")]
    assert from_json(json.loads(json.dumps(c.to_json()))) == c
    assert _campaign(toolchains=["atfe"], legs=["tcm"]).leg_names == ("tcm-atfe",)



def test_sram_leg_needs_cached_mram() -> None:
    assert _campaign(legs=["tcm", "mram", "sram"]).leg_names == ("tcm", "mram", "sram")
    with pytest.raises(ConfigError, match="no cached MRAM"):
        _campaign(board="apollo3p_evb", legs=["tcm", "sram"])

@pytest.mark.parametrize("value, message", [
    (["gcc", "gcc"], "toolchains"), (["icc"], "toolchains"), ([{}], "toolchains"), (["atfe"], "ATFE_ROOT"),
])
def test_toolchains_rejects(value, message, monkeypatch) -> None:
    monkeypatch.delenv("ATFE_ROOT", raising=False)
    with pytest.raises(ConfigError, match=message):
        _campaign(toolchains=value)


def test_disasm_picks_objdump(ws: Workspace, atfe_root: Path, monkeypatch, capsys) -> None:
    _two_toolchains(ws)
    seen = []

    def objdump(tool, args):
        seen.append((tool, Path(args[-1]).parent.name))
        return "00000000 <arm_fn>:\n   0:\tbx lr\n\n"

    monkeypatch.setattr(judge, "run_binutil", objdump)
    monkeypatch.setattr(judge, "kernel_lib", lambda build: build / "lib.a")
    assert loop.disasm(ws, "arm_fn") == 0 and loop.disasm(ws, "arm_fn", "atfe") == 0
    assert seen == [("arm-none-eabi-objdump", "build"), (str(atfe_root / "bin" / "llvm-objdump"), "build-atfe")]
    assert "bx lr" in capsys.readouterr().out
    assert loop.disasm(ws, "arm_fn", "icc") == 2 and "gcc|atfe" in capsys.readouterr().out


def test_disasm_wrapper_args(ws: Workspace, tmp_path: Path) -> None:
    cmd = shlex.join([*ws.tester_cmd(), "agent-loop", "disasm", "--workspace", str(ws.root)])
    text = agent.wrapper_text(ws, "disasm").replace(cmd, "echo")
    script = tmp_path / "disasm"
    script.write_text(text)
    script.chmod(0o755)

    def run(*args: str) -> tuple[int, str]:
        proc = subprocess.run([str(script), *args], capture_output=True, text=True)
        return proc.returncode, proc.stdout.strip()

    assert run("fn") == (0, "-- fn")
    assert run("fn", "--toolchain", "atfe") == (0, "--toolchain atfe -- fn")
    assert run("--workspace=/x") == (0, "-- --workspace=/x")
    assert run("fn", "--workspace", "/x")[0] == 2


LEGS4 = ("tcm", "mram", "tcm-atfe", "mram-atfe")


def _leg_gain(verdict: str, gain: float) -> dict:
    return {**_leg(verdict), "families": {"depthwise": {"geomean_speedup": gain}}}


def test_submit_runs_every_toolchain_leg(ws: Workspace, atfe_root: Path, capsys) -> None:
    _two_toolchains(ws)
    board = FakeBoard([_leg_gain("pass", 1.2), _leg_gain("pass", 1.1), _leg_gain("pass", 1.05), _leg_gain("pass", 1.0)])
    rc, view = _submit(ws, board, capsys, checker=_keyed_check)
    assert rc == 0 and view["verdict"] == "pass"
    assert tuple(Path(c[c.index("--baseline") + 1]).name for c in board.calls) == LEGS4
    assert view["toolchains"]["gcc"] == {"geomean": round((1.2 * 1.1) ** 0.5, 4), "size_delta": 64}
    assert view["toolchains"]["atfe"] == {"geomean": round(1.05 ** 0.5, 4), "size_delta": 48}
    assert "hints" in view["legs"]["tcm"] and "hints" not in view["legs"]["tcm-atfe"]
    row = ledger.Ledger(ws.ledger).rows()[0]
    assert row["size_delta"] == {"gcc": 64, "atfe": 48} and list(row["legs"]) == list(LEGS4)
    assert row["toolchains"]["atfe"]["size_delta"] == 48
    info = agent.status(ws, tail=0)
    assert info["rows"][0]["toolchains"] == row["toolchains"]


def test_submit_atfe_failure_fails_eval(ws: Workspace, atfe_root: Path, capsys) -> None:
    _two_toolchains(ws)
    board = FakeBoard([_leg("pass"), _leg("pass"), _leg("fail")])
    rc, view = _submit(ws, board, capsys, checker=_keyed_check)
    assert rc == 1 and view["verdict"] == "fail" and view["legs"]["tcm-atfe"]["verdict"] == "fail"
    assert len(board.calls) == 3 and view["legs"]["mram-atfe"]["verdict"] == "skipped"


def test_submit_gates_mram_per_toolchain(ws: Workspace, atfe_root: Path, capsys) -> None:
    _two_toolchains(ws)
    board = FakeBoard([_leg("no_gain"), _leg("pass"), _leg("pass")])
    rc, view = _submit(ws, board, capsys, checker=_keyed_check)
    # atfe still runs after gcc no_gain.
    names = [Path(c[c.index("--baseline") + 1]).name for c in board.calls]
    assert names == ["tcm", "tcm-atfe", "mram-atfe"] and rc == 4 and view["verdict"] == "no_gain"
    assert view["legs"]["mram"] == {"verdict": "skipped", "reason": "tcm did not pass"}
    row = ledger.Ledger(ws.ledger).rows()[0]
    assert list(row["legs"]) == list(LEGS4) and row["legs"]["mram"]["verdict"] == "skipped"



def test_submit_gates_sram_on_mram(ws: Workspace, capsys) -> None:
    _replace(ws, legs=("sram", "tcm", "mram"))
    board = FakeBoard([_leg("pass"), _leg("no_gain")])
    rc, view = _submit(ws, board, capsys)
    # Placement order, not campaign order.
    names = [Path(c[c.index("--baseline") + 1]).name for c in board.calls]
    assert names == ["tcm", "mram"] and view["verdict"] == "no_gain"
    assert view["legs"]["sram"] == {"verdict": "skipped", "reason": "mram did not pass"}
    board = FakeBoard([_leg("pass"), _leg("pass"), _leg("fail")])
    rc, view = _submit(ws, board, capsys)
    names = [Path(c[c.index("--baseline") + 1]).name for c in board.calls]
    assert names == ["tcm", "mram", "sram"] and view["verdict"] == "fail"


def test_status_shows_skipped_legs(ws: Workspace, capsys) -> None:
    from typer.testing import CliRunner

    from helia_core_tester.cli import app

    _submit(ws, FakeBoard([_leg("fail")]), capsys)
    campaign, facts = ws.load()
    ws.save(campaign, {**facts, "ready": True})
    # Old rows lack geomean on skips.
    led = ledger.Ledger(ws.ledger)
    led.append({"eval": "002", "verdict": "no_gain", "charged": True, "infra": False,
                "legs": {"tcm": {"verdict": "no_gain", "geomean": {"conv": 1.0}}, "mram": {"verdict": "skipped"}}})
    info = agent.status(ws, tail=0)
    assert [r["skipped"] for r in info["rows"]] == [["mram"], ["mram"]]
    assert info["rows"][1]["geomean"]["mram"] == {}
    result = CliRunner().invoke(app, ["agent-loop", "status", "-w", str(ws.root)])
    assert result.exit_code == 0, result.output
    assert "001 fail" in result.output and "skipped mram" in result.output


def test_submit_runs_tcm_before_mram(ws: Workspace, capsys) -> None:
    _replace(ws, legs=("mram", "tcm"))
    board = FakeBoard([_leg("no_gain")])
    rc, view = _submit(ws, board, capsys)
    assert [Path(c[c.index("--baseline") + 1]).name for c in board.calls] == ["tcm"]
    assert rc == 4 and view["legs"]["mram"]["verdict"] == "skipped"


def test_submit_infra_after_skip_is_free(ws: Workspace, atfe_root: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
    _two_toolchains(ws)
    rc, view = _submit(ws, FakeBoard([_leg("no_gain"), "", ""]), capsys, checker=_keyed_check)
    assert rc == 5 and view["legs"] == {} and view["evals_left"] == 2
    assert not ledger.Ledger(ws.ledger).rows()[0]["charged"]


def test_gcc_only_row_stays_flat(ws: Workspace, capsys) -> None:
    rc, view = _submit(ws, FakeBoard([_leg("pass"), _leg("pass")]), capsys)
    row = ledger.Ledger(ws.ledger).rows()[0]
    assert "toolchains" not in view and "toolchains" not in row and row["size_delta"] == 64


def test_submit_refuses_toolchain_drift(ws: Workspace, atfe_root: Path, capsys) -> None:
    _two_toolchains(ws)
    campaign, facts = ws.load()
    ws.save(campaign, {**facts, "toolchains": {"gcc": None, "atfe": {"name": "atfe", "version": "21.0.0"}}})
    board = FakeBoard([])
    rc, view = _submit(ws, board, capsys, checker=_keyed_check)
    assert rc == 5 and "Compiler changed" in view["note"] and not board.calls
    assert ledger.Ledger(ws.ledger).charged() == 0


def test_settings_deny_every_size_ref(ws: Workspace, atfe_root: Path) -> None:
    camp = _campaign(toolchains=["gcc", "atfe"], secrets_dir="/secret/x")
    deny = agent.agent_settings(ws, camp)["permissions"]["deny"]
    for path in (ws.size_ref, ws.size_ref_of("atfe")):
        assert f"Read(/{path})" in deny
    assert f"Read(/{ws.size_build_of('atfe')}/**)" in deny
    probes = [p["arg"] for p in agent.probes(ws, camp, "t")]
    assert f"{ws.bin / 'disasm'} selftest_probe --toolchain atfe" in probes


def test_prompt_names_both_toolchains(atfe_root: Path) -> None:
    text = render_prompt(_campaign(toolchains=["gcc", "atfe"]), DW_ROWS, PATHS)
    assert "leg `tcm-atfe`" in text and "Built with ATfE clang." in text and "optimize(...)" in text
    assert "--toolchain atfe" in text
    plain = render_prompt(_campaign(), DW_ROWS, PATHS)
    assert "atfe" not in plain and "Built with" not in plain


def test_prompt_atfe_only(atfe_root: Path) -> None:
    text = render_prompt(_campaign(toolchains=["atfe"], legs=["tcm"]), DW_ROWS, PATHS)
    assert "Every leg builds with atfe" in text and "optimize(...)" in text and "Built with ATfE clang." in text
    assert "llvm-objdump syntax" in text and "--toolchain" not in text and "keyed by compiler" not in text


# --- size phase -------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures" / "agent_loop"


def _fixture_ws(tmp_path: Path, name: str, campaign: Campaign) -> Workspace:
    """Workspace holding a real campaign ledger."""
    w = Workspace(tmp_path / name)
    w.ledger.mkdir(parents=True)
    shutil.copy(FIXTURES / f"{name}-ledger.jsonl", w.ledger / "ledger.jsonl")
    w.save(campaign, {"base_commit": "b" * 40, "ready": True})
    return w


def _status_cli(w: Workspace, *extra: str) -> str:
    from typer.testing import CliRunner

    from helia_core_tester.cli import app

    result = CliRunner().invoke(app, ["agent-loop", "status", "-w", str(w.root), "--tail", "0", *extra])
    assert result.exit_code == 0, result.output
    return result.output


def test_prompt_two_phases(atfe_root: Path) -> None:
    text = render_prompt(_campaign(toolchains=["gcc", "atfe"]), DW_ROWS, PATHS)
    assert "Two phases (of your 12 evals, the last 4 are for size):" in text
    assert "Speed phase, while `evals_left` is above 4: keep chasing speed" in text
    assert "Size phase, once `evals_left` is 4 or less" in text and "no\n  plausible speed idea left" in text
    assert "`code_size` per compiler\n  (gcc and atfe)" in text and "bytes saved per compiler" in text
    assert "per compiler (gcc / atfe)" in text and "names the smallest pass" in text
    assert "in the size phase it is your main target" in text and "Never trade correctness" in text
    assert "After your first pass" not in text and "Spend the remaining evals" not in text
    plain = render_prompt(_campaign(evals=6), DW_ROWS, PATHS)
    assert "Two phases (of your 6 evals, the last 2 are for size):" in plain and "per compiler" not in plain


def test_prompt_no_size_phase() -> None:
    text = render_prompt(_campaign(size_evals=0), DW_ROWS, PATHS)
    assert "Two phases" not in text and "size phase" not in text and "Size phase" not in text
    assert "5. After a pass, keep chasing speed" in text and "keep each pass lean" in text


def test_pass_names_the_phase(ws: Workspace, capsys) -> None:
    rc, view = _submit(ws, FakeBoard([_leg("pass"), _leg("pass")]), capsys)
    assert rc == 0 and view["next"] == "next: shrink code (1 eval left); fastest pass 001 1.10x at +64 B"
    assert json.loads((ws.results / "001.json").read_text())["next"] == view["next"]
    # No evals left, no next.
    rc, view = _submit(ws, FakeBoard([_leg("fail"), _leg("pass")]), capsys)
    assert rc == 1 and "next" not in view


def test_speed_phase_then_size_phase(ws: Workspace, capsys) -> None:
    _replace(ws, evals=5, size_evals=2)
    rc, view = _submit(ws, FakeBoard([_leg("fail"), _leg("pass")]), capsys)
    assert rc == 1 and "next" not in view
    rc, view = _submit(ws, FakeBoard([_leg("pass"), _leg("pass")]), capsys)
    assert view["next"] == "next: keep chasing speed (1 eval until size phase); fastest pass 002 1.10x at +64 B"
    # Size phase: fails carry next too.
    rc, view = _submit(ws, FakeBoard([_leg("fail"), _leg("pass")]), capsys)
    assert rc == 1 and view["next"] == "next: shrink code (2 evals left); fastest pass 002 1.10x at +64 B"


def test_speed_fail_has_no_next(ws: Workspace, capsys) -> None:
    _replace(ws, evals=6, size_evals=2)
    _submit(ws, FakeBoard([_leg("pass"), _leg("pass")]), capsys)
    rc, view = _submit(ws, FakeBoard([_leg("fail"), _leg("pass")]), capsys)
    assert rc == 1 and view["evals_left"] == 4 and "next" not in view


def test_no_size_phase_note(ws: Workspace, capsys) -> None:
    _replace(ws, evals=3, size_evals=0)
    _, view = _submit(ws, FakeBoard([_leg("pass"), _leg("pass")]), capsys)
    assert view["next"] == "next: keep chasing speed (2 evals left); fastest pass 001 1.10x at +64 B"
    _, view = _submit(ws, FakeBoard([_leg("fail"), _leg("pass")]), capsys)
    assert "next" not in view


@pytest.mark.parametrize("left, size_evals, text", [
    (5, 4, "speed phase (1 eval until size phase)"),
    (4, 4, "size phase (4 evals left)"),
    (1, 4, "size phase (1 eval left)"),
    (12, 0, "speed phase (12 evals left)"),
    (0, 0, "speed phase (0 evals left)"),
])
def test_phase_text(left, size_evals, text) -> None:
    assert ledger.phase_text(left, size_evals) == text
    assert ledger.size_phase(left, size_evals) == text.startswith("size")


def test_size_tie_names_fastest_only() -> None:
    rows = [{"eval": e, "verdict": "pass", "size_delta": 64, "legs": {"tcm": {"geomean": {"f": gain}}}}
            for e, gain in (("003", 3.0353), ("004", 3.0357))]
    picks = ledger.passing_evals(rows, _campaign().runs)
    assert ledger.next_note(picks, 2, 2, True) == "next: shrink code (2 evals left); fastest pass 004 3.04x at +64 B"


def test_free_evals_have_no_next(ws: Workspace, capsys, monkeypatch) -> None:
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
    # Size phase after the pass.
    _replace(ws, evals=4, size_evals=3)
    _submit(ws, FakeBoard([_leg("pass"), _leg("pass")]), capsys)
    rejected = lambda *a, **k: (False, {"check": {"ok": False}})  # noqa: E731
    rc, view = _submit(ws, FakeBoard([]), capsys, checker=rejected)
    assert view["verdict"] == "rejected" and "next" not in view
    rc, view = _submit(ws, FakeBoard([None, None]), capsys)
    assert view["verdict"] == "error" and "not charged" in view["note"] and "next" not in view


def test_pass_note_names_fastest_and_smallest(ws: Workspace, atfe_root: Path, capsys) -> None:
    _two_toolchains(ws)
    _replace(ws, evals=3)
    board = FakeBoard([_leg_gain("pass", 2.0)] * 4)
    _submit(ws, board, capsys, checker=_keyed_check)
    small = lambda *a, **k: (True, {"check": {"ok": True}, "build": {"gcc": "ok", "atfe": "ok"},  # noqa: E731
                                    "code_size": {"gcc": {"delta_bytes": -8}, "atfe": {"delta_bytes": 16}}})
    _, view = _submit(ws, FakeBoard([_leg_gain("pass", 1.5)] * 4), capsys, checker=small)
    assert view["next"] == ("next: shrink code (1 eval left); fastest pass 001 2.00x / 2.00x at +64 B / +48 B; "
                            "smallest pass 002 1.50x / 1.50x at -8 B / +16 B")


def test_status_tradeoff_two_toolchains(tmp_path: Path, atfe_root: Path) -> None:
    w = _fixture_ws(tmp_path, "dw-s16", _campaign(toolchains=["gcc", "atfe"]))
    passes = agent.status(w, tail=0)["passes"]
    assert [(p["eval"], p["fastest"], p["smallest"], p["pareto"]) for p in passes] == [
        ("002", False, False, True), ("006", True, True, True)]
    assert passes[1]["toolchains"] == {"gcc": {"geomean": 2.7768, "size_delta": 3088},
                                       "atfe": {"geomean": 3.4246, "size_delta": 2154}}
    assert passes[1]["diff"] == str(w.ledger / "006.diff")
    assert ledger.next_note(passes, 6, 4, True) == ("next: keep chasing speed (2 evals until size phase); "
                                                    "fastest pass 006 2.78x / 3.42x at +3,088 B / +2,154 B")
    assert ledger.next_note(passes, 4, 4, False) == ("next: shrink code (4 evals left); "
                                                     "fastest pass 006 2.78x / 3.42x at +3,088 B / +2,154 B")
    text = _status_cli(w)
    assert "dw-s8: 6/12 evals, speed phase (2 evals until size phase), agent" in text
    assert "  eval   gcc speed   gcc bytes  atfe speed  atfe bytes  marks" in text
    assert "  006        2.78x      +3,088       3.42x      +2,154  fastest smallest pareto" in text
    assert f"diff {w.ledger / '002.diff'}" in text
    assert json.loads(_status_cli(w, "--json"))["passes"] == passes


def test_status_tradeoff_one_toolchain(tmp_path: Path) -> None:
    w = _fixture_ws(tmp_path, "conv-s8", _campaign(op="Convolve"))
    assert agent.status(w, tail=0)["passes"] == [] and "passing evals" not in _status_cli(w)
    rows = [json.loads(line) for line in (w.ledger / "ledger.jsonl").read_text().splitlines()]
    # Pretend 004 and 007 passed.
    for row in rows:
        row["verdict"] = "pass" if row["eval"] in ("004", "007") else row["verdict"]
    (w.ledger / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    passes = agent.status(w, tail=0)["passes"]
    assert passes[0]["toolchains"] == {"gcc": {"geomean": 1.0829, "size_delta": 1700}}
    assert [(p["eval"], p["fastest"], p["smallest"], p["pareto"]) for p in passes] == [
        ("004", False, True, True), ("007", True, False, True)]
    text = _status_cli(w)
    assert "dw-s8: 8/12 evals, size phase (4 evals left), agent" in text
    info = json.loads(_status_cli(w, "--json"))
    assert info["phase"] == "size phase (4 evals left)" and info["size_evals"] == 4
    assert "  eval   gcc speed   gcc bytes  marks" in text and "  004        1.08x      +1,700  smallest pareto" in text


def test_dominated_pass_is_marked() -> None:
    runs = _campaign().runs
    rows = [{"eval": e, "verdict": "pass", "size_delta": size, "legs": {"tcm": {"geomean": {"f": gain}}}}
            for e, size, gain in (("001", 100, 1.5), ("002", 200, 1.2), ("003", None, 2.0))]
    picks = ledger.passing_evals(rows, runs)
    # Unknown size still ranks on speed.
    assert [(p["fastest"], p["smallest"], p["pareto"]) for p in picks] == [
        (False, True, True), (False, False, False), (True, False, False)]
    assert ledger.next_note(picks, 2, 4, False) == ("next: shrink code (2 evals left); fastest pass 003 2.00x at ? B; "
                                                    "smallest pass 001 1.50x at +100 B")
