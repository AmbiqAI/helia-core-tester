"""`judge brief`: shared prompt text, facts and exit codes."""

from __future__ import annotations

import csv
import json
import os
import tomllib
from importlib import resources
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError
from typer.testing import CliRunner

from helia_core_tester import __version__
from helia_core_tester.agent_loop.prompt import render_prompt
from helia_core_tester.cli import app
from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.candidate_check import FROZEN_FILES
from helia_core_tester.hardware.candidate_eval import RunSpec
from helia_core_tester.hardware.toolchain import ToolchainSpec
from helia_core_tester.judge import cli as judge_cli
from helia_core_tester.judge.brief import BRIEF_TEMPLATE, render_brief, route_facts
from helia_core_tester.tests.judge_helpers import CONV_ROWS, DW_ROWS, SOFTMAX_ROWS, TC_ROWS, atfe_root  # noqa: F401
from helia_core_tester.tests.loop_helpers import PATHS, START_DIFF, _campaign
from helia_core_tester.tests.test_judge_check import COMMIT, Desk, _files, desk  # noqa: F401

SCHEMA = json.loads(resources.files("helia_core_tester.judge").joinpath("schemas/judge-brief.schema.json").read_text())
HEAD = {"schema": "judge-brief", "schema_version": 1,
        "judge": {"name": "hct-kernel", "version": __version__, "commit": COMMIT}}

GOLDENS = Path(__file__).parent / "fixtures" / "judge_brief"
UNTIMED_ROWS = [{**DW_ROWS[0], "cycles_per_mac": ""}]
# Name -> campaign keys, rows, start patch.
VARIANTS = {
    "depthwise": ({}, DW_ROWS, None),
    "sram": ({"legs": ["tcm", "mram", "sram"]}, DW_ROWS, None),
    "sram-no-mram": ({"legs": ["tcm", "sram"]}, DW_ROWS, None),
    "convolve-start": ({"op": "Convolve", "legs": ["tcm"], "evals": 8, "start_notes": "- 1x1 path vectorized."},
                       CONV_ROWS, START_DIFF),
    "transpose-conv": ({"op": "TransposeConv", "dtype": "S16", "legs": ["tcm"]}, TC_ROWS, None),
    "softmax": ({"op": "Softmax", "legs": ["tcm"]}, SOFTMAX_ROWS, None),
    "both-toolchains": ({"toolchains": ["gcc", "atfe"]}, DW_ROWS, None),
    "atfe-only": ({"toolchains": ["atfe"], "legs": ["tcm"]}, DW_ROWS, None),
    "two-phases": ({"evals": 6}, DW_ROWS, None),
    "no-size-phase": ({"size_evals": 0}, DW_ROWS, None),
    "untimed": ({}, UNTIMED_ROWS, None),
    "no-mve": ({"board": "apollo3p_evb", "legs": ["tcm"]}, DW_ROWS, None),
}


def prompt_text(name: str) -> str:
    keys, rows, diff = VARIANTS[name]
    return render_prompt(_campaign(**keys), rows, PATHS, start_diff=diff)


@pytest.mark.parametrize("name", VARIANTS)
def test_prompt_matches_golden(name: str, atfe_root: Path) -> None:  # noqa: F811
    assert prompt_text(name).encode() == (GOLDENS / f"{name}.md").read_bytes()


# --- text and facts ---------------------------------------------------------------------


def brief_of(name: str) -> dict:
    """The brief from judge inputs alone."""
    keys, rows, _ = VARIANTS[name]
    brief = render_brief(_campaign(**keys).spec(), rows)
    brief["facts"]["base_commit"] = "b" * 40
    Draft202012Validator(SCHEMA).validate({**HEAD, **brief})
    return brief


@pytest.mark.parametrize("name", VARIANTS)
def test_brief_has_no_driver_text(name: str, atfe_root: Path) -> None:  # noqa: F811
    brief = brief_of(name)
    assert list(brief["sections"]) == ["intro", "task", "legs", "verdict", "notes"]
    prompt = prompt_text(name)
    for part, section in brief["sections"].items():
        assert section in brief["text"] and section == section.strip()
        # The agent loop covers the notes itself.
        assert (section in prompt) == (part != "notes")
    for word in ("evals", "submit", "Bash", "size phase", "disasm", "/w/", "working directory", "git tag",
                 "previous attempt", "secret_route", "h0123"):
        assert word not in json.dumps(brief)


def test_route_facts_skip_hidden() -> None:
    facts = route_facts(DW_ROWS, "cortex-m55")
    assert [(f["timed"], f["inner"], f["cases"], f["median"], f["best"]) for f in facts] == [
        ("arm_depthwise_conv_wrapper_s8", "arm_depthwise_conv_s8_opt", 2, 3.0, 2.5),
        ("arm_depthwise_conv_s8_opt_3x3", "", 1, 2.1, 2.1),
    ]
    assert facts[0]["ceiling"] == 0.5


def test_facts_one_toolchain() -> None:
    facts = brief_of("depthwise")["facts"]
    assert facts == {
        "op": "DepthwiseConv", "dtype": "S8", "op_text": "depthwise convolution", "cpu": "Cortex-M55",
        "cpu_text": "Cortex-M55 (Ambiq apollo330P, Helium/MVE, dual-beat)", "has_mve": True, "base_ref": "v7.40.0",
        "base_commit": "b" * 40, "public_cases": 3, "hidden_cases": 1, "unit": "MAC", "median": 2.5,
        "routes": [{"timed": "arm_depthwise_conv_wrapper_s8", "inner": "arm_depthwise_conv_s8_opt", "cases": 2,
                    "median": 3.0, "best": 2.5, "ceiling": 0.5},
                   {"timed": "arm_depthwise_conv_s8_opt_3x3", "inner": "", "cases": 1, "median": 2.1, "best": 2.1,
                    "ceiling": 0.5}],
        "legs": [{"name": "tcm", "placement": "tcm", "toolchain": "gcc"},
                 {"name": "mram", "placement": "mram", "toolchain": "gcc"}],
        "gates": [["tcm", "mram"]], "toolchains": ["gcc"], "min_score": 0.005,
        "frozen_files": list(FROZEN_FILES), "edit_paths": ["Source/", "Include/"],
        "read_deny": ["Tests/"]}


def test_facts_two_toolchains(atfe_root: Path) -> None:  # noqa: F811
    facts = brief_of("both-toolchains")["facts"]
    assert [leg["name"] for leg in facts["legs"]] == ["tcm", "mram", "tcm-atfe", "mram-atfe"]
    assert facts["gates"] == [["tcm", "mram"]] and facts["toolchains"] == ["gcc", "atfe"]


def test_facts_softmax_per_op() -> None:
    facts = brief_of("softmax")["facts"]
    assert (facts["unit"], facts["median"], facts["hidden_cases"], facts["gates"]) == ("op", 780.0, 0, [])


@pytest.mark.parametrize("cycles", ["", "nan", "inf", "0"])
def test_untimed_route_is_null(cycles: str) -> None:
    brief = render_brief(_campaign().spec(), [{**DW_ROWS[0], "cycles_per_mac": cycles}])
    route = brief["facts"]["routes"][0]
    assert (route["cases"], route["median"], route["best"], brief["facts"]["median"]) == (1, None, None, None)
    assert "median n/a cycles/op, best n/a" in brief["text"] and json.dumps(brief, allow_nan=False)


def test_notes_name_bar_and_locks() -> None:
    assert "above 0.005 (about 0.5 % faster)" in brief_of("depthwise")["sections"]["notes"]
    brief = render_brief(_campaign(min_score=0.05).spec(), DW_ROWS)
    notes = brief["sections"]["notes"]
    assert "above 0.05 (about 5.1 % faster)" in notes and brief["facts"]["min_score"] == 0.05
    assert all(f"`{name}`" in notes for name in (*FROZEN_FILES, "Tests/", "check.findings", "build"))


@pytest.mark.parametrize("bar", [1000.0, 0.0, -0.5])
def test_odd_bar_has_no_percentage(bar: float) -> None:
    camp = _campaign(min_score=bar)
    brief = render_brief(camp.spec(), DW_ROWS)
    assert f"above {bar}. `score`" in brief["sections"]["notes"] and brief["facts"]["min_score"] == bar
    assert render_prompt(camp, DW_ROWS, PATHS) == prompt_text("depthwise")


def test_template_ships_in_wheel() -> None:
    data = tomllib.loads((repo_root() / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    assert BRIEF_TEMPLATE.is_file() and BRIEF_TEMPLATE.name in data["helia_core_tester.judge"]


# --- command ----------------------------------------------------------------------------


def _schema_rejects(doc: dict) -> None:
    with pytest.raises(ValidationError):
        Draft202012Validator(SCHEMA).validate(doc)


def test_schema_is_strict() -> None:
    Draft202012Validator.check_schema(SCHEMA)
    brief = brief_of("depthwise")
    for bad in ({}, {"reason": None}, {**brief, "reason": "x"}, {**brief, "extra": 1}, {"reason": "x", "text": "y"},
                {**brief, "facts": {**brief["facts"], "hidden_dir": "x"}}):
        _schema_rejects({**HEAD, **bad})


def write_baseline(desk: Desk) -> None:  # noqa: F811
    """A recorded tcm run, hidden rows included."""
    out = desk.state.baseline("tcm")
    bundle = out / "bundles" / "s0"
    bundle.mkdir(parents=True)
    with (bundle / "case_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(DW_ROWS[0]))
        writer.writeheader()
        writer.writerows(DW_ROWS)
    for name, data in (("session_manifest.json", {}), ("cases.json", [])):
        (bundle / name).write_text(json.dumps(data))
    (out / "baseline.json").write_text(json.dumps({
        "schema": "hct.candidate_baseline", "schema_version": 1, "base_commit": desk.base, "sessions": ["s0"],
        "run": RunSpec("apollo330mP_evb", desk.repo).to_json()}))
    desk.save()


def run_brief(desk: Desk, code: int = 0) -> dict:  # noqa: F811
    """One JSON document, without hidden names."""
    result = CliRunner().invoke(app, ["judge", "brief", "--state", str(desk.root)])
    assert result.exit_code == code, result.output
    for secret in ("h0123", "secret_route", str(desk.hidden), "ab" * 32):
        assert secret not in result.stdout + result.stderr
    out = json.loads(result.stdout)
    Draft202012Validator(SCHEMA).validate(out)
    assert ("reason" in out) == (code != 0)
    return out


def test_brief(desk: Desk) -> None:  # noqa: F811
    write_baseline(desk)
    # A stale index tempts git to write.
    os.utime(desk.state.base / "Source" / "a.c", (1, 1))
    before = _files(desk.root)
    out = run_brief(desk)
    assert _files(desk.root) == before and desk.calls == []
    want = brief_of("depthwise")
    assert {key: out[key] for key in HEAD} == HEAD and out["sections"]["verdict"] == want["sections"]["verdict"]
    assert out["facts"] == {**want["facts"], "base_ref": "main", "base_commit": desk.base}


def test_brief_ignores_new_compiler(desk: Desk, monkeypatch) -> None:  # noqa: F811
    write_baseline(desk)
    desk.save(toolchains={"gcc": {"name": "gcc", "version": "14.2.1"}})
    monkeypatch.setattr(ToolchainSpec, "installed", lambda self: {"name": "gcc", "version": "15.1.0"})
    run_brief(desk)
    assert desk.check(code=3)["reason"] == "Compiler changed since setup; run setup again"


@pytest.mark.parametrize("damage, reason", [
    (lambda desk: desk.save(ready=False), "is not done"),
    (lambda desk: desk.state.state.unlink(), "Cannot read"),
    (lambda desk: setattr(desk, "root", desk.tmp / "none"), "Cannot read"),
    (lambda desk: desk.tester.update(dirty=True), "is dirty or unknown"),
    (lambda desk: (desk.state.baseline("tcm") / "bundles" / "s0" / "case_summary.csv").write_text("x"),
     "changed since setup"),
])
def test_unready_state(desk: Desk, damage, reason: str) -> None:  # noqa: F811
    write_baseline(desk)
    damage(desk)
    out = run_brief(desk, code=3)
    assert reason in out["reason"] and set(out) == {*HEAD, "reason"}


def test_crash_hides_message(desk: Desk, monkeypatch) -> None:  # noqa: F811
    def crash(*args):
        raise KeyError("h01" + "23")

    write_baseline(desk)
    monkeypatch.setattr(judge_cli, "render_brief", crash)
    assert run_brief(desk, code=5) == {**HEAD, "reason": "Unexpected KeyError"}
