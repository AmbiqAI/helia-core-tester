"""judge-verdict documents: mapping, source, metrics and schema."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import subprocess
from importlib import resources
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from helia_core_tester import __version__
from helia_core_tester.agent_loop import ledger
from helia_core_tester.hardware.candidate_eval import verdict_from
from helia_core_tester.judge import run as judge
from helia_core_tester.judge.legs import INFRA_STAGES, ORDER, merge_legs
from helia_core_tester.judge.spec import JudgeSpec, parse_spec
from helia_core_tester.judge.verdict import REASON_CHARS, kernel_core, unjudged_core
from helia_core_tester.tests.judge_helpers import FakeBoard, _judge, _keyed_check, _leg
from helia_core_tester.tests.loop_helpers import _submit, _two_toolchains, ws  # noqa: F401

SCHEMA = json.loads(resources.files("helia_core_tester.judge").joinpath("schemas/judge-verdict.schema.json").read_text())
COMMIT = "c" * 40
GCC = {"name": "gcc", "version": "14.2.1"}
FACTS = {"base_commit": "b" * 40, "tester": {"commit": COMMIT, "root": "/t"}, "toolchains": {"gcc": GCC}}
SIZE = {"kernel_text_bytes": [1000, 1064], "delta_bytes": 64, "changed_objects": {"a.o": [100, 164]}}
CODES = {"pass": 0, "fail": 1, "refused": 3, "no_gain": 4, "error": 5}
HIDDEN = "hsecretcase"


def _spec(**over) -> JudgeSpec:
    data = {"name": "dw-s8", "board": "apollo330mP_evb", "target": {"op": "DepthwiseConv", "dtype": "S8"},
            "kernels": {"repo": "nn", "ref": "main"}}
    # Replacing skips the ATfE install check.
    return dataclasses.replace(parse_spec(data, Path("/cfg")), **over)


def _judged(legs: dict, infra: bool = False, spec: JudgeSpec | None = None, **over) -> judge.Judged:
    overall = "error" if infra else merge_legs(legs, (spec or _spec()).leg_names)
    return judge.Judged(**{"ok": True, "checked": {}, "size": SIZE, "diff": b"", "legs": legs,
                           "attempts": dict.fromkeys(legs, 1), "infra": infra, "overall": overall, **over})


def _rejected(check: dict, build: object = None) -> judge.Judged:
    checked = {"check": check} if build is None else {"check": check, "build": build}
    return _judged({}, ok=False, checked=checked, size={"error": "no build"}, overall="rejected", attempts={})


def _valid(doc: dict) -> dict:
    """Strict JSON that fits the schema."""
    Draft202012Validator(SCHEMA).validate(json.loads(json.dumps(doc, allow_nan=False)))
    assert doc["exit_code"] == CODES[doc["status"]]
    for part in (doc, *doc["legs"]):
        assert (part["reason"] is None) == (part["status"] == "pass")
        assert part["reason"] is None or "\n" not in part["reason"] and len(part["reason"]) <= REASON_CHARS
    return doc


def _core(judged: judge.Judged, spec: JudgeSpec | None = None, facts: dict = FACTS) -> dict:
    return _valid(kernel_core(judged, spec or _spec(), facts))


def _outcome(doc: dict) -> tuple:
    return doc["status"], doc["stage"], doc["source"], doc["reason"]


# --- mapping ----------------------------------------------------------------------------


@pytest.mark.parametrize("native, stage, infra, status, reason", [
    ("fail", "score", False, "fail", "Output or speed checks failed"),
    ("no_gain", "score", False, "no_gain", "Score does not beat the threshold"),
    ("rejected", "check", False, "refused", "Candidate broke a check rule"),
    ("rejected", "objects", False, "refused", "Built code broke a check rule"),
    ("refused", "tester", True, "refused", "Tester is dirty or unknown"),
    ("refused", "baseline", True, "refused", "Baseline is unusable"),
    ("refused", "check", False, "refused", "Candidate check did not finish"),
    ("refused", "run", False, "refused", "Board run was refused"),
    ("refused", "score", False, "refused", "Candidate run lost cases"),
    ("not_comparable", "score", False, "refused", "Runs are not comparable"),
    ("error", "board", True, "error", "Board busy or eval failed"),
    ("error", "run", False, "error", "Board run failed"),
    ("error", "eval", False, "error", "Candidate eval crashed"),
    ("weird", "score", False, "error", "Leg gave no known verdict"),
])
def test_mapping_row(native: str, stage: str, infra: bool, status: str, reason: str) -> None:
    doc = _core(_judged({"tcm": {"verdict": native, "stage": stage}}, infra))
    assert _outcome(doc) == (status, stage, "infra" if infra else "candidate", reason)
    leg = doc["legs"][0]
    assert (leg["name"], leg["status"], leg["stage"], leg["reason"]) == ("tcm", status, stage, reason)
    # Even code bytes wait for a rerun.
    assert [m["name"] for m in doc["metrics"]] == ([] if infra else ["code_bytes"])


def test_pass_document() -> None:
    legs = {name: {**_leg("pass"), "score": 0.031, "case_gate": {"scope": "touched", "reason": None},
                   "families": {"depthwise": {"geomean_speedup": 1.1, "band_pct": 0.8}}} for name in ("tcm", "mram")}
    doc = _core(_judged(legs))
    rule = {"correctness": "match baseline goldens", "speed": "per-case and family noise band", "repeats": 3,
            "case_gate": "touched"}
    metric = {"leg": None, "candidate": None, "baseline": None, "noise_band_pct": None, "direction": "higher"}
    extras = doc.pop("extras")
    assert doc == {
        "schema": "judge-verdict", "schema_version": 1, "status": "pass", "exit_code": 0, "stage": None,
        "source": None, "reason": None, "judge": {"name": "hct-kernel", "version": __version__, "commit": COMMIT},
        "decision": {"metric": "score", "direction": "higher", "threshold": 0.005,
                     "rule": "every leg passes; each leg's score beats threshold"},
        "legs": [{"name": name, "status": "pass", "stage": "score", "reason": None, "rule": rule,
                  "settings": {"placement": name, "toolchain": "gcc", "toolchain_version": "14.2.1",
                               "board": "apollo330mP_evb"}} for name in ("tcm", "mram")],
        "metrics": [
            *(entry for name in ("tcm", "mram") for entry in (
                {**metric, "name": "score", "leg": name, "group": None, "unit": "ln_speedup", "candidate": 0.031,
                 "baseline": 0.0, "ratio": math.exp(0.031)},
                {**metric, "name": "geomean_speedup", "leg": name, "group": "depthwise", "unit": "ratio", "ratio": 1.1,
                 "noise_band_pct": 0.8})),
            {**metric, "name": "code_bytes", "group": "gcc", "unit": "bytes", "candidate": 1064, "baseline": 1000,
             "ratio": 1.064, "direction": "lower"}],
        "inputs": {},
    }
    # The agent sees these same fields.
    view = ledger.agent_view("pass", legs, evals_left=1, size=SIZE, runs=_spec().runs)
    same = {k: v for k, v in view.items() if k not in ("exit_code", "evals_left")}
    assert extras == {"kind": "hct.kernel_eval", **same, "attempts": {"tcm": 1, "mram": 1}}


def test_agent_view_order() -> None:
    view = ledger.agent_view("pass", {"tcm": _leg("pass")}, evals_left=1, size=SIZE, note="n", next_step="x",
                             runs=_spec(toolchains=("gcc", "atfe")).runs)
    assert list(view) == ["verdict", "exit_code", "evals_left", "note", "next", "code_size", "toolchains",
                          "cases_columns", "legs"]


def test_status_follows_merge() -> None:
    known = {"rejected": "refused", "not_comparable": "refused"}
    for first, second in itertools.product((*ORDER, "weird", "skipped"), repeat=2):
        legs = {"tcm": {"verdict": first, "stage": "s1"}, "mram": {"verdict": second, "stage": "s2"}}
        overall = merge_legs(legs, ("tcm", "mram"))
        doc = _core(_judged(legs))
        assert doc["status"] == known.get(overall, overall) and doc["extras"]["verdict"] == overall
        worst = [v["stage"] for v in legs.values()
                 if v["verdict"] == overall or overall == "error" and v["verdict"] == "weird"]
        assert doc["stage"] == (None if overall == "pass" else worst[0] if worst else "run")


@pytest.mark.parametrize("legs", [{"tcm": _leg("pass")}, {"tcm": _leg("pass"), "mram": None}])
def test_missing_leg_is_error(legs: dict) -> None:
    doc = _core(_judged(legs))
    assert _outcome(doc) == ("error", "run", "candidate", "Not every leg ran")
    assert [leg["status"] for leg in doc["legs"]] == ["pass", "error"]


# --- before the board -------------------------------------------------------------------


@pytest.mark.parametrize("check, build, toolchains, stage, reason", [
    ({"ok": False, "findings": [{"rule": "x"}]}, "skipped: check failed", ("gcc",), "check",
     "Candidate broke a check rule"),
    ({"ok": False, "error": "Traceback\n /secret/x"}, "skipped: check failed", ("gcc",), "check",
     "Candidate check did not finish"),
    # Too large: no build key.
    ({"ok": False, "error": "too large"}, None, ("gcc",), "check", "Candidate check did not finish"),
    ({"ok": False, "error": "check or build timed out"}, "timed out", ("gcc", "atfe"), "check",
     "Check or build timed out"),
    ({"ok": True}, {"ok": False, "errors": ["a.c:1: error: x"]}, ("gcc",), "build", "Build failed: gcc"),
    ({"ok": True}, {"gcc": "ok", "atfe": {"ok": False, "errors": []}}, ("gcc", "atfe"), "build", "Build failed: atfe"),
])
def test_failed_check_or_build(check, build, toolchains, stage, reason) -> None:
    spec = _spec(toolchains=toolchains)
    doc = _core(_rejected(check, build), spec)
    assert _outcome(doc) == ("refused", stage, "candidate", reason) and doc["metrics"] == []
    assert [leg["name"] for leg in doc["legs"]] == list(spec.leg_names)
    assert {leg["status"] for leg in doc["legs"]} == {"skipped"}
    extras = doc["extras"]
    assert extras["verdict"] == "rejected" and extras["legs"] == {} and extras["check"] == check
    assert extras.get("build") == build and ("build" in extras) == (build is not None)


@pytest.mark.parametrize("status, stage", [("refused", "setup"), ("error", "setup"), ("error", "eval")])
def test_unjudged(status: str, stage: str) -> None:
    doc = _valid(unjudged_core(status, stage, "Compiler changed since setup", COMMIT, _spec(min_score=0.0)))
    assert _outcome(doc) == (status, stage, "infra", "Compiler changed since setup")
    assert (doc["legs"], doc["metrics"], doc["extras"], doc["decision"]["threshold"]) == ([], [], {}, 0.0)
    assert doc["judge"]["commit"] == COMMIT


def test_unjudged_without_spec() -> None:
    doc = _valid(unjudged_core("refused", "setup", "bad\n" * 200, None))
    assert doc["decision"]["threshold"] is None and doc["judge"]["commit"] is None
    assert _valid(unjudged_core("error", "eval", "", None))["reason"] == "Judge gave no reason"


# --- source, from real leg runs ---------------------------------------------------------


CRASH = {"verdict": "error", "stage": "run", "reason": "hardware run exited 5"}
HANG = subprocess.CompletedProcess([], judge.TIMED_OUT, stdout="")


class HangBoard(FakeBoard):
    """Hands finished processes straight back."""

    def __call__(self, cmd, **kwargs):
        if isinstance(self.outputs[0], subprocess.CompletedProcess):
            return self.outputs.pop(0)
        return super().__call__(cmd, **kwargs)


@pytest.mark.parametrize("outputs, status, stage, source, statuses", [
    ([_leg("pass"), _leg("pass")], "pass", None, None, ["pass", "pass"]),
    ([_leg("pass"), _leg("no_gain")], "no_gain", "score", "candidate", ["pass", "no_gain"]),
    ([_leg("fail")], "fail", "score", "candidate", ["fail", "skipped"]),
    ([_leg("not_comparable")], "refused", "score", "candidate", ["refused", "skipped"]),
    ([{"verdict": "rejected", "stage": "objects"}], "refused", "objects", "candidate", ["refused", "skipped"]),
    ([CRASH, CRASH], "error", "run", "candidate", ["error", "skipped"]),
    ([CRASH, ""], "error", "run", "candidate", ["error", "skipped"]),
    ([HANG], "error", "run", "candidate", ["error", "skipped"]),
    ([_leg("pass"), "", ""], "error", "board", "infra", ["pass", "error"]),
    (["", ""], "error", "board", "infra", ["error", "skipped"]),
    *(([{"verdict": "refused", "stage": stage, "reason": HIDDEN}] * 2, "refused", stage, "infra", ["refused", "skipped"])
      for stage in INFRA_STAGES),
])
def test_source_matches_charge(ws, tmp_path, capsys, monkeypatch, outputs, status, stage, source, statuses) -> None:  # noqa: F811
    monkeypatch.setattr(judge, "RETRY_PAUSE_S", 0)
    campaign, facts = ws.load()
    judged = _judge(ws, tmp_path / "out", HangBoard(outputs))
    doc = _core(judged, campaign.spec(), facts)
    assert (doc["status"], doc["stage"], doc["source"]) == (status, stage, source)
    assert (doc["source"] == "infra") == judged.infra and HIDDEN not in json.dumps(doc)
    assert [leg["status"] for leg in doc["legs"]] == statuses
    if judged.infra:
        # No free scores.
        assert doc["metrics"] == [] and doc["extras"]["legs"] == {} and "0.01" not in json.dumps(doc)
    _, view = _submit(ws, HangBoard(outputs), capsys)
    assert ledger.Ledger(ws.ledger).rows()[0]["charged"] == (doc["source"] != "infra")
    assert doc["extras"]["legs"] == view["legs"] and doc["extras"]["verdict"] == view["verdict"]


def test_run_reason_is_kept() -> None:
    assert _core(_judged({"tcm": CRASH}))["reason"] == "hardware run exited 5"


def test_two_toolchains(ws, tmp_path: Path) -> None:  # noqa: F811
    _two_toolchains(ws)
    judged = _judge(ws, tmp_path / "out", FakeBoard([_leg("pass"), _leg("pass"), _leg("fail")]), _keyed_check)
    judged = dataclasses.replace(judged, size={"gcc": SIZE, "atfe": {"error": "no size reference"}})
    doc = _core(judged, ws.load()[0].spec())
    assert doc["status"] == "fail" and [leg["status"] for leg in doc["legs"]] == ["pass", "pass", "fail", "skipped"]
    assert [leg["settings"]["toolchain_version"] for leg in doc["legs"]] == ["14.2.1", "14.2.1", None, None]
    assert [m["group"] for m in doc["metrics"] if m["name"] == "code_bytes"] == ["gcc"]
    assert set(doc["extras"]["toolchains"]) == {"gcc", "atfe"}


# --- values and secrets -----------------------------------------------------------------


@pytest.mark.parametrize("score, count", [
    (None, 0), (0, 1), (0.0, 1), (-0.5, 1), (1e6, 1), (math.nan, 0), (math.inf, 0), (-math.inf, 0)])
def test_odd_scores(score, count: int) -> None:
    doc = _core(_judged({"tcm": {**_leg("fail"), "score": score}}))
    assert len([m for m in doc["metrics"] if m["name"] == "score"]) == count


@pytest.mark.parametrize("speedup", [None, 0, 0.0, math.nan, math.inf])
def test_odd_speedups(speedup) -> None:
    leg = {**_leg("fail"), "families": {"depthwise": {"geomean_speedup": speedup, "band_pct": math.nan}}}
    leg["cases"][0]["speedup"] = speedup
    doc = _core(_judged({"tcm": leg}, spec=_spec(toolchains=("gcc", "atfe"))), _spec(toolchains=("gcc", "atfe")))
    assert not any(m["name"] == "geomean_speedup" for m in doc["metrics"])


@pytest.mark.parametrize("size", [{"error": "no size reference"}, {"delta_bytes": 64}])
def test_no_size_no_metric(size: dict) -> None:
    doc = _core(_judged({"tcm": _leg("fail")}, size=size))
    assert not any(m["name"] == "code_bytes" for m in doc["metrics"]) and doc["extras"]["code_size"] == size


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_odd_sizes(bad: float) -> None:
    doc = _core(_judged({"tcm": _leg("fail")}, size={"kernel_text_bytes": [1000, bad], "delta_bytes": bad}))
    assert doc["extras"]["code_size"] == {"kernel_text_bytes": [1000, None], "delta_bytes": None}
    size = next(m for m in doc["metrics"] if m["name"] == "code_bytes")
    assert (size["baseline"], size["candidate"], size["ratio"]) == (1000, None, None)


@pytest.mark.parametrize("facts", [{}, {"tester": None, "toolchains": None}, {"toolchains": {"gcc": None}}])
def test_unknown_facts(facts: dict) -> None:
    doc = _core(_judged({"tcm": _leg("fail")}), facts=facts)
    assert doc["judge"]["commit"] is None and doc["legs"][0]["settings"]["toolchain_version"] is None


@pytest.mark.parametrize("given, threshold", [(None, 0.005), (0.0, 0.0), (0.02, 0.02)])
def test_threshold(given, threshold: float) -> None:
    assert _core(_judged({"tcm": _leg("fail")}), _spec(min_score=given))["decision"]["threshold"] == threshold


def test_hidden_ids_stay_out(tmp_path: Path) -> None:
    case = {"family": "depthwise", "timed_symbol": "arm_fn", "touched": True, "speedup": 0.5, "tolerance_fraction": None}
    report = {
        "verdict": "fail", "score": -0.2, "board": "b", "candidate": ["s1"], "baseline": ["s0"],
        "families": {"depthwise": {"cases": 2, "geomean_speedup": 0.8, "band_pct": 1.0}},
        "settings": {"case_gate": "touched"}, "subscores": None,
        "cases": [{**case, "case_id": "public1"}, {**case, "case_id": HIDDEN, "hidden": True}],
        "failures": [{"kind": "regression", "case_id": HIDDEN, "reason": f"{HIDDEN} slower"}],
    }
    text = json.dumps(_core(_judged({"tcm": verdict_from(report, {HIDDEN}, tmp_path)})))
    assert HIDDEN not in text and "public1" in text and "arm_fn" in text


def test_reason_is_fixed_text() -> None:
    doc = _core(_judged({"tcm": {"verdict": "refused", "stage": "check", "reason": "Source/a.c: over 9 bytes"}}))
    assert doc["reason"] == doc["legs"][0]["reason"] == "Candidate check did not finish"
    # The agent sees this text today.
    assert doc["extras"]["legs"]["tcm"]["reason"] == "Source/a.c: over 9 bytes"


# --- schema -----------------------------------------------------------------------------


def _other_judge() -> dict:
    """A judge that measures energy."""
    return {
        "schema": "judge-verdict", "schema_version": 1, "status": "fail", "exit_code": 1, "stage": "meter",
        "source": "candidate", "reason": "Uses more energy",
        "judge": {"name": "energy", "version": "1", "commit": None},
        "decision": {"metric": "energy_uj", "direction": "lower", "threshold": 0.98, "rule": "less energy"},
        "legs": [{"name": "kws", "status": "fail", "stage": "meter", "reason": "Uses more energy",
                  "rule": {"correctness": "same top-1"}, "settings": {"clock": "hp"}}],
        "metrics": [{"name": "energy_uj", "leg": "kws", "group": None, "unit": "uJ", "candidate": 9.5, "baseline": 9.0,
                     "ratio": 1.06, "noise_band_pct": None, "direction": "lower"}],
        "inputs": {"model": "x"}, "extras": {"any": 1}}


def test_schema_fits_other_judges() -> None:
    Draft202012Validator.check_schema(SCHEMA)
    _valid(_other_judge())


@pytest.mark.parametrize("over", [
    {"extra": 1}, {"exit_code": 0}, {"status": "pass"}, {"status": "pass", "exit_code": 0}, {"reason": None},
    {"source": None}, {"stage": None}, {"reason": ""}, {"status": "rejected", "exit_code": 3}, {"extras": None},
])
def test_schema_rejects(over: dict) -> None:
    assert not Draft202012Validator(SCHEMA).is_valid({**_other_judge(), **over})


@pytest.mark.parametrize("key", SCHEMA["properties"])
def test_schema_needs_every_key(key: str) -> None:
    assert not Draft202012Validator(SCHEMA).is_valid({k: v for k, v in _other_judge().items() if k != key})
