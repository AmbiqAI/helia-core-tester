"""Leg rules: merge, gating and views."""

from __future__ import annotations

import pytest

from helia_core_tester.judge.legs import CASE_COLUMNS, gate_leg, is_infra, leg_view, merge_legs, skip_reason
from helia_core_tester.tests.judge_helpers import _case, make_spec


@pytest.mark.parametrize("legs, wanted, overall", [
    ({"tcm": {"verdict": "pass"}, "mram": {"verdict": "pass"}}, ("tcm", "mram"), "pass"),
    ({"tcm": {"verdict": "pass"}, "mram": {"verdict": "fail"}}, ("tcm", "mram"), "fail"),
    ({"tcm": {"verdict": "no_gain"}, "mram": {"verdict": "pass"}}, ("tcm", "mram"), "no_gain"),
    ({"tcm": {"verdict": "rejected", "stage": "check"}}, ("tcm", "mram"), "rejected"),
    ({"tcm": {"verdict": "pass"}}, ("tcm", "mram"), "error"),
    ({"tcm": {"verdict": "weird"}}, ("tcm",), "error"),
    ({"tcm": {"verdict": "no_gain"}, "mram": {"verdict": "skipped"}}, ("tcm", "mram"), "no_gain"),
    ({"tcm": {"verdict": "pass"}, "mram": {"verdict": "skipped"}}, ("tcm", "mram"), "error"),
])
def test_merge_legs(legs, wanted, overall) -> None:
    assert merge_legs(legs, wanted) == overall


def test_is_infra() -> None:
    assert is_infra(None)
    assert not is_infra({"verdict": "error", "stage": "run"})
    assert is_infra({"verdict": "refused", "stage": "tester"})
    assert not is_infra({"verdict": "refused", "stage": "check"})
    assert not is_infra({"verdict": "fail", "stage": "score"})


def test_leg_view_compact() -> None:
    cases = [_case(f"t{i}", True, 100 * i, 1.1) for i in range(1, 13)]
    cases += [_case("u1", False, 50, 0.97), _case("u2", False, 60, 1.02)]
    hints = [{"case_id": c["case_id"], "diagnosis": "x"} for c in cases]
    verdict = {"verdict": "pass", "stage": "score", "score": 0.1, "cases": cases, "hints": hints, "extra": "dropped",
               "families": {"depthwise": {"cases": 12, "geomean_speedup": 1.1, "weight": 9}}}
    view = leg_view(verdict, hints=True)
    assert [row[0] for row in view["cases"]] == [f"t{i}" for i in range(1, 13)]
    assert view["untouched_cases"] == {"count": 2, "speedup_min": 0.97, "speedup_max": 1.02}
    assert [h["case_id"] for h in view["hints"]] == [f"t{i}" for i in range(12, 2, -1)]
    assert "extra" not in view and view["families"] == {"depthwise": {
        "cases": 12, "geomean_speedup": 1.1, "regression": None, "untouched_cases": None, "untouched_geomean": None}}
    assert "hints" not in leg_view(verdict, hints=False)


def test_leg_view_keeps_tolerance_fraction() -> None:
    case = {**_case("t1", True, 100, 1.1), "tolerance_fraction": 0.42}
    view = leg_view({"verdict": "pass", "stage": "score", "cases": [case], "tolerance_fraction": 0.42}, hints=False)
    assert view["tolerance_fraction"] == 0.42
    assert dict(zip(CASE_COLUMNS, view["cases"][0]))["tolerance_fraction"] == 0.42


def test_leg_view_cycles_per_op() -> None:
    case = {**_case("t1", True, 100, 1.1), "cycles_per_mac_candidate": None, "cycles_per_op_candidate": 7.5}
    view = leg_view({"verdict": "pass", "stage": "score", "cases": [case]}, hints=False)
    assert dict(zip(CASE_COLUMNS, view["cases"][0]))["cycles_per_unit"] == 7.5


def test_sram_leg_without_mram_gates_on_tcm() -> None:
    runs = make_spec(legs=["tcm", "sram"]).runs
    assert gate_leg(runs[1], runs) == "tcm" and gate_leg(runs[0], runs) is None


@pytest.mark.parametrize("tcm, reason", [
    ({"verdict": "pass", "stage": "score"}, None),
    ({"verdict": "no_gain", "stage": "score"}, "tcm did not pass"),
    ({"verdict": "fail", "stage": "score"}, "tcm was fail"),
    # Stopped before scoring.
    ({"verdict": "pass", "stage": "run"}, "tcm was pass"),
    ({"verdict": "skipped", "reason": "x"}, "tcm did not pass"),
])
def test_skip_reason(tcm: dict, reason: str | None) -> None:
    runs = make_spec().runs
    assert skip_reason(runs[1], {"tcm": tcm}, runs) == reason
