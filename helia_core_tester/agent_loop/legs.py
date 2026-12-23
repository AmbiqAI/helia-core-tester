"""Leg rules: locks, gating, merge and views."""

from __future__ import annotations

import fcntl
import statistics
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from helia_core_tester.hardware.nsx_app import PLACEMENTS

from .config import Leg

# Worst first; unknown counts as error.
ORDER = ("error", "rejected", "refused", "not_comparable", "fail", "no_gain", "pass")
# Stages the agent cannot cause.
INFRA_STAGES = ("tester", "baseline")
CASE_COLUMNS = ["case_id", "baseline_cycles", "candidate_cycles", "speedup", "band_pct", "cycles_per_unit",
                "tolerance_fraction"]
TOP_HINTS = 10
# A leg the judge did not run.
SKIPPED = "skipped"
# Verdicts later legs can still worsen.
OPEN_VERDICTS = ORDER[ORDER.index("no_gain"):]


class LockBusy(Exception):
    """The lock stayed held past the deadline."""


LOCK_POLL_S = 0.5
# Board runs keep these if we die.
HELD_LOCKS: set[int] = set()


@contextmanager
def file_lock(path: Path, deadline: Optional[float] = None) -> Iterator[int]:
    """Hold an exclusive flock; yields its descriptor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if deadline is not None else 0))
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise LockBusy(str(path)) from None
                time.sleep(LOCK_POLL_S)
        HELD_LOCKS.add(handle.fileno())
        try:
            yield handle.fileno()
        finally:
            HELD_LOCKS.discard(handle.fileno())
            fcntl.flock(handle, fcntl.LOCK_UN)


def is_infra(verdict: Optional[dict]) -> bool:
    """No verdict, or a setup refusal."""
    if not isinstance(verdict, dict) or not verdict.get("verdict"):
        return True
    return verdict["verdict"] == "refused" and verdict.get("stage") in INFRA_STAGES


def skipped(verdict: Optional[dict]) -> bool:
    return isinstance(verdict, dict) and verdict.get("verdict") == SKIPPED


def skip_reason(leg: Leg, legs: dict[str, dict], runs: tuple[Leg, ...]) -> Optional[str]:
    """Why this leg need not run."""
    for name, verdict in legs.items():
        # Fail or worse settles the eval.
        if not skipped(verdict) and (not scored(verdict) or verdict.get("verdict") not in OPEN_VERDICTS):
            return f"{name} was {verdict.get('verdict')}"
    gate = gate_leg(leg, runs)
    if gate in legs and legs[gate].get("verdict") != "pass":
        return f"{gate} did not pass"
    return None


def gate_leg(leg: Leg, runs: tuple[Leg, ...]) -> Optional[str]:
    """Same compiler's leg one placement earlier."""
    rank = PLACEMENTS.index
    earlier = [r for r in runs if r.toolchain == leg.toolchain and rank(r.placement) < rank(leg.placement)]
    return max(earlier, key=lambda r: rank(r.placement)).name if earlier else None


def merge_legs(legs: dict[str, Optional[dict]], wanted: tuple[str, ...]) -> str:
    """Worst run leg wins; pass needs every leg."""
    run = [v for v in legs.values() if v is not None and not skipped(v)]
    verdicts = [v.get("verdict") if v.get("verdict") in ORDER else "error" for v in run]
    if not verdicts:
        return "error"
    overall = min(verdicts, key=ORDER.index)
    if overall == "pass" and any(legs.get(leg) is None or skipped(legs[leg]) for leg in wanted):
        return "error"
    return overall


def scored(verdict: Optional[dict]) -> bool:
    """The leg got as far as scoring."""
    return isinstance(verdict, dict) and verdict.get("stage") == "score"


def leg_view(v: dict, hints: bool) -> dict[str, Any]:
    """One leg, compact: touched rows only."""
    if skipped(v):
        return dict(v)
    keep = ("verdict", "stage", "reason", "findings", "failures", "score", "tolerance_fraction", "hidden")
    out = {k: v.get(k) for k in keep if v.get(k) is not None}
    fam_keys = ("cases", "geomean_speedup", "regression", "untouched_cases", "untouched_geomean")
    out["families"] = {f: {k: d.get(k) for k in fam_keys} for f, d in (v.get("families") or {}).items()}
    cases = v.get("cases") or []
    touched = [c for c in cases if c.get("touched") is not False]
    out["cases"] = [[c.get("case_id"), c.get("baseline_cycles"), c.get("candidate_cycles"),
                     round(c["speedup"], 4) if c.get("speedup") else None, c.get("band_pct"),
                     c.get("cycles_per_mac_candidate") or c.get("cycles_per_op_candidate"), c.get("tolerance_fraction")]
                    for c in touched]
    rest = [c["speedup"] for c in cases if c.get("touched") is False and c.get("speedup")]
    out["untouched_cases"] = {"count": len(rest), "speedup_min": round(min(rest), 4) if rest else None,
                              "speedup_max": round(max(rest), 4) if rest else None}
    if hints:
        # Ten slowest touched cases.
        cycles = {c.get("case_id"): c.get("candidate_cycles") or 0 for c in touched}
        top = sorted((h for h in v.get("hints") or [] if h.get("case_id") in cycles),
                     key=lambda h: -cycles[h["case_id"]])
        out["hints"] = top[:TOP_HINTS]
    return out


def family_geomeans(v: Optional[dict]) -> dict[str, Any]:
    return {f: d.get("geomean_speedup") for f, d in ((v or {}).get("families") or {}).items()}


def toolchain_names(runs: tuple[Leg, ...]) -> list[str]:
    return list(dict.fromkeys(leg.toolchain for leg in runs))


def size_deltas(size: dict, runs: tuple[Leg, ...]) -> Any:
    """Delta bytes; keyed when several toolchains."""
    if len(toolchain_names(runs)) < 2:
        return size.get("delta_bytes")
    return {name: (size.get(name) or {}).get("delta_bytes") for name in toolchain_names(runs)}


def toolchain_gains(legs: dict, runs: tuple[Leg, ...], size: dict) -> Optional[dict[str, Any]]:
    """Geomean and code bytes per toolchain."""
    if len(toolchain_names(runs)) < 2:
        return None
    deltas, out = size_deltas(size, runs), {}
    for name in toolchain_names(runs):
        means = [g for leg in runs if leg.toolchain == name for g in family_geomeans(legs.get(leg.name)).values() if g]
        out[name] = {"geomean": round(statistics.geometric_mean(means), 4) if means else None,
                     "size_delta": deltas[name]}
    return out


def eval_view(legs: dict, runs: tuple[Leg, ...], size: dict) -> dict[str, Any]:
    """Sizes, gains and legs, compact."""
    out: dict[str, Any] = {"code_size": size}
    gains = toolchain_gains(legs, runs, size)
    if gains:
        out["toolchains"] = gains
    out["cases_columns"] = CASE_COLUMNS
    out["legs"] = {k: leg_view(v, hints=(k == runs[0].name)) for k, v in legs.items() if v}
    return out
