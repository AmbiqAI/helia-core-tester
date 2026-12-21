"""Eval ledger, passing picks and agent view."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Optional

from helia_core_tester.hardware.candidate_eval import EXIT_ERROR, VERDICT_EXITS

from .config import Leg
from .legs import CASE_COLUMNS, family_geomeans, leg_view, size_deltas, skipped, toolchain_gains, toolchain_names

EXIT_BUDGET = 6


class Ledger:
    """ledger/: counter, rows and per-eval files."""

    def __init__(self, root: Path):
        self.root = root
        self.rows_path = root / "ledger.jsonl"
        self.counter = root / "next_id"

    def next_id(self) -> str:
        """Take the next id; call under the lock."""
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            n = int(self.counter.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            n = 1
        self.counter.write_text(f"{n + 1}\n", encoding="utf-8")
        return f"{n:03d}"

    def rows(self) -> list[dict]:
        try:
            lines = self.rows_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [json.loads(line) for line in lines if line.strip()]

    def append(self, row: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.rows_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def charged(self) -> int:
        return sum(1 for row in self.rows() if row.get("charged"))

    def infra_streak(self) -> int:
        """Infra rows since the last other row."""
        streak = 0
        for row in reversed(self.rows()):
            if not row.get("infra"):
                break
            streak += 1
        return streak


def diff_digest(diff: bytes) -> dict[str, Any]:
    return {"diff_sha": hashlib.sha256(diff).hexdigest()[:12], "diff_lines": diff.count(b"\n")}


def ledger_row(eid: str, overall: str, legs: dict, *, charged: bool, infra: bool, size: dict, diff: bytes,
               attempts: dict[str, int], runs: tuple[Leg, ...] = ()) -> dict[str, Any]:
    """One JSONL row per submit."""
    row = {
        "eval": eid, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "verdict": overall, "charged": charged,
        "infra": infra, "attempts": attempts,
        "legs": {k: {**v, "geomean": {}} if skipped(v) else
                 {"verdict": v.get("verdict"), "stage": v.get("stage"), "score": v.get("score"),
                  "geomean": family_geomeans(v), "tolerance_fraction": v.get("tolerance_fraction"),
                  "hidden": v.get("hidden")} for k, v in legs.items() if v},
        "size_delta": size_deltas(size, runs), **diff_digest(diff),
    }
    gains = toolchain_gains(legs, runs, size)
    if gains:
        row["toolchains"] = gains
    return row


def row_gains(row: dict, runs: tuple[Leg, ...]) -> dict[str, dict]:
    """Geomean and bytes per toolchain."""
    if row.get("toolchains"):
        return row["toolchains"]
    means = [g for v in (row.get("legs") or {}).values() for g in (v.get("geomean") or {}).values() if g]
    return {toolchain_names(runs)[0]: {"geomean": round(statistics.geometric_mean(means), 4) if means else None,
                                       "size_delta": row.get("size_delta")}}


def _known(pick: dict) -> bool:
    return all(g.get("geomean") is not None and isinstance(g.get("size_delta"), int)
               for g in pick["toolchains"].values())


def _speed(pick: dict) -> float:
    return statistics.geometric_mean([g["geomean"] for g in pick["toolchains"].values()])


def _bytes(pick: dict) -> int:
    return sum(g["size_delta"] for g in pick["toolchains"].values())


def _dominates(a: dict, b: dict) -> bool:
    """a is no worse anywhere, better somewhere."""
    pairs = [(a["toolchains"][t], b["toolchains"][t]) for t in b["toolchains"]]
    if not all(x["geomean"] >= y["geomean"] and x["size_delta"] <= y["size_delta"] for x, y in pairs):
        return False
    return any(x["geomean"] > y["geomean"] or x["size_delta"] < y["size_delta"] for x, y in pairs)


def passing_evals(rows: list[dict], runs: tuple[Leg, ...]) -> list[dict[str, Any]]:
    """Passing evals marked fastest, smallest, pareto."""
    picks = [{"eval": r["eval"], "toolchains": row_gains(r, runs)} for r in rows if r.get("verdict") == "pass"]
    known = [p for p in picks if _known(p)]
    timed = [p for p in picks if all(g.get("geomean") is not None for g in p["toolchains"].values())]
    # Ties go to the earlier eval.
    fastest = max(timed, key=_speed, default=None)
    smallest = min(known, key=_bytes, default=None)
    for pick in picks:
        pick["fastest"], pick["smallest"] = pick is fastest, pick is smallest
        pick["pareto"] = pick in known and not any(_dominates(q, pick) for q in known)
    return picks


def pick_text(pick: dict) -> str:
    """2.78x / 3.42x at +3,088 B / +2,154 B"""
    gains = pick["toolchains"].values()
    speeds = " / ".join(f"{g['geomean']:.2f}x" for g in gains)
    sizes = " / ".join((f"{g['size_delta']:+,}" if isinstance(g.get("size_delta"), int) else "?") + " B" for g in gains)
    return f"{speeds} at {sizes}"


def _evals(n: int) -> str:
    return f"{n} eval{'' if n == 1 else 's'}"


def size_phase(evals_left: int, size_evals: int) -> bool:
    """Whether the size phase has begun."""
    return 0 < size_evals and evals_left <= size_evals


def phase_count(evals_left: int, size_evals: int) -> str:
    """(2 evals until size phase)"""
    if size_evals and evals_left > size_evals:
        return f"({_evals(evals_left - size_evals)} until size phase)"
    return f"({_evals(evals_left)} left)"


def phase_text(evals_left: int, size_evals: int) -> str:
    """size phase (4 evals left)"""
    name = "size" if size_phase(evals_left, size_evals) else "speed"
    return f"{name} phase {phase_count(evals_left, size_evals)}"


def next_note(picks: list[dict], evals_left: int, size_evals: int, passed: bool) -> Optional[str]:
    """Name the phase and the reference pass."""
    fastest = next((p for p in picks if p["fastest"]), None)
    smallest = next((p for p in picks if p["smallest"]), None)
    shrink = size_phase(evals_left, size_evals)
    if fastest is None or evals_left <= 0 or not (passed or shrink):
        return None
    head = f"next: {'shrink code' if shrink else 'keep chasing speed'} {phase_count(evals_left, size_evals)}"
    note = f"{head}; fastest pass {fastest['eval']} {pick_text(fastest)}"
    # Skip a smallest that saves nothing.
    if shrink and smallest is not None and (not _known(fastest) or _bytes(smallest) < _bytes(fastest)):
        note += f"; smallest pass {smallest['eval']} {pick_text(smallest)}"
    return note


def agent_view(overall: str, legs: dict, *, evals_left: int, size: dict, runs: tuple[Leg, ...],
               note: Optional[str] = None, next_step: Optional[str] = None) -> dict[str, Any]:
    """What submit prints for the agent."""
    out: dict[str, Any] = {"verdict": overall, "exit_code": VERDICT_EXITS.get(overall, EXIT_ERROR), "evals_left": evals_left}
    if note:
        out["note"] = note
    if next_step:
        out["next"] = next_step
    out["code_size"] = size
    gains = toolchain_gains(legs, runs, size)
    if gains:
        out["toolchains"] = gains
    out["cases_columns"] = CASE_COLUMNS
    out["legs"] = {k: leg_view(v, hints=(k == runs[0].name)) for k, v in legs.items() if v}
    return out
