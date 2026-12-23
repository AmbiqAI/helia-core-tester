"""Kernel results as a judge-verdict document."""

from __future__ import annotations

import math
from typing import Any, Optional

from helia_core_tester import __version__
from helia_core_tester.agent_loop.judge import Judged
from helia_core_tester.agent_loop.legs import ORDER, SKIPPED, eval_view, merge_legs, skipped
from helia_core_tester.hardware.candidate_eval import VERDICT_EXITS
from helia_core_tester.hardware.score import DEFAULT_MIN_SCORE

from .spec import JudgeSpec, Leg

REASON_CHARS = 200
# Native verdicts the core renames.
STATUS = {"rejected": "refused", "not_comparable": "refused"}
# Short fixed text; extras keep the original.
REASONS = {
    ("fail", "score"): "Output or speed checks failed",
    ("no_gain", "score"): "Score does not beat the threshold",
    ("not_comparable", "score"): "Runs are not comparable",
    ("rejected", "check"): "Candidate broke a check rule",
    ("rejected", "objects"): "Built code broke a check rule",
    ("refused", "tester"): "Tester is dirty or unknown",
    ("refused", "baseline"): "Baseline is unusable",
    ("refused", "check"): "Candidate check did not finish",
    ("refused", "run"): "Board run was refused",
    ("refused", "score"): "Candidate run lost cases",
    ("error", "run"): "Board run failed",
    ("error", "eval"): "Candidate eval crashed",
    ("error", "board"): "Board busy or eval failed",
}


def judge_identity(commit: Optional[str]) -> dict[str, Any]:
    """Name, version and commit of this judge."""
    return {"name": "hct-kernel", "version": __version__, "commit": commit}


def short_reason(reason: str) -> str:
    """One line, cut to fit."""
    return " ".join(reason.split())[:REASON_CHARS] or "Judge gave no reason"


def _finite(value: Any) -> Any:
    """Copy with NaN and Infinity as null."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _leg_result(verdict: Optional[dict], infra: bool) -> dict[str, Any]:
    """Core status, stage and reason."""
    if verdict is None and infra:
        return {"status": SKIPPED, "stage": None, "reason": "An earlier leg stopped the eval"}
    verdict = verdict or {}
    native, stage, reason = (verdict.get(k) for k in ("verdict", "stage", "reason"))
    if native == SKIPPED:
        return {"status": SKIPPED, "stage": None, "reason": reason or "Leg was not run"}
    if native not in ORDER:
        return {"status": "error", "stage": stage or "board", "reason": "Leg gave no known verdict"}
    if native == "pass":
        reason = None
    # Run reasons only name exit or time.
    elif stage != "run" or not reason:
        reason = REASONS.get((native, stage), f"Leg verdict was {native}")
    return {"status": STATUS.get(native, native), "stage": stage or "board", "reason": reason}


def check_result(checked: dict[str, Any], spec: JudgeSpec) -> dict[str, Any]:
    """Why the candidate never reached a board."""
    check, build = checked.get("check") or {}, checked.get("build")
    if check.get("ok"):
        builds = build if len(spec.toolchains) > 1 else {spec.toolchains[0]: build}
        failed = [name for name in spec.toolchains if builds.get(name) != "ok"]
        return {"status": "refused", "stage": "build", "reason": f"Build failed: {', '.join(failed)}"}
    if build == "timed out":
        reason = "Check or build timed out"
    else:
        reason = REASONS["refused" if check.get("error") else "rejected", "check"]
    return {"status": "refused", "stage": "check", "reason": reason}


def _overall(judged: Judged, spec: JudgeSpec) -> dict[str, Any]:
    """The worst leg's result, or the check's."""
    if not judged.ok:
        return check_result(judged.checked, spec)
    worst = merge_legs(judged.legs, spec.leg_names)
    if worst == "pass":
        return {"status": "pass", "stage": None, "reason": None}
    for verdict in judged.legs.values():
        native = (verdict or {}).get("verdict")
        if verdict is not None and not skipped(verdict) and (native if native in ORDER else "error") == worst:
            return _leg_result(verdict, judged.infra)
    return {"status": "error", "stage": "run", "reason": "Not every leg ran"}


def _leg_entry(leg: Leg, judged: Judged, spec: JudgeSpec, facts: dict[str, Any]) -> dict[str, Any]:
    verdict = judged.legs.get(leg.name)
    if judged.ok:
        result = _leg_result(verdict, judged.infra)
    else:
        result = {"status": SKIPPED, "stage": None, "reason": "Candidate never reached the board"}
    compiler = (facts.get("toolchains") or {}).get(leg.toolchain) or {}
    return {
        "name": leg.name, **result,
        "rule": {"correctness": "match baseline goldens", "speed": "per-case and family noise band",
                 "repeats": spec.repeats, "case_gate": ((verdict or {}).get("case_gate") or {}).get("scope")},
        "settings": {"placement": leg.placement, "toolchain": leg.toolchain,
                     "toolchain_version": compiler.get("version"), "board": spec.board},
    }


def _metric(name: str, unit: str, *, leg: Optional[str] = None, group: Optional[str] = None,
            candidate: Optional[float] = None, baseline: Optional[float] = None, ratio: Optional[float] = None,
            band: Optional[float] = None, direction: str = "higher") -> dict[str, Any]:
    return {"name": name, "leg": leg, "group": group, "unit": unit, "candidate": candidate, "baseline": baseline,
            "ratio": ratio, "noise_band_pct": band, "direction": direction}


def _metrics(legs: dict[str, dict], size: dict[str, Any], spec: JudgeSpec) -> list[dict[str, Any]]:
    """Scores, family speedups and code bytes."""
    out = []
    for name, verdict in legs.items():
        verdict = verdict or {}
        score = verdict.get("score")
        if score is not None:
            # exp overflows past 709.
            ratio = math.exp(score) if score < 709 else None
            out.append(_metric("score", "ln_speedup", leg=name, candidate=score, baseline=0.0, ratio=ratio))
        for family, row in (verdict.get("families") or {}).items():
            # Zero or null means nothing was timed.
            if row.get("geomean_speedup"):
                out.append(_metric("geomean_speedup", "ratio", leg=name, group=family, ratio=row["geomean_speedup"],
                                   band=row.get("band_pct")))
    for toolchain in spec.toolchains:
        one = size if len(spec.toolchains) < 2 else size.get(toolchain) or {}
        if one.get("kernel_text_bytes"):
            base, cand = one["kernel_text_bytes"]
            out.append(_metric("code_bytes", "bytes", group=toolchain, candidate=cand, baseline=base,
                               ratio=cand / base if base else None, direction="lower"))
    return out


def pass_bar(spec: JudgeSpec) -> float:
    """The score every leg must beat."""
    return DEFAULT_MIN_SCORE if spec.min_score is None else spec.min_score


def _document(result: dict[str, Any], source: Optional[str], commit: Optional[str], spec: Optional[JudgeSpec],
              **parts: Any) -> dict[str, Any]:
    """The judge-verdict v1 shape."""
    threshold = None
    if spec is not None:
        threshold = pass_bar(spec)
    return _finite({
        "schema": "judge-verdict", "schema_version": 1, "status": result["status"],
        "exit_code": VERDICT_EXITS[result["status"]], "stage": result["stage"], "source": source,
        "reason": result["reason"], "judge": judge_identity(commit),
        "decision": {"metric": "score", "direction": "higher", "threshold": threshold,
                     "rule": "every leg passes; each leg's score beats threshold"},
        "legs": [], "metrics": [], "inputs": {}, "extras": {}, **parts,
    })


def kernel_core(judged: Judged, spec: JudgeSpec, facts: dict[str, Any]) -> dict[str, Any]:
    """The verdict on one judged candidate."""
    result = _overall(judged, spec)
    source = None if result["status"] == "pass" else "infra" if judged.infra else "candidate"
    # No free scores from earlier legs.
    legs = {} if judged.infra else _finite(judged.legs)
    extras = {"kind": "hct.kernel_eval", "verdict": judged.overall, **eval_view(legs, spec.runs, judged.size),
              "attempts": judged.attempts}
    if not judged.ok:
        extras |= {key: judged.checked[key] for key in ("check", "build") if key in judged.checked}
    return _document(
        result, source, (facts.get("tester") or {}).get("commit"), spec,
        legs=[_leg_entry(leg, judged, spec, facts) for leg in spec.runs],
        metrics=[] if judged.infra else _metrics(legs, judged.size, spec), extras=extras,
    )


def unjudged_core(status: str, stage: str, reason: str, commit: Optional[str],
                  spec: Optional[JudgeSpec] = None) -> dict[str, Any]:
    """The verdict when nothing was judged."""
    return _document({"status": status, "stage": stage, "reason": short_reason(reason)}, "infra", commit, spec)
