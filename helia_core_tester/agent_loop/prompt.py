"""Render the agent prompt from config and baseline facts."""

from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import jinja2

from helia_core_tester.hardware.boards import resolve_board
from helia_core_tester.hardware.candidate_check import FROZEN_FILES
from helia_core_tester.hardware.candidate_eval import read_baseline
from helia_core_tester.hardware.pmu_explain import classify_route, load_ceilings
from helia_core_tester.hardware.score import load_bundle
from helia_core_tester.judge.verdict import pass_bar

from .config import AnySpec, Campaign
from .judge import EDIT_TREES, READ_DENY
from .legs import gate_leg

TEMPLATE = Path(__file__).with_name("prompt.md.j2")
BRIEF_TEMPLATE = Path(__file__).parents[1] / "judge" / "brief.md.j2"
LEG_TEXT = {
    "tcm": "all operands in tightly coupled memory, no cache. Pure compute.",
    "mram": ("weights in MRAM behind the data cache, cache cold before each call. "
             "This is how models deploy; memory access order and tiling show here."),
    "sram": ("weights in MRAM and activations and scratch in SRAM, both behind the data cache, "
             "cold before each call. Most deployments keep activations here: a loop order that "
             "re-reads an activation after the cache has evicted it pays a refill each time."),
}
TOOLCHAIN_TEXT = {"gcc": " Built with gcc.", "atfe": " Built with ATfE clang."}
# The route facts callers see.
ROUTE_KEYS = ("timed", "inner", "cases", "median", "best", "ceiling")
# Section headings, in the joined text only.
TITLES = {"legs": "Eval legs:\n", "verdict": "Verdict fields, under `extras` in `judge eval` output:\n",
          "notes": "More rules, and results under `extras`:\n"}
# Spaced, lowercase op names.
OP_TEXT = {"DepthwiseConv": "depthwise convolution", "Convolve": "convolution", "FullyConnected": "fully connected",
           "TransposeConv": "transpose convolution", "Softmax": "softmax",
           "LSTMUnidirectional": "unidirectional LSTM"}


def _number(raw: Any) -> Optional[float]:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if 0 < value < math.inf else None


def _ceiling(symbol: str, cpu: str) -> Optional[dict]:
    op, dtype = classify_route(symbol)
    entry = ((load_ceilings()["cpus"].get(cpu) or {}).get("ops", {}).get(op) or {}).get(dtype)
    if not entry:
        return None
    return dict(entry, key=f"{op} {dtype}", cycles=entry.get("cycles_per_mac", entry.get("cycles_per_op")))


def _per_unit(row: dict) -> Optional[float]:
    """Cycles per MAC, else per op."""
    return _number(row.get("cycles_per_mac")) or _number(row.get("cycles_per_op"))


def route_facts(rows: list[dict], cpu: str) -> list[dict[str, Any]]:
    """Per route: cases, median and best cycles/MAC or op."""
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        if row.get("hidden") == "true":
            continue
        key = (row.get("timed_symbol") or "?", row.get("inner_symbol") or "")
        counts[key] += 1
        if (cpm := _per_unit(row)) is not None:
            groups[key].append(cpm)
    out = []
    for (timed, inner), n in counts.items():
        cpms = groups[(timed, inner)]
        ceiling = _ceiling(inner or timed, cpu)
        out.append({
            "timed": timed, "inner": inner, "cases": n,
            "median": round(statistics.median(cpms), 2) if cpms else None,
            "best": round(min(cpms), 2) if cpms else None,
            "ceiling": ceiling["cycles"] if ceiling else None,
            "basis": f"{ceiling['key']}: {ceiling.get('basis')}" if ceiling else None,
            "ceiling_text": f"{ceiling['cycles']} ({ceiling['key']})" if ceiling else None,
            "weight": sum(cpms),
        })
    return sorted(out, key=lambda r: -r["weight"])


def baseline_rows(baseline: Path) -> list[dict]:
    """The first baseline run's case rows."""
    first = read_baseline(baseline)["sessions"][0]
    return list(load_bundle(baseline / "bundles" / first).rows.values())


def _patch_files(diff: bytes) -> list[str]:
    found = re.findall(rb"^\+\+\+ \S*?((?:Source|Include)/\S+)", diff, flags=re.M)
    return sorted({f.decode(errors="replace") for f in found})


def _gates(campaign: AnySpec) -> list[list[str]]:
    """[earlier, later] placements; one compiler shows all."""
    runs = [r for r in campaign.runs if r.toolchain == campaign.toolchains[0]]
    names = {r.name: r.placement for r in runs}
    return [[names[gate], r.placement] for r in runs if (gate := gate_leg(r, campaign.runs))]


def brief_facts(spec: AnySpec, rows: list[dict]) -> dict[str, Any]:
    """Facts for the text; hidden rows only counted."""
    board = resolve_board(spec.board)
    public = [r for r in rows if r.get("hidden") != "true"]
    cpms = [c for r in public if (c := _per_unit(r)) is not None]
    cpu_text = board.cpu.replace("cortex-m", "Cortex-M")
    extra = ["Helium/MVE"] if board.has_mve else []
    if board.cpu == "cortex-m55":
        extra.append("dual-beat")
    return {
        "op": spec.op, "dtype": spec.dtype, "op_text": OP_TEXT.get(spec.op, spec.op), "cpu": cpu_text,
        "cpu_text": f"{cpu_text} (Ambiq {board.soc}{', ' + ', '.join(extra) if extra else ''})",
        "has_mve": board.has_mve, "base_ref": spec.base_ref,
        "public_cases": len(public), "hidden_cases": len(rows) - len(public),
        "unit": "MAC" if any(_number(r.get("cycles_per_mac")) for r in public) else "op",
        "median": round(statistics.median(cpms), 2) if cpms else None,
        "routes": route_facts(rows, board.cpu),
        "legs": [asdict(leg) for leg in spec.runs], "gates": _gates(spec), "toolchains": list(spec.toolchains),
        "min_score": pass_bar(spec), "frozen_files": list(FROZEN_FILES),
        "edit_paths": [f"{tree}/" for tree in EDIT_TREES], "read_deny": [f"{tree}/" for tree in READ_DENY],
    }


def _template(path: Path) -> jinja2.Template:
    env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True, autoescape=False)
    return env.from_string(path.read_text(encoding="utf-8"))


def _compilers(spec: AnySpec) -> dict[str, Any]:
    """Compiler names both templates use."""
    many = len(spec.toolchains) > 1
    return {"toolchains": spec.toolchains if many else (), "has_atfe": "atfe" in spec.toolchains}


def render_brief(spec: AnySpec, rows: list[dict]) -> dict[str, Any]:
    """Text, its sections, and the facts behind them."""
    facts, compilers = brief_facts(spec, rows), _compilers(spec)
    routes = facts["routes"]
    named = any(compilers.values())
    template = _template(BRIEF_TEMPLATE)
    context = template.new_context({
        **facts, **compilers, "dtype_lower": spec.dtype.lower(), "is_depthwise": spec.op == "DepthwiseConv",
        "ceilings": ", ".join(sorted({r["ceiling_text"] for r in routes if r["ceiling_text"]})),
        "bases": sorted({r["basis"] for r in routes if r["basis"]}), "first_leg": spec.runs[0].name,
        # Odd bars have no useful percentage.
        "min_gain_pct": f"{math.expm1(bar) * 100:.2g}" if 0 < (bar := facts["min_score"]) < 1 else "",
        "legs": [{"name": leg.name, "text": LEG_TEXT[leg.placement] + (TOOLCHAIN_TEXT[leg.toolchain] if named else "")}
                 for leg in spec.runs],
    })
    sections = {name: "".join(block(context)).strip("\n") for name, block in template.blocks.items()}
    text = "\n\n".join(TITLES.get(name, "") + section for name, section in sections.items()) + "\n"
    return {"text": text, "sections": sections,
            "facts": {**facts, "routes": [{key: r[key] for key in ROUTE_KEYS} for r in routes]}}


def render_prompt(campaign: Campaign, rows: list[dict], paths: dict[str, Path],
                  start_diff: Optional[bytes] = None) -> str:
    """Fill the template; paths has submit, check, disasm, results."""
    brief, start = render_brief(campaign, rows), None
    if start_diff is not None:
        start = {"files": _patch_files(start_diff), "lines": start_diff.count(b"\n"), "notes": campaign.start_notes}
    return _template(TEMPLATE).render(
        brief=brief["sections"], base_ref=campaign.base_ref, cpu=brief["facts"]["cpu"],
        has_mve=brief["facts"]["has_mve"], **_compilers(campaign),
        evals=campaign.evals, size_evals=campaign.size_budget, start=start, **{k: str(v) for k, v in paths.items()},
    )
