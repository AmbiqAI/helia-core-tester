"""Render the agent prompt from config and baseline facts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from helia_core_tester.judge.brief import _compilers, _template, render_brief

from .config import Campaign

TEMPLATE = Path(__file__).with_name("prompt.md.j2")


def _patch_files(diff: bytes) -> list[str]:
    found = re.findall(rb"^\+\+\+ \S*?((?:Source|Include)/\S+)", diff, flags=re.M)
    return sorted({f.decode(errors="replace") for f in found})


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
