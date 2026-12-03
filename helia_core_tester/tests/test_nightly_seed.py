"""Hardware Nightly: every leg of one run draws its cases from one seed, even across UTC midnight."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_the_workflow_fixes_the_seed_once_for_every_leg() -> None:
    jobs = yaml.safe_load((ROOT / ".github/workflows/hardware-nightly.yml").read_text())["jobs"]
    run = jobs["run"]
    assert run["needs"] == "plan" and "date" in jobs["plan"]["outputs"]
    assert run["env"]["HCT_NIGHTLY_SEED"] == "${{ needs.plan.outputs.date }}"
    legs = [step for step in run["steps"] if "nightly_leg.sh" in step.get("run", "")]
    assert len(legs) >= 2
    assert not [step["name"] for step in legs if "HCT_NIGHTLY_SEED" in step.get("env", {}) or "HCT_NIGHTLY_SEED" in step["run"]]


@pytest.mark.parametrize("seed, want", [("20261203", "20261203"), (None, "19990101"), ("", "19990101")])
def test_a_leg_passes_the_run_seed_and_only_falls_back_to_the_date(seed, want, tmp_path) -> None:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    args = tmp_path / "args"
    for name, body in {
        "uv": f'if [ "$2" = python ]; then echo dwt; else echo "$@" > "{args}"; fi',
        "jq": "echo 1",
        "date": "echo 19990101",
    }.items():
        (stubs / name).write_text(f"#!/bin/sh\n{body}\n")
        (stubs / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("HCT_NIGHTLY")}
    env.update(PATH=f"{stubs}{os.pathsep}{env['PATH']}", HPX_BOARD="b", HCT_NIGHTLY_SUITE="int", HCT_NIGHTLY_PMU="all")
    if seed is not None:
        env["HCT_NIGHTLY_SEED"] = seed
    subprocess.run(["bash", str(ROOT / "scripts/nightly_leg.sh"), "s", str(tmp_path / "b"), str(tmp_path / "o.json")],
                   env=env, check=True, capture_output=True, text=True, timeout=60)
    assert args.read_text().split()[-2:] == ["--seed", want]
