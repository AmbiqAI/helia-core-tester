"""Campaign YAML: what to optimize, where, and the limits."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Union

from helia_core_tester.hardware.toolchain import DEFAULT_TOOLCHAIN
# ConfigError and Leg are re-exported.
from helia_core_tester.judge.spec import (  # noqa: F401
    SPEC_KEYS, ConfigError, JudgeSpec, Leg, LegRuns, _at_least, _keys, _path, json_values, parse_spec, read_yaml,
)

# Agent Bash cap 600 s, less margin.
MAX_DEADLINE_S = 570


@dataclass(frozen=True)
class Campaign(LegRuns):
    """One validated campaign."""

    name: str
    board: str
    op: str
    dtype: str
    kernels_repo: Path
    base_ref: str
    secrets_dir: Path
    legs: tuple[str, ...] = JudgeSpec.legs
    case_ids: tuple[str, ...] = JudgeSpec.case_ids
    bench_id: str = JudgeSpec.bench_id
    evals: int = 12
    cost_usd: float = 25.0
    model: str = "claude-opus-5-5"
    hidden_shapes: int = JudgeSpec.hidden_shapes
    repeats: int = JudgeSpec.repeats
    start_patch: Optional[Path] = None
    start_notes: str = ""
    min_score: Optional[float] = JudgeSpec.min_score
    lock_timeout_s: int = JudgeSpec.lock_timeout_s
    eval_timeout_s: int = JudgeSpec.eval_timeout_s
    # Under the agent's 10 min Bash cap.
    submit_deadline_s: int = 540
    retries: int = JudgeSpec.retries
    max_infra_errors: int = 5
    toolchains: tuple[str, ...] = JudgeSpec.toolchains
    # None means a third of evals.
    size_evals: Optional[int] = None

    @property
    def size_budget(self) -> int:
        """Evals reserved for the size phase."""
        return round(self.evals / 3) if self.size_evals is None else self.size_evals

    def to_json(self) -> dict[str, Any]:
        out = asdict(self)
        # gcc-only files stay unchanged.
        if self.toolchains == (DEFAULT_TOOLCHAIN,):
            del out["toolchains"]
        if self.size_evals is None:
            del out["size_evals"]
        return json_values(out)

    def spec(self) -> JudgeSpec:
        """The judge's part of this campaign."""
        return JudgeSpec(**{key: getattr(self, key) for key in JudgeSpec.__dataclass_fields__})


# What the shared judge helpers accept.
AnySpec = Union[Campaign, JudgeSpec]

# Copied as is when present.
_PLAIN = ("evals", "model", "submit_deadline_s", "max_infra_errors", "size_evals")
DEFAULTS = Campaign.__dataclass_fields__
# YAML key -> (type, required).
_TOP = {
    **SPEC_KEYS, "evals": (int, False), "cost_usd": ((int, float), False), "model": (str, False),
    "start_patch": (str, False), "start_notes": (str, False), "secrets_dir": (str, True),
    "submit_deadline_s": (int, False), "max_infra_errors": (int, False), "size_evals": (int, False),
}


def parse_campaign(data: Any, base: Path) -> Campaign:
    """Validate a loaded YAML mapping."""
    top = _keys(data, _TOP, "campaign")
    spec = parse_spec({k: v for k, v in top.items() if k in SPEC_KEYS}, base, "campaign")
    if top.get("submit_deadline_s", 0) > MAX_DEADLINE_S:
        raise ConfigError(f"submit_deadline_s: at most {MAX_DEADLINE_S}")
    for key, low in (("evals", 1), ("submit_deadline_s", 120), ("max_infra_errors", 1), ("size_evals", 0)):
        _at_least(top, key, low)
    if top.get("size_evals", 0) >= top.get("evals", DEFAULTS["evals"].default):
        raise ConfigError("size_evals: must be < evals")
    cost = float(top.get("cost_usd", DEFAULTS["cost_usd"].default))
    if not math.isfinite(cost) or cost <= 0:
        raise ConfigError("cost_usd: must be positive")
    return Campaign(
        **vars(spec), secrets_dir=_path(top["secrets_dir"], base), cost_usd=cost,
        start_patch=_path(top["start_patch"], base) if top.get("start_patch") else None,
        start_notes=top.get("start_notes", "").strip(), **{key: top[key] for key in _PLAIN if key in top},
    )


def load_campaign(path: Path) -> Campaign:
    """Read and validate a campaign YAML."""
    return parse_campaign(read_yaml(path), path.resolve().parent)


def from_json(data: dict) -> Campaign:
    """Campaign saved in a workspace."""
    paths = ("kernels_repo", "secrets_dir", "start_patch")
    fixed = {k: (Path(v) if k in paths and v else v) for k, v in data.items()}
    fixed["legs"], fixed["case_ids"] = tuple(fixed["legs"]), tuple(fixed["case_ids"])
    fixed["toolchains"] = tuple(fixed.get("toolchains") or (DEFAULT_TOOLCHAIN,))
    return Campaign(**fixed)
