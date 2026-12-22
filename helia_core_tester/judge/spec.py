"""Judge spec YAML: what to measure, and where."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, get_type_hints

import yaml

from helia_core_tester.hardware.boards import UnknownBoardError, resolve_board
from helia_core_tester.hardware.nsx_app import PLACEMENTS
from helia_core_tester.hardware.toolchain import DEFAULT_TOOLCHAIN, TOOLCHAINS, toolchain_spec

NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
WORD_RE = re.compile(r"[A-Za-z0-9_]+")
CASE_RE = re.compile(r"[A-Za-z0-9_.-]+")


class ConfigError(ValueError):
    """The config file is unusable."""


@dataclass(frozen=True)
class Leg:
    """One eval leg: placement and toolchain."""

    name: str
    placement: str
    toolchain: str


class LegRuns:
    """Legs from placements and toolchains."""

    legs: tuple[str, ...]
    toolchains: tuple[str, ...]

    @property
    def runs(self) -> tuple[Leg, ...]:
        """Every leg; gcc keeps bare names."""
        return tuple(Leg(p + toolchain_spec(t).dir_suffix, p, t) for t in self.toolchains for p in self.legs)

    @property
    def leg_names(self) -> tuple[str, ...]:
        return tuple(leg.name for leg in self.runs)


def json_values(data: dict[str, Any]) -> dict[str, Any]:
    """Paths as text, tuples as lists."""
    return {k: str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v for k, v in data.items()}


# Field type -> its JSON types.
_SAVED = {str: str, Path: str, int: int, Optional[float]: (int, float, type(None)), tuple[str, ...]: list}


def _saved_ok(value: Any, kind: Any) -> bool:
    """bool is an int; reject it."""
    if isinstance(value, list) and not all(isinstance(v, str) for v in value):
        return False
    return isinstance(value, kind) and not isinstance(value, bool)


@dataclass(frozen=True)
class JudgeSpec(LegRuns):
    """One validated judge spec."""

    name: str
    board: str
    op: str
    dtype: str
    kernels_repo: Path
    base_ref: str
    legs: tuple[str, ...] = ("tcm", "mram")
    case_ids: tuple[str, ...] = ()
    bench_id: str = ""
    hidden_shapes: int = 12
    repeats: int = 3
    min_score: Optional[float] = None
    lock_timeout_s: int = 600
    eval_timeout_s: int = 300
    retries: int = 1
    toolchains: tuple[str, ...] = (DEFAULT_TOOLCHAIN,)

    def to_json(self) -> dict[str, Any]:
        return json_values(asdict(self))

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> JudgeSpec:
        """Spec saved in a judge state."""
        for key, hint in get_type_hints(cls).items():
            if key in data and not _saved_ok(data[key], _SAVED[hint]):
                raise TypeError(f"{key}: wrong type")
        fixed = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
        return cls(**{**fixed, "kernels_repo": Path(fixed["kernels_repo"])})


# Copied as is when present.
_PLAIN = ("hidden_shapes", "repeats", "lock_timeout_s", "eval_timeout_s", "retries", "bench_id")
# YAML key -> (type, required).
SPEC_KEYS = {
    "name": (str, True), "board": (str, True), "bench_id": (str, False), "legs": (list, False),
    "toolchains": (list, False), "target": (dict, True), "kernels": (dict, True), "hidden_shapes": (int, False),
    "repeats": (int, False), "min_score": ((int, float), False), "lock_timeout_s": (int, False),
    "eval_timeout_s": (int, False), "retries": (int, False),
}
_TARGET = {"op": (str, True), "dtype": (str, True), "case_ids": (list, False)}
_KERNELS = {"repo": (str, True), "ref": (str, True)}


def _keys(data: Any, spec: dict, where: str) -> dict:
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping")
    unknown = sorted(set(data) - set(spec))
    if unknown:
        raise ConfigError(f"{where}: unknown key {unknown[0]!r}")
    for key, (kind, required) in spec.items():
        if key not in data or data[key] is None:
            if required:
                raise ConfigError(f"{where}: missing {key!r}")
            continue
        # bool is an int; reject it.
        if isinstance(data[key], bool) or not isinstance(data[key], kind):
            raise ConfigError(f"{where}.{key}: wrong type")
    return {k: v for k, v in data.items() if v is not None}


def _path(raw: str, base: Path) -> Path:
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _at_least(data: dict, key: str, low: int) -> None:
    if key in data and data[key] < low:
        raise ConfigError(f"{key}: must be >= {low}")


def parse_spec(data: Any, base: Path, where: str = "spec") -> JudgeSpec:
    """Validate a loaded YAML mapping."""
    top = _keys(data, SPEC_KEYS, where)
    target = _keys(top["target"], _TARGET, "target")
    kernels = _keys(top["kernels"], _KERNELS, "kernels")
    if not NAME_RE.fullmatch(top["name"]):
        raise ConfigError("name: use lowercase letters, digits and dashes")
    try:
        board = resolve_board(top["board"])
    except UnknownBoardError as exc:
        raise ConfigError(f"board: {exc}") from exc
    legs = tuple(top.get("legs") or (("tcm", "mram") if board.has_mram else ("tcm",)))
    if not all(isinstance(leg, str) for leg in legs):
        raise ConfigError(f"legs: unique values from {', '.join(PLACEMENTS)}")
    if not legs or len(set(legs)) != len(legs) or any(leg not in PLACEMENTS for leg in legs):
        raise ConfigError(f"legs: unique values from {', '.join(PLACEMENTS)}")
    if any(leg != "tcm" for leg in legs) and not board.has_mram:
        raise ConfigError(f"legs: {board.id} has no cached MRAM")
    toolchains = tuple(top.get("toolchains") or (DEFAULT_TOOLCHAIN,))
    if (not all(isinstance(t, str) for t in toolchains) or len(set(toolchains)) != len(toolchains)
            or any(t not in TOOLCHAINS for t in toolchains)):
        raise ConfigError(f"toolchains: unique values from {', '.join(TOOLCHAINS)}")
    for key in toolchains:
        try:
            toolchain_spec(key).require()
        except FileNotFoundError as exc:
            raise ConfigError(f"toolchains: {exc}") from exc
    for key in ("op", "dtype"):
        if not WORD_RE.fullmatch(target[key]):
            raise ConfigError(f"target.{key}: one word")
    case_ids = tuple(target.get("case_ids") or ())
    if not all(isinstance(c, str) and CASE_RE.fullmatch(c) for c in case_ids):
        raise ConfigError("target.case_ids: plain case ids")
    for key, low in (("hidden_shapes", 0), ("repeats", 1), ("lock_timeout_s", 1), ("eval_timeout_s", 60), ("retries", 0)):
        _at_least(top, key, low)
    hidden = top.get("hidden_shapes", JudgeSpec.hidden_shapes)
    if hidden:
        from helia_core_tester.generation.random_shapes import select_ops

        try:
            select_ops(target["op"], target["dtype"])
        except ValueError as exc:
            raise ConfigError(f"hidden_shapes: {exc}; or set 0") from exc
    min_score = top.get("min_score")
    if min_score is not None and not math.isfinite(float(min_score)):
        raise ConfigError("min_score: must be finite")
    top.setdefault("bench_id", board.id)
    if not WORD_RE.fullmatch(top["bench_id"].replace("-", "_")):
        raise ConfigError("bench_id: one word")
    return JudgeSpec(
        name=top["name"], board=board.id, op=target["op"], dtype=target["dtype"],
        kernels_repo=_path(kernels["repo"], base), base_ref=kernels["ref"], legs=legs, toolchains=toolchains,
        case_ids=case_ids, min_score=None if min_score is None else float(min_score),
        **{key: top[key] for key in _PLAIN if key in top},
    )


def read_yaml(path: Path) -> Any:
    """Loaded YAML, or a ConfigError."""
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    # Bad dates and bytes raise ValueError.
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_spec(path: Path) -> JudgeSpec:
    """Read and validate a judge spec YAML."""
    return parse_spec(read_yaml(path), path.resolve().parent)
