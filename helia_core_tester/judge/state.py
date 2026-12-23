"""Judge state folder: paths, saved spec and facts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.hardware.harness_lock import tester_state
from helia_core_tester.hardware.toolchain import toolchain_spec

from .spec import JudgeSpec

STATE_FILE = "judge.json"
SCHEMA = "hct.judge_state"
SCHEMA_VERSION = 1
HEX_RE = re.compile(r"[0-9a-f]+")


class StateError(RuntimeError):
    """The judge state is unusable."""


class CompilerChanged(StateError):
    """A compiler differs from setup's."""


class JudgePaths(Protocol):
    """What the shared judge helpers use."""

    @property
    def root(self) -> Path: ...
    @property
    def base(self) -> Path: ...
    @property
    def logs(self) -> Path: ...
    @property
    def tester(self) -> Path: ...
    def baseline(self, leg: str) -> Path: ...
    def size_ref_of(self, toolchain: str) -> Path: ...
    def size_build_of(self, toolchain: str) -> Path: ...
    def tester_cmd(self) -> list[str]: ...
    def save(self, spec: Any, facts: dict[str, Any], /) -> None: ...


@dataclass(frozen=True)
class JudgeDirs:
    """Judge paths under one root."""

    root: Path

    @property
    def base(self) -> Path:
        return self.root / "base"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def size_ref(self) -> Path:
        return self.root / "size-ref.json"

    @property
    def size_build(self) -> Path:
        return self.root / "size-ref-build"

    def size_ref_of(self, toolchain: str) -> Path:
        """Size reference of one toolchain."""
        return self.root / f"size-ref{toolchain_spec(toolchain).dir_suffix}.json"

    def size_build_of(self, toolchain: str) -> Path:
        return toolchain_spec(toolchain).build_dir(self.size_build)

    def baseline(self, leg: str) -> Path:
        return self.root / "baselines" / leg


def uv_tester(root: Path) -> list[str]:
    """CLI of the tester at root."""
    # Farm runs start elsewhere, with a bare PATH.
    return ["uv", "--directory", str(root), "run", "-q", "helia_core_tester"]


def write_state(path: Path, data: dict[str, Any]) -> None:
    """Replace a state file in one step."""
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    # "x" never writes through a link.
    with tmp.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


@dataclass(frozen=True)
class JudgeState(JudgeDirs):
    """The judge's own folder."""

    @property
    def state(self) -> Path:
        return self.root / STATE_FILE

    @property
    def tester(self) -> Path:
        return repo_root()

    def tester_cmd(self) -> list[str]:
        """The running tester's CLI."""
        return uv_tester(self.tester)

    def load(self) -> tuple[JudgeSpec, dict[str, Any]]:
        """Saved spec and setup facts."""
        try:
            data = json.loads(self.state.read_text(encoding="utf-8"))
        except OSError as exc:
            raise StateError(f"Cannot read {self.state}: {exc.strerror}") from exc
        except ValueError as exc:
            raise StateError(f"{self.state} is not valid JSON") from exc
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise StateError(f"{self.state} is not a judge state")
        if data.get("schema_version") != SCHEMA_VERSION:
            raise StateError(f"{self.state} has an unsupported version")
        try:
            spec = JudgeSpec.from_json(data["spec"])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise StateError(f"{self.state} has a bad spec: {exc}") from exc
        return spec, {k: v for k, v in data.items() if k not in ("schema", "schema_version", "spec")}

    def save(self, spec: JudgeSpec, facts: dict[str, Any]) -> None:
        write_state(self.state, {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "spec": spec.to_json(), **facts})


def clean_commit(root: Path) -> str:
    """Commit of a clean tester, or refuse."""
    now = tester_state(root)
    if now["dirty"] is not False or not now["commit"]:
        raise StateError(f"Tester {root} is dirty or unknown; commit it.")
    return now["commit"]


def check_tester(facts: dict[str, Any]) -> None:
    """Only the clean recorded tester may continue."""
    saved, root = facts.get("tester"), repo_root()
    if not isinstance(saved, dict) or saved.get("root") != str(root):
        raise StateError(f"Another tester made this judge state, not {root}")
    commit = clean_commit(root)
    if saved.get("commit") != commit:
        raise StateError(f"Tester is at {commit[:12]}, not {str(saved.get('commit'))[:12]}")


def _is_hex(value: Any, size: int) -> bool:
    return isinstance(value, str) and len(value) == size and bool(HEX_RE.fullmatch(value))


def _facts_ok(spec: JudgeSpec, facts: dict[str, Any]) -> bool:
    """Every fact a finished setup records."""
    compilers, hidden = facts.get("toolchains"), facts.get("hidden")
    if not _is_hex(facts.get("base_commit"), 40) or not isinstance(compilers, dict):
        return False
    # Null means the compiler was unknown.
    if set(compilers) != set(spec.toolchains) or not all(c is None or isinstance(c, dict) for c in compilers.values()):
        return False
    if not spec.hidden_shapes:
        return hidden is None
    if not isinstance(hidden, dict) or not isinstance(hidden.get("dir"), str) or type(hidden.get("cases")) is not int:
        return False
    return hidden["cases"] > 0 and Path(hidden["dir"]).is_absolute() and _is_hex(hidden.get("seed_commitment"), 64)


def load_ready(root: Path) -> tuple[JudgeState, JudgeSpec, dict[str, Any]]:
    """State, spec and facts of a finished setup."""
    state = JudgeState(root)
    spec, facts = state.load()
    if facts.get("ready") is not True:
        raise StateError(f"Judge setup of {root} is not done")
    check_tester(facts)
    if not _facts_ok(spec, facts):
        raise StateError(f"{state.state} has bad setup facts")
    return state, spec, facts
