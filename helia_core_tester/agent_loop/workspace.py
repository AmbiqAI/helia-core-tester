"""Workspace layout, saved state and secrets."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from helia_core_tester.hardware.toolchain import toolchain_spec

from .config import Campaign, from_json

STATE_FILE = "campaign.json"
LIB_REL = Path("_nsx/nsx_cmsis_nn/nsx/libnsx_cmsis_nn.a")
SECRET_BYTES = 32


class InitError(RuntimeError):
    """A step of init failed."""


@dataclass(frozen=True)
class Workspace:
    """Every path a campaign uses."""

    root: Path

    @property
    def state(self) -> Path:
        return self.root / STATE_FILE

    @property
    def tester(self) -> Path:
        return self.root / "tester"

    @property
    def base(self) -> Path:
        return self.root / "base"

    @property
    def agent(self) -> Path:
        return self.root / "agent"

    @property
    def results(self) -> Path:
        return self.root / "agent-results"

    @property
    def ledger(self) -> Path:
        return self.root / "ledger"

    @property
    def bin(self) -> Path:
        return self.root / "bin"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def check_dir(self) -> Path:
        return self.root / "check"

    @property
    def submit_dir(self) -> Path:
        return self.root / "submit"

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

    @property
    def prompt(self) -> Path:
        return self.root / "prompt.md"

    @property
    def settings(self) -> Path:
        return self.root / "agent-settings.json"

    @property
    def run_meta(self) -> Path:
        return self.root / "agent-run.json"

    def baseline(self, leg: str) -> Path:
        return self.root / "baselines" / leg

    def hidden_dir(self, campaign: Campaign) -> Path:
        return campaign.secrets_dir / "hidden"

    def seed_file(self, campaign: Campaign) -> Path:
        return campaign.secrets_dir / "seed"

    def tester_cmd(self) -> list[str]:
        """The pinned tester's CLI."""
        return ["uv", "--directory", str(self.tester), "run", "-q", "helia_core_tester"]

    def load(self) -> tuple[Campaign, dict[str, Any]]:
        """Saved campaign and init facts."""
        try:
            data = json.loads(self.state.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FileNotFoundError(f"{self.root}: no campaign; run agent-loop init") from exc
        facts = {k: v for k, v in data.items() if k not in ("schema", "schema_version", "campaign")}
        return from_json(data["campaign"]), facts

    def save(self, campaign: Campaign, facts: dict[str, Any]) -> None:
        data = {"schema": "hct.agent_loop", "schema_version": 1, "campaign": campaign.to_json(), **facts}
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state)


def claim_secrets(ws: Workspace, campaign: Campaign, facts: dict) -> None:
    """Own an empty secrets_dir, or refuse."""
    if facts.get("secrets_owner") == str(ws.root):
        return
    root = campaign.secrets_dir
    if root.exists() and any(root.iterdir()):
        raise InitError(f"{root} is not empty; use a fresh secrets_dir")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    # Recorded before any secret exists.
    facts["secrets_owner"] = str(ws.root)
    ws.save(campaign, facts)


def make_seed(path: Path) -> None:
    """Fresh private seed, unless one exists."""
    # Resume reuses this campaign's seed.
    if not path.is_file():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(secrets.token_hex(SECRET_BYTES))


def prepare_secrets(ws: Workspace, campaign: Campaign, facts: dict) -> tuple[Path, Path]:
    """Claimed hidden folder and seed file."""
    claim_secrets(ws, campaign, facts)
    hidden, seed = ws.hidden_dir(campaign), ws.seed_file(campaign)
    # A finished set gets no new seed.
    if not (hidden / "done").is_file():
        make_seed(seed)
    return hidden, seed


def kernel_lib(build_dir: Path) -> Path:
    """The built kernel library."""
    path = build_dir / LIB_REL
    if path.is_file():
        return path
    found = sorted(build_dir.glob("**/libnsx_cmsis_nn.a"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"no kernel library under {build_dir}")
    return found[-1]
