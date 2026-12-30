"""Driver side of `agent-loop init`."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone

from helia_core_tester.hardware.boards import repo_root
from helia_core_tester.judge.setup import Echo, InitError, _git, _inside, _run, check_secret_path, shallow_tree
from helia_core_tester.judge.state import StateError, clean_commit

from .config import Campaign, ConfigError
from .patch import apply_patch
from .workspace import Workspace


def check_paths(ws: Workspace, campaign: Campaign) -> None:
    """Secrets and workspace sit apart."""
    root = ws.root
    check_secret_path("secrets_dir", campaign.secrets_dir, ws, campaign)
    if _inside(root, campaign.kernels_repo) or _inside(root, repo_root()):
        raise ConfigError("workspace must sit outside the repos")


def pin_tester(ws: Workspace, sha: str | None) -> str:
    """Detached tester worktree at a clean commit."""
    if ws.tester.exists():
        head = _git("rev-parse", "HEAD", cwd=ws.tester)
        if sha and head != sha:
            raise InitError(f"{ws.tester} is at {head[:12]}, not {sha[:12]}")
        return head
    source = repo_root()
    try:
        commit = clean_commit(source)
    except StateError as exc:
        raise InitError(str(exc)) from exc
    sha = sha or commit
    # A deleted W/tester blocks re-adding.
    _git("worktree", "prune", cwd=source)
    _git("worktree", "add", "-q", "--detach", str(ws.tester), sha, cwd=source)
    downloads = source / "artifacts" / "downloads"
    if downloads.is_dir():
        # Reuse the toolchain cache.
        (ws.tester / "artifacts").mkdir(exist_ok=True)
        (ws.tester / "artifacts" / "downloads").symlink_to(downloads.resolve())
    _run(["uv", "--directory", str(ws.tester), "sync", "-q"], ws.logs / "uv-sync.log")
    return sha


def read_start_patch(campaign: Campaign) -> bytes | None:
    """Start patch bytes, or None."""
    try:
        return campaign.start_patch.read_bytes() if campaign.start_patch else None
    except OSError as exc:
        raise InitError(f"Cannot read start_patch {campaign.start_patch}: {exc.strerror}") from exc


def prepare_workspace(ws: Workspace, campaign: Campaign, echo: Echo = print) -> dict:
    """Saved state, pinned tester, kernel trees."""
    check_paths(ws, campaign)
    facts: dict = {}
    if ws.state.is_file():
        saved, facts = ws.load()
        if saved != campaign:
            raise InitError(f"{ws.root} holds a different campaign")
        echo("Resuming init.")
        # Ready again only after every step.
        facts.pop("ready", None)
    elif ws.root.exists() and any(ws.root.iterdir()):
        raise InitError(f"{ws.root} is not empty")
    ws.root.mkdir(parents=True, exist_ok=True)
    ws.logs.mkdir(exist_ok=True)
    facts.setdefault("created_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    facts["source_tester"] = str(repo_root())
    # Saved first, so any failure resumes.
    ws.save(campaign, facts)
    facts["tester_commit"] = pin_tester(ws, facts.get("tester_commit"))
    echo(f"Tester pinned at {facts['tester_commit'][:12]} in {ws.tester}")
    base = facts.get("base_commit") or _git("rev-parse", "--verify", f"{campaign.base_ref}^{{commit}}",
                                            cwd=campaign.kernels_repo)
    facts["base_commit"] = base
    ws.save(campaign, facts)
    shallow_tree(campaign.kernels_repo, base, ws.base)
    start_diff = read_start_patch(campaign)
    if not ws.agent.exists():
        # Patched aside, then moved in.
        staging = ws.root / "agent.tmp"
        shutil.rmtree(staging, ignore_errors=True)
        shallow_tree(campaign.kernels_repo, base, staging, tag=True)
        if start_diff is not None:
            apply_patch(staging, start_diff)
        staging.rename(ws.agent)
    echo(f"Base and agent trees at {base[:12]}")
    return facts
