"""`helia_core_tester judge` commands."""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import typer

from helia_core_tester import __version__
from helia_core_tester.agent_loop.legs import LockBusy, file_lock
from helia_core_tester.agent_loop.setup import (
    _git, _inside, check_secret_path, check_seed_path, read_seed, setup_judge, shallow_tree,
)
from helia_core_tester.agent_loop.workspace import InitError
from helia_core_tester.generation.random_shapes import seed_commitment
from helia_core_tester.hardware.boards import repo_root, resolve_board
from helia_core_tester.hardware.candidate_eval import EXIT_ERROR, read_baseline
from helia_core_tester.hardware.errors import RunRefused
from helia_core_tester.hardware.hardware_pipeline import hidden_summary
from helia_core_tester.hardware.harness_lock import tester_state
from helia_core_tester.hardware.score import EXIT_REFUSED

from .spec import ConfigError, JudgeSpec, load_spec
from .state import JudgeState, StateError, _facts_ok, _is_hex, check_tester, clean_commit

judge_app = typer.Typer(help="Judge kernels against a recorded baseline.", no_args_is_help=True)

EXIT = {"ready": 0, "invalid": 2, "refused": EXIT_REFUSED, "error": EXIT_ERROR}
LOCK_FILE = ".setup.lock"
# A stopped first save leaves only these.
LEFTOVERS = {LOCK_FILE, "judge.tmp"}
HIDDEN_EXISTS = "Hidden folder already exists; use a new one"


@dataclass
class Setup:
    """One setup call and what it knows."""

    dry_run: bool
    state: Optional[JudgeState] = None
    hidden: Optional[Path] = None
    seed: Optional[Path] = None
    # What a failure now would mean.
    status: str = "invalid"
    commit: Optional[str] = None
    spec: Optional[JudgeSpec] = None
    facts: dict[str, Any] = field(default_factory=dict)

    def report(self, reason: Optional[str]) -> dict[str, Any]:
        """The judge-setup document."""
        hidden, baselines = self.facts.get("hidden"), None
        if self.facts:
            baselines = {leg: count_sessions(self.state.baseline(leg)) for leg in self.spec.leg_names}
        return {
            "schema": "judge-setup", "schema_version": 1, "status": self.status, "reason": reason,
            "judge": {"name": "hct-kernel", "version": __version__, "commit": self.commit},
            "state": str(self.state.root) if self.state else None,
            "extras": {
                "dry_run": self.dry_run, "base_commit": self.facts.get("base_commit"),
                "legs": list(self.spec.leg_names) if self.spec else None, "toolchains": self.facts.get("toolchains"),
                "hidden": hidden and {k: hidden[k] for k in ("cases", "seed_commitment")}, "baselines": baselines,
            },
        }


def count_sessions(out: Path) -> Optional[dict[str, int]]:
    """Recorded sessions, or None."""
    try:
        return {"sessions": len(read_baseline(out)["sessions"])}
    except ValueError:
        return None


def check_flags(run: Setup) -> None:
    """Secret flags must match hidden_shapes."""
    if run.state is None:
        raise ConfigError("--state is required")
    given = (run.hidden is not None, run.seed is not None)
    if run.spec.hidden_shapes and not all(given):
        raise ConfigError("hidden_shapes needs --hidden-dir and --seed-file")
    if not run.spec.hidden_shapes and any(given):
        raise ConfigError("--hidden-dir and --seed-file need hidden_shapes above 0")


def check_folders(run: Setup) -> None:
    """State, secrets and repos sit apart."""
    root = run.state.root
    for repo in (run.spec.kernels_repo, repo_root()):
        if _inside(root, repo.resolve()) or _inside(repo.resolve(), root):
            raise ConfigError(f"State folder must sit outside {repo}")
    if run.hidden is not None:
        check_secret_path("Hidden folder", run.hidden, run.state, run.spec)
        # Both the link and its target.
        for seed in (run.seed.resolve(), run.seed.parent.resolve() / run.seed.name):
            check_secret_path("Seed file", seed, run.state, run.spec)
        check_seed_path(run.hidden, run.seed)


def saved_facts(run: Setup) -> Optional[dict[str, Any]]:
    """Facts to resume; None starts fresh."""
    root = run.state.root
    if run.state.state.is_file():
        spec, facts = run.state.load()
        if spec != run.spec:
            raise StateError(f"{root} holds a different spec")
        return facts
    if root.exists() and any(path.name not in LEFTOVERS for path in root.iterdir()):
        raise StateError(f"{root} is not empty")
    return None


def plan_facts(run: Setup) -> dict[str, Any]:
    """New facts, checked against saved ones."""
    saved = saved_facts(run)
    tester, hidden = {"commit": run.commit, "root": str(repo_root())}, None
    if saved is not None and saved.get("tester") != tester:
        raise StateError("Another tester or commit made this state")
    if run.hidden is not None:
        hidden = {"dir": str(run.hidden), "seed_commitment": seed_commitment(read_seed(run.seed)), "cases": None}
    if saved is None:
        if run.hidden is not None and run.hidden.exists():
            raise StateError(HIDDEN_EXISTS)
        base = _git("rev-parse", "--verify", f"{run.spec.base_ref}^{{commit}}", cwd=run.spec.kernels_repo)
    else:
        old, base = saved.get("hidden"), saved.get("base_commit")
        if ({**old, "cases": None} if isinstance(old, dict) else old) != hidden:
            raise StateError("State uses another hidden folder or seed")
    if not _is_hex(base, 40):
        raise StateError("Base commit is not a full SHA")
    if run.dry_run and saved is not None and _facts_ok(run.spec, saved):
        # Finished: show what it holds.
        return saved
    created = (saved or {}).get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {"base_commit": base, "tester": tester, "toolchains": None, "hidden": hidden, "ready": False,
            "created_at": created}


def claim_hidden(run: Setup) -> None:
    """Create the hidden folder, or own it."""
    try:
        run.hidden.mkdir(mode=0o700, parents=True)
    except FileExistsError:
        # Only a saved state owns it.
        if not run.state.state.is_file():
            raise StateError(HIDDEN_EXISTS) from None


def record_state(run: Setup) -> None:
    """Do the missing steps, then mark ready."""
    state, spec, facts = run.state, run.spec, run.facts
    shallow_tree(spec.kernels_repo, facts["base_commit"], state.base)
    setup_judge(state, spec, facts, run.hidden, run.seed, lambda text: typer.echo(text, err=True),
                reason_prefix="judge")
    if run.hidden is not None:
        summary = hidden_summary(run.hidden, resolve_board(spec.board).cpu)
        if summary["seed_commitment"] != facts["hidden"]["seed_commitment"]:
            raise StateError("Hidden set came from another seed")
        facts["hidden"]["cases"] = summary.get("cases")
    # What load_ready will ask for.
    check_tester(facts)
    if not _facts_ok(spec, facts):
        raise StateError("Setup recorded bad facts")
    facts["ready"] = True
    state.save(spec, facts)


def run_setup(run: Setup, spec: Optional[Path], state: Optional[Path], hidden: Optional[Path],
              seed: Optional[Path]) -> None:
    """Check everything, then work under a lock."""
    run.state = JudgeState(state.resolve()) if state else None
    # Resolving the seed would hide links.
    run.hidden, run.seed = hidden and hidden.resolve(), seed and seed.absolute()
    run.commit = tester_state(repo_root())["commit"]
    if spec is None:
        raise ConfigError("--spec is required")
    run.spec = load_spec(spec.absolute())
    check_flags(run)
    run.status = "refused"
    check_folders(run)
    if not run.dry_run:
        run.commit = clean_commit(repo_root())
    run.facts = plan_facts(run)
    if run.dry_run:
        return
    root = run.state.root
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    with file_lock(root / LOCK_FILE, time.monotonic()):
        # Another setup may have just finished.
        run.facts = plan_facts(run)
        fresh = not run.state.state.is_file()
        if run.hidden is not None:
            claim_hidden(run)
        run.status = "error"
        try:
            run.state.save(run.spec, run.facts)
        except OSError:
            if fresh and run.hidden is not None:
                # Unrecorded, so a rerun would refuse.
                run.hidden.rmdir()
            raise
        record_state(run)


@judge_app.command("setup")
def setup_command(
    spec: Optional[Path] = typer.Option(None, "--spec", help="Judge spec YAML."),
    state: Optional[Path] = typer.Option(None, "--state", help="Judge state folder, new or resumed."),
    hidden_dir: Optional[Path] = typer.Option(None, "--hidden-dir", help="New folder for the hidden cases."),
    seed_file: Optional[Path] = typer.Option(None, "--seed-file", help="Your secret seed for the hidden cases."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Check everything, write nothing."),
) -> None:
    """Record the base tree, hidden cases, baselines and sizes."""
    run, reason = Setup(dry_run), None
    try:
        run_setup(run, spec, state, hidden_dir, seed_file)
        run.status = "ready"
    except LockBusy:
        reason = "Another setup is using this state"
    except (ConfigError, InitError, OSError, RunRefused, StateError) as exc:
        reason = str(exc)
    except Exception as exc:
        # Its message could hold a secret.
        run.status, reason = "error", f"Unexpected {type(exc).__name__}"
        typer.echo("".join(traceback.format_tb(exc.__traceback__)), err=True)
    typer.echo(json.dumps(run.report(reason), indent=2))
    raise typer.Exit(EXIT[run.status])
