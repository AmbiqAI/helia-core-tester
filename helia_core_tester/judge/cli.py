"""`helia_core_tester judge` commands."""

from __future__ import annotations

import csv
import hashlib
import json
import os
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
    OWNER_FILE, _git, _inside, check_secret_path, check_seed_path, make_hidden, read_seed, setup_judge, shallow_tree,
)
from helia_core_tester.agent_loop.workspace import InitError
from helia_core_tester.core.path_layout import artifacts_root
from helia_core_tester.generation.random_shapes import seed_commitment
from helia_core_tester.hardware.boards import repo_root, resolve_board
from helia_core_tester.hardware.candidate_eval import BASELINE_FILE, EXIT_ERROR, read_baseline
from helia_core_tester.hardware.errors import RunRefused
from helia_core_tester.hardware.hardware_pipeline import hidden_record
from helia_core_tester.hardware.harness_lock import tester_state
from helia_core_tester.hardware.score import EXIT_REFUSED, kernel_commit, load_bundle, load_scoring, score_bundles

from .spec import ConfigError, JudgeSpec, load_spec
from .state import JudgeState, StateError, _facts_ok, _is_hex, check_tester, clean_commit

judge_app = typer.Typer(help="Judge kernels against a recorded baseline.", no_args_is_help=True)

EXIT = {"ready": 0, "invalid": 2, "refused": EXIT_REFUSED, "error": EXIT_ERROR}
LOCK_FILE = ".setup.lock"
# A stopped first save leaves only these.
LEFTOVERS = {LOCK_FILE, "judge.tmp"}
HIDDEN_EXISTS = "Hidden folder already exists; use a new one"
HIDDEN_TAKEN = "Hidden folder is not this state's"


@dataclass
class Setup:
    """One setup call and what it knows."""

    dry_run: bool
    state: Optional[JudgeState] = None
    hidden: Optional[Path] = None
    seed: Optional[Path] = None
    # As given, links kept.
    given: dict[str, Path] = field(default_factory=dict)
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


# What reading a damaged bundle raises.
BAD_BUNDLE = (AttributeError, KeyError, OSError, TypeError, ValueError, csv.Error, typer.BadParameter)


def hidden_measured(bundle: Path) -> int:
    """Hidden cases in a complete session bundle."""
    loaded = load_bundle(bundle)
    summary = json.loads((bundle / "session_summary.json").read_text(encoding="utf-8"))
    count, hidden = summary["case_count"], (summary["selection"].get("hidden_set") or {}).get("cases", 0)
    # A cut file loses rows, cells or digits.
    whole = (bundle / "case_summary.csv").read_bytes().endswith(b"\n") and all(
        None not in row.values() for row in loaded.rows.values())
    if not count or not whole or (len(loaded.rows), len(loaded.digests), len(loaded.hidden)) != (count, count, hidden):
        raise ValueError(f"{bundle} is incomplete")
    return hidden


def baseline_hidden(out: Path) -> list[int]:
    """Hidden cases per session; empty if damaged."""
    try:
        return [hidden_measured(out / "bundles" / session) for session in read_baseline(out)["sessions"]]
    except BAD_BUNDLE:
        return []


def count_sessions(out: Path) -> Optional[dict[str, int]]:
    """Recorded sessions, or None."""
    sessions = len(baseline_hidden(out))
    return {"sessions": sessions} if sessions else None


def check_flags(run: Setup) -> None:
    """Secret flags must match hidden_shapes."""
    if run.state is None:
        raise ConfigError("--state is required")
    given = (run.hidden is not None, run.seed is not None)
    if run.spec.hidden_shapes and not all(given):
        raise ConfigError("hidden_shapes needs --hidden-dir and --seed-file")
    if not run.spec.hidden_shapes and any(given):
        raise ConfigError("--hidden-dir and --seed-file need hidden_shapes above 0")


def path_places(path: Path, seen: Optional[set[Path]] = None) -> set[Path]:
    """The target, and where each link sits."""
    seen = set() if seen is None else seen
    for part in (path, *path.parents):
        place = part.parent.resolve() / part.name
        if part.is_symlink() and place not in seen:
            seen.add(place)
            # A link can lead to more links.
            path_places(part.parent / os.readlink(part), seen)
    return seen | {path.resolve()}


def check_folders(run: Setup) -> None:
    """State, secrets and repos sit apart."""
    for place in path_places(run.given["State folder"]):
        for repo in (run.spec.kernels_repo, repo_root()):
            if _inside(place, repo.resolve()) or _inside(repo.resolve(), place):
                raise ConfigError(f"State folder must sit outside {repo}")
        # The hidden check covers the root itself.
        if run.hidden is not None and place != run.state.root and _inside(place, run.hidden):
            raise ConfigError("State folder must sit outside the hidden folder")
    if run.hidden is not None:
        for name in ("Hidden folder", "Seed file"):
            for place in path_places(run.given[name]):
                check_secret_path(name, place, run.state, run.spec)
                if name == "Seed file" and _inside(place, run.hidden):
                    raise ConfigError("Seed file must sit outside the hidden folder")
        check_seed_path(run.hidden, run.seed)


def public_path(path: Path, state: Optional[JudgeState], hidden: Optional[Path]) -> Path:
    """Shortened where file names hold case ids."""
    if hidden is not None and _inside(path, hidden):
        return hidden
    if state is not None and _inside(path, state.root / "baselines"):
        return state.root / "baselines"
    return path


def error_text(run: Setup, exc: OSError) -> str:
    """Cause and place, without case ids."""
    cause = exc.strerror or type(exc).__name__
    if not isinstance(exc.filename, (str, Path)):
        return cause
    return f"{public_path(Path(exc.filename), run.state, run.hidden)}: {cause}"


def refuse_links(state: JudgeState) -> None:
    """Setup would write through a link."""
    def unread(exc: OSError) -> None:
        # A new state has no folder yet.
        if not isinstance(exc, FileNotFoundError):
            raise exc

    for folder, dirs, files in os.walk(state.root, onerror=unread):
        for name in (*dirs, *files):
            path = Path(folder) / name
            # Hard links reach other files too.
            if path.is_symlink() or path.is_file() and path.stat().st_nlink > 1:
                raise StateError(f"Remove the link in {public_path(path.parent, state, None)}")
        # A commit may hold links; git checks base.
        dirs[:] = [name for name in dirs if Path(folder) / name != state.base]


def saved_facts(run: Setup) -> Optional[dict[str, Any]]:
    """Facts to resume; None starts fresh."""
    root = run.state.root
    refuse_links(run.state)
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
        hidden = {"dir": str(run.hidden), "seed_commitment": seed_commitment(read_seed(run.seed)), "cases": None,
                  "digest": None}
    if saved is None:
        if run.hidden is not None and run.hidden.exists():
            raise StateError(HIDDEN_EXISTS)
        base = _git("rev-parse", "--verify", f"{run.spec.base_ref}^{{commit}}", cwd=run.spec.kernels_repo)
    else:
        old, base = saved.get("hidden"), saved.get("base_commit")
        if hidden and isinstance(old, dict):
            # The count returns once the set is checked.
            hidden["digest"] = old.get("digest")
            old = {**old, "cases": None, "digest": hidden["digest"]}
        if old != hidden:
            raise StateError("State uses another hidden folder or seed")
        if run.hidden is not None and run.hidden.exists() and not owns_hidden(run):
            raise StateError(HIDDEN_TAKEN)
    if not _is_hex(base, 40):
        raise StateError("Base commit is not a full SHA")
    if run.dry_run and saved is not None and _facts_ok(run.spec, saved):
        # Finished: show what it holds.
        return saved
    created = (saved or {}).get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {"base_commit": base, "tester": tester, "toolchains": None, "hidden": hidden, "ready": False,
            "created_at": created}


def owns_hidden(run: Setup) -> bool:
    """The owner file names this state."""
    try:
        return (run.hidden / OWNER_FILE).read_text(encoding="utf-8") == str(run.state.root)
    except (OSError, ValueError):
        return False


def claim_hidden(run: Setup) -> bool:
    """Create the hidden folder, or own it."""
    try:
        run.hidden.mkdir(mode=0o700, parents=True)
    except FileExistsError:
        if run.state.state.is_file() and owns_hidden(run):
            return False
        raise StateError(HIDDEN_EXISTS) from None
    return True


def usable_sizes(ref: Path) -> bool:
    """A size reference that reads back."""
    try:
        sizes = json.loads(ref.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(sizes, dict) and bool(sizes) and all(type(size) is int for size in sizes.values())


def hidden_digest(hidden: Path) -> str:
    """Hash of everything generation wrote."""
    root, digest = artifacts_root(hidden), hashlib.sha256()
    # Baseline runs write beside these.
    kept = (path for name in ("generated_tests", "random_shapes") for path in (root / name).rglob("*"))
    for path in sorted(path for path in kept if path.is_file()):
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{path.relative_to(root)}\0{content}\n".encode())
    return digest.hexdigest()


def renew_hidden(run: Setup) -> None:
    """Keep the recorded set, or generate again."""
    hidden = run.facts["hidden"]
    if hidden_digest(run.hidden) != hidden["digest"]:
        (run.hidden / "done").unlink(missing_ok=True)
    make_hidden(run.state, run.spec, run.hidden, run.seed)
    record = hidden_record(run.hidden, resolve_board(run.spec.board).cpu)
    if record["seed_commitment"] != hidden["seed_commitment"]:
        raise StateError("Hidden set came from another seed")
    if not record["cases"]:
        raise StateError("Generation made no hidden cases")
    hidden.update(cases=record["cases"], digest=hidden_digest(run.hidden))
    run.state.save(run.spec, run.facts)


def can_score(run: Setup, out: Path, placement: str) -> bool:
    """Whether evals can score against this baseline."""
    try:
        bundles = [load_bundle(out / "bundles" / session) for session in read_baseline(out)["sessions"]]
        # Against itself, only bad records fail.
        report = score_bundles(bundles, bundles[:1], load_scoring(run.spec.board))
        kinds = {failure["kind"] for failure in report["failures"]}
        commits = {kernel_commit(bundle) for bundle in bundles}
    except (*BAD_BUNDLE, IndexError):
        return False
    return (not kinds & {"not_comparable", "missing_case", "input_digest"} and commits == {run.facts["base_commit"]}
            and (report["board"], report["placement"]) == (run.spec.board, placement))


def usable_baseline(run: Setup, out: Path, placement: str) -> bool:
    """Whole, on this base and hidden set."""
    base, cases = run.facts["base_commit"], run.facts["hidden"]["cases"] if run.hidden else 0
    if set(baseline_hidden(out)) != {cases} or read_baseline(out)["base_commit"] != base:
        return False
    if not can_score(run, out, placement):
        return False
    try:
        # Evals clone this copy of the kernels.
        _git("fsck", "--no-dangling", "--no-progress", cwd=out / "kernels.git")
        return _git("rev-parse", "--verify", "refs/heads/base", cwd=out / "kernels.git") == base
    except (InitError, OSError):
        return False


def drop_broken(run: Setup) -> bool:
    """Delete unusable records; True if any."""
    state, broken = run.state, False
    for leg in run.spec.runs:
        if not usable_baseline(run, state.baseline(leg.name), leg.placement):
            broken = True
            (state.baseline(leg.name) / BASELINE_FILE).unlink(missing_ok=True)
            # Sizes must match the new baseline's compiler.
            state.size_ref_of(leg.toolchain).unlink(missing_ok=True)
    for toolchain in run.spec.toolchains:
        if not usable_sizes(state.size_ref_of(toolchain)):
            broken = True
            state.size_ref_of(toolchain).unlink(missing_ok=True)
    return broken


def record_state(run: Setup) -> None:
    """Do the missing steps, then mark ready."""
    state, spec, facts = run.state, run.spec, run.facts
    shallow_tree(spec.kernels_repo, facts["base_commit"], state.base)
    if run.hidden is not None:
        renew_hidden(run)
    # A stopped run can leave half a file.
    drop_broken(run)
    setup_judge(state, spec, facts, run.hidden, run.seed, lambda text: typer.echo(text, err=True),
                reason_prefix="judge")
    if drop_broken(run):
        raise StateError("A baseline or size reference is unusable")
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
    given = {"State folder": state, "Hidden folder": hidden, "Seed file": seed}
    run.given = {name: path.absolute() for name, path in given.items() if path}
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
        claimed = run.hidden is not None and claim_hidden(run)
        run.status = "error"
        try:
            if claimed:
                (run.hidden / OWNER_FILE).write_text(str(root), encoding="utf-8")
            run.state.save(run.spec, run.facts)
        except OSError:
            if claimed:
                # A rerun would refuse a leftover claim.
                (run.hidden / OWNER_FILE).unlink(missing_ok=True)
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
    except (ConfigError, InitError, RunRefused, StateError) as exc:
        reason = str(exc)
    except OSError as exc:
        reason = error_text(run, exc)
    except Exception as exc:
        # Its message could hold a secret.
        run.status, reason = "error", f"Unexpected {type(exc).__name__}"
        typer.echo("".join(traceback.format_tb(exc.__traceback__)), err=True)
    typer.echo(json.dumps(run.report(reason), indent=2))
    raise typer.Exit(EXIT[run.status])
