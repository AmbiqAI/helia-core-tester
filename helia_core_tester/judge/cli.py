"""`helia_core_tester judge` commands."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import stat
import subprocess
import time
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import typer
import yaml

from helia_core_tester.agent_loop.judge import (
    BOARD_FAILED, MIN_EVAL_S, TIMED_OUT, _budget, disasm_text, farm_command, judge_tree, leg_order, run_board,
    run_check, run_legs, toolchain_drift,
)
from helia_core_tester.agent_loop.legs import LockBusy, file_lock
from helia_core_tester.agent_loop.prompt import baseline_rows, render_brief
from helia_core_tester.agent_loop.setup import (
    OWNER_FILE, _git, _inside, check_secret_path, check_seed_path, read_seed, setup_judge, shallow_tree, tree_at,
)
from helia_core_tester.agent_loop.workspace import InitError
from helia_core_tester.core.cpu_targets import normalize_cpu
from helia_core_tester.core.path_layout import artifacts_root
from helia_core_tester.generation.random_shapes import seed_commitment
from helia_core_tester.hardware.boards import repo_root, resolve_board
from helia_core_tester.hardware.candidate_eval import BASELINE_FILE, EXIT_ERROR, GRAPH_FILE, read_baseline, run_suite
from helia_core_tester.hardware.errors import RunRefused
from helia_core_tester.hardware.generated_test_bridge import (
    CaseSelection, bridged_families, discover_generated_tests,
)
from helia_core_tester.hardware.hardware_pipeline import hidden_record
from helia_core_tester.hardware.harness_lock import tester_state
from helia_core_tester.hardware.score import EXIT_REFUSED
from helia_core_tester.hardware.session_runner import normalize_suites, unbridged_families

from .spec import NAME_RE, ConfigError, JudgeSpec, Leg, load_spec
from .state import (
    CompilerChanged, JudgeState, StateError, _facts_ok, _is_hex, check_tester, clean_commit, load_ready, write_state,
)
from .verdict import check_result, judge_identity, kernel_core, short_reason, unjudged_core

judge_app = typer.Typer(help="Judge kernels against a recorded baseline.", no_args_is_help=True)

EXIT = {"ready": 0, "invalid": 2, "refused": EXIT_REFUSED, "error": EXIT_ERROR}
LOCK_FILE = ".setup.lock"
# Marks a folder judge check made.
CHECK_FILE = ".judge-check"
CHECK_DEADLINE_S = 540
# One eval owns a folder with this.
EVAL_FILE = ".judge-eval"
VERDICT_FILE = "verdict.json"
# Holds one judge state per fresh seed.
REJUDGE_DIR = "rejudge"
# Time to reply and return the board.
RETURN_S = 30
UNSIZED = "Could not measure the code size"
# Setup failures whose text is safe.
SETUP_ERRORS = (ConfigError, InitError, RunRefused, StateError, OSError)
# A stopped first save leaves only these.
LEFTOVERS = {LOCK_FILE, "judge.tmp"}
HIDDEN_EXISTS = "Hidden folder already exists; use a new one"
HIDDEN_TAKEN = "Hidden folder is not this state's"


class SetupFailed(StateError):
    """Fresh setup stopped; keeps its status."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status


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
            baselines = {leg: count_sessions(self, self.state.baseline(leg)) for leg in self.spec.leg_names}
        return {
            "schema": "judge-setup", "schema_version": 1, "status": self.status, "reason": reason,
            "judge": judge_identity(self.commit),
            "state": str(self.state.root) if self.state else None,
            "extras": {
                "dry_run": self.dry_run, "base_commit": self.facts.get("base_commit"),
                "legs": list(self.spec.leg_names) if self.spec else None, "toolchains": self.facts.get("toolchains"),
                "hidden": hidden and {k: hidden[k] for k in ("cases", "seed_commitment")}, "baselines": baselines,
            },
        }


def count_sessions(run: Setup, out: Path) -> Optional[dict[str, int]]:
    """Recorded sessions; None if missing or changed."""
    try:
        return None if step_changed(run, out) else {"sessions": len(read_baseline(out)["sessions"])}
    except (OSError, ValueError):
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


def first_link(root: Path, skip: Callable[[Path], bool]) -> Optional[Path]:
    """A link or special file under root."""
    def unread(exc: OSError) -> None:
        # A new folder may not exist yet.
        if not isinstance(exc, FileNotFoundError):
            raise exc

    for folder, dirs, files in os.walk(root, onerror=unread):
        for path in (Path(folder) / name for name in (*dirs, *files)):
            try:
                info = path.lstat()
            except FileNotFoundError:
                # A running build removes files.
                continue
            # Hard links reach other files; pipes block.
            if not stat.S_ISDIR(info.st_mode) and (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1):
                return path
        dirs[:] = [name for name in dirs if not skip(Path(folder) / name)]
    return None


def refuse_links(state: JudgeState) -> None:
    """Setup would write through a link."""
    # Commits and candidates may hold links.
    link = first_link(state.root, lambda path: path in (state.base, state.root / REJUDGE_DIR) or (
        path.name == "snapshot" and path.parent.parent == state.root / "baselines"))
    if link:
        raise StateError(f"Remove the link in {public_path(link.parent, state, None)}")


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
        hidden = {"dir": str(run.hidden), "seed_commitment": seed_commitment(read_seed(run.seed)), "cases": None}
    if saved is None:
        if run.hidden is not None and run.hidden.exists():
            raise StateError(HIDDEN_EXISTS)
        base = _git("rev-parse", "--verify", f"{run.spec.base_ref}^{{commit}}", cwd=run.spec.kernels_repo)
    else:
        old, base = saved.get("hidden"), saved.get("base_commit")
        if ({**old, "cases": None} if isinstance(old, dict) else old) != hidden:
            raise StateError("State uses another hidden folder or seed")
        if run.hidden is not None and run.hidden.exists() and not owns_hidden(run):
            raise StateError(HIDDEN_TAKEN)
    if not _is_hex(base, 40):
        raise StateError("Base commit is not a full SHA")
    if run.dry_run and saved is not None and _facts_ok(run.spec, saved):
        # Finished: show what it holds.
        return saved
    created = (saved or {}).get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")
    digests = (saved or {}).get("digests")
    return {"base_commit": base, "tester": tester, "toolchains": None, "hidden": hidden, "ready": False,
            "digests": digests if isinstance(digests, dict) else {}, "created_at": created}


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


def tree_digest(paths: list[Path]) -> str:
    """Hash of every file at or under paths."""
    digest = hashlib.sha256()
    for path in paths:
        for file in sorted([path, *path.rglob("*")]):
            if file.is_file():
                digest.update(f"{file}\0{hashlib.sha256(file.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def public_cases(spec: JudgeSpec) -> list[Path]:
    """Generated folders the board runs read."""
    select = CaseSelection((spec.op,), (spec.dtype,), spec.case_ids)
    root, cpu, bridged = repo_root(), normalize_cpu(resolve_board(spec.board).cpu), bridged_families()
    try:
        return [case.directory for suite in normalize_suites(run_suite(select.dtypes) or "int")
                for family in [*bridged, *unbridged_families(root, cpu=cpu, suite=suite, bridged=bridged)]
                for case in discover_generated_tests(root, cpu=cpu, family=family, suite=suite, select=select)]
    except (yaml.YAMLError, AttributeError, KeyError, TypeError, ValueError):
        # A damaged case counts as changed.
        return []


def step_digest(run: Setup, path: Path) -> str:
    """What evals read from a finished step."""
    if path == run.hidden:
        # Baseline runs write beside these.
        return tree_digest([artifacts_root(path) / name for name in ("generated_tests", "random_shapes")])
    if path.parent == run.state.root / "baselines":
        # Evals add logs and a snapshot.
        parts = [path / name for name in (BASELINE_FILE, GRAPH_FILE, "bundles", "kernels.git")]
        return tree_digest([*parts, *public_cases(run.spec)])
    return tree_digest([path])


def step_changed(run: Setup, path: Path) -> bool:
    """Differs from its digest, or has none."""
    return run.facts["digests"].get(str(path)) != step_digest(run, path)


def drop_baseline(run: Setup, leg: Leg) -> None:
    """Record this leg again."""
    (run.state.baseline(leg.name) / BASELINE_FILE).unlink(missing_ok=True)
    # Sizes must match the new baseline's compiler.
    run.state.size_ref_of(leg.toolchain).unlink(missing_ok=True)


def drop_changed(run: Setup) -> None:
    """Undo steps that changed or never finished."""
    if run.hidden is not None and step_changed(run, run.hidden):
        (run.hidden / "done").unlink(missing_ok=True)
    for leg in run.spec.runs:
        if step_changed(run, run.state.baseline(leg.name)):
            drop_baseline(run, leg)
    for toolchain in run.spec.toolchains:
        if step_changed(run, run.state.size_ref_of(toolchain)):
            run.state.size_ref_of(toolchain).unlink(missing_ok=True)


def setup_steps(run: Setup) -> list[Path]:
    """Output path of every step."""
    steps = [*map(run.state.baseline, run.spec.leg_names), *map(run.state.size_ref_of, run.spec.toolchains)]
    return steps if run.hidden is None else [run.hidden, *steps]


def seal_step(run: Setup, path: Path) -> None:
    """Record a finished step's digest."""
    digests, digest = run.facts["digests"], step_digest(run, path)
    if path == run.hidden:
        record, hidden = hidden_record(path, resolve_board(run.spec.board).cpu), run.facts["hidden"]
        if record["seed_commitment"] != hidden["seed_commitment"]:
            raise StateError("Hidden set came from another seed")
        if not record["cases"]:
            raise StateError("Generation made no hidden cases")
        hidden["cases"] = record["cases"]
        if digests.get(str(path)) != digest:
            # They measured another set.
            for leg in run.spec.runs:
                drop_baseline(run, leg)
    elif path.parent == run.state.root / "baselines":
        # A run may exit 0 without one.
        try:
            read_baseline(path)
        except ValueError:
            raise StateError(f"The {path.name} baseline is unusable") from None
    elif not json.loads(path.read_text(encoding="utf-8")):
        raise StateError("Size reference is empty")
    digests[str(path)] = digest
    run.state.save(run.spec, run.facts)


def record_state(run: Setup) -> None:
    """Do the missing steps, then mark ready."""
    state, spec, facts = run.state, run.spec, run.facts
    shallow_tree(spec.kernels_repo, facts["base_commit"], state.base)
    drop_changed(run)
    setup_judge(state, spec, facts, run.hidden, run.seed, lambda text: typer.echo(text, err=True),
                reason_prefix="judge", on_done=lambda path: seal_step(run, path))
    # Board runs are long; files may have changed.
    for path in setup_steps(run):
        if step_changed(run, path):
            raise StateError(f"{path} changed during setup")
    # What load_ready will ask for.
    check_tester(facts)
    if not _facts_ok(spec, facts):
        raise StateError("Setup recorded bad facts")
    facts["ready"] = True
    state.save(spec, facts)


def run_setup(run: Setup, spec: Optional[Path], state: Optional[Path], hidden: Optional[Path],
              seed: Optional[Path]) -> None:
    """Read the flags, then record the state."""
    run.state = JudgeState(state.resolve()) if state else None
    # Resolving the seed would hide links.
    run.hidden, run.seed = hidden and hidden.resolve(), seed and seed.absolute()
    given = {"State folder": state, "Hidden folder": hidden, "Seed file": seed}
    run.given = {name: path.absolute() for name, path in given.items() if path}
    run.commit = tester_state(repo_root())["commit"]
    if spec is None:
        raise ConfigError("--spec is required")
    run.spec = load_spec(spec.absolute())
    prepare_state(run)


def prepare_state(run: Setup) -> None:
    """Check everything, then work under a lock."""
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


def failure_reason(run: Setup, exc: Exception) -> str:
    """What an expected setup failure says."""
    return error_text(run, exc) if isinstance(exc, OSError) else str(exc)


def crash_reason(exc: Exception) -> str:
    """Error type only; frames go to stderr."""
    # Its message could hold a secret.
    typer.echo("".join(traceback.format_tb(exc.__traceback__)), err=True)
    return f"Unexpected {type(exc).__name__}"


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
    except SETUP_ERRORS as exc:
        reason = failure_reason(run, exc)
    except Exception as exc:
        run.status, reason = "error", crash_reason(exc)
    typer.echo(json.dumps(run.report(reason), indent=2))
    raise typer.Exit(EXIT[run.status])


def check_steps(state: JudgeState, spec: JudgeSpec, facts: dict[str, Any]) -> None:
    """Refuse files that changed since setup."""
    hidden = facts["hidden"] and Path(facts["hidden"]["dir"])
    run = Setup(dry_run=True, state=state, hidden=hidden, spec=spec, facts=facts)
    try:
        same = isinstance(facts.get("digests"), dict) and tree_at(state.base, facts["base_commit"], tag=False)
        same = same and not any(step_changed(run, path) for path in setup_steps(run))
    except OSError:
        same = False
    if not same:
        raise StateError("Judge files changed since setup; run setup again")


def check_files(state: JudgeState, spec: JudgeSpec, facts: dict[str, Any]) -> None:
    """Refuse files or compilers changed since setup."""
    check_steps(state, spec, facts)
    if toolchain_drift(spec, facts):
        raise CompilerChanged("Compiler changed since setup; run setup again")


def check_apart(flag: str, given: Path, folders: dict[str, Path]) -> None:
    """Refuse a path that overlaps a folder."""
    for name, folder in folders.items():
        # Links count where they sit, too.
        pairs = [*itertools.product(path_places(given.absolute()), [folder.resolve()]),
                 *itertools.product([given.resolve()], path_places(folder.absolute()))]
        if any(_inside(a, b) or _inside(b, a) for a, b in pairs):
            raise typer.BadParameter(f"Must not overlap {name}", param_hint=flag)


def check_places(state: Path, spec: JudgeSpec, facts: dict[str, Any], candidate: Path, out: Path) -> None:
    """Refuse overlaps; takes paths as given."""
    private = {"the state folder": state}
    if facts["hidden"]:
        private["the hidden folder"] = Path(facts["hidden"]["dir"])
    others = {**private, "the candidate": candidate, "the tester": repo_root(), "the kernels repo": spec.kernels_repo}
    check_apart("--candidate", candidate, private)
    check_apart("--out", out, others)


def check_links(out: Path) -> None:
    """Refuse links in an earlier check's folder."""
    # The tree is deleted, never written through.
    if first_link(out, lambda path: path == out / "tree"):
        raise typer.BadParameter("Folder holds links or special files", param_hint="--out")


def size_failed(size: dict[str, Any], spec: JudgeSpec) -> bool:
    """Any toolchain's size is missing."""
    sizes = [size] if len(spec.toolchains) < 2 else size.values()
    return any("error" in one for one in sizes)


def claim_out(out: Path, create: bool) -> None:
    """Take a new, empty or earlier folder."""
    try:
        if out.exists() and any(out.iterdir()) and not (out / CHECK_FILE).is_file():
            raise typer.BadParameter("Folder holds files judge check did not make", param_hint="--out")
        if out.exists() and any(path.is_symlink() for path in out.iterdir()):
            raise typer.BadParameter("Folder holds links", param_hint="--out")
        if create:
            out.mkdir(mode=0o700, parents=True, exist_ok=True)
            out.chmod(0o700)
            # A linked marker must stay untouched.
            if not (out / CHECK_FILE).exists():
                (out / CHECK_FILE).touch()
    except OSError as exc:
        raise typer.BadParameter(f"Cannot use the folder: {exc.strerror}", param_hint="--out") from None


@judge_app.command("brief")
def brief_command(
    state: Path = typer.Option(..., "--state", help="Finished judge state folder."),
) -> None:
    """Print the task facts a kernel author needs."""
    commit, code = None, 0
    try:
        commit = tester_state(repo_root())["commit"]
        paths, spec, facts = load_ready(state.resolve())
        # A new compiler changes no facts.
        check_steps(paths, spec, facts)
        body = render_brief(spec, baseline_rows(paths.baseline(spec.leg_names[0])))
        body["facts"]["base_commit"] = facts["base_commit"]
    except StateError as exc:
        body, code = {"reason": short_reason(str(exc))}, EXIT_REFUSED
    except Exception as exc:
        body, code = {"reason": crash_reason(exc)}, EXIT_ERROR
    head = {"schema": "judge-brief", "schema_version": 1, "judge": judge_identity(commit)}
    typer.echo(json.dumps({**head, **body}, indent=2))
    raise typer.Exit(code)


@judge_app.command("check")
def check_command(
    state: Path = typer.Option(..., "--state", exists=True, file_okay=False, help="Finished judge state folder."),
    candidate: Path = typer.Option(..., "--candidate", exists=True, file_okay=False, help="Kernels tree to check."),
    out: Path = typer.Option(..., "--out", file_okay=False, help="New folder, or an earlier check's."),
    disasm: Optional[str] = typer.Option(None, "--disasm", help="Show this function from the last check."),
    toolchain: Optional[str] = typer.Option(None, "--toolchain", help="Build to disassemble (default: first)."),
) -> None:
    """Check, build and size a candidate, without a board."""
    if toolchain is not None and disasm is None:
        raise typer.BadParameter("Needs --disasm", param_hint="--toolchain")
    deadline = time.monotonic() + CHECK_DEADLINE_S
    commit, stage, reason, extras, code = None, "setup", None, {}, 0
    try:
        commit = tester_state(repo_root())["commit"]
        paths, spec, facts = load_ready(state.resolve())
        check_files(paths, spec, facts)
        stage = "check" if disasm is None else "disasm"
        # Another setup's build may be older.
        passed = tree_digest([paths.state])
        check_places(state, spec, facts, candidate, out)
        area = out.resolve()
        claim_out(area, create=disasm is None)
        if disasm is None:
            with file_lock(area / CHECK_FILE, deadline):
                check_links(area)
                # Disassembly needs a finished check.
                (area / CHECK_FILE).write_text("")
                ok, extras = run_check(paths, spec, facts["base_commit"], candidate.resolve(), area, deadline)
                unsized = ok and size_failed(extras["code_size"], spec)
                (area / CHECK_FILE).write_text(passed if ok and not unsized else "")
            if not ok:
                result = check_result(extras, spec)
                stage, reason, code = result["stage"], result["reason"], 1
            elif unsized:
                stage, reason, code = "build", UNSIZED, EXIT_ERROR
        else:
            marker = area / CHECK_FILE
            with file_lock(marker, deadline) if marker.exists() else nullcontext():
                check_links(area)
                code, text = disasm_text(spec, area, disasm, toolchain or "")
                old = code != 2 and marker.read_text() != passed
            if old:
                # The build is an older candidate's.
                code, text = 2, "no build yet: run check first"
            if code:
                reason = text
            else:
                extras = {"disasm": text}
    except typer.BadParameter:
        raise
    except StateError as exc:
        reason, code = short_reason(str(exc)), EXIT_REFUSED
    except LockBusy:
        reason, code = "Another check is using this folder", 1
    except Exception as exc:
        reason, code = crash_reason(exc), EXIT_ERROR
    typer.echo(json.dumps({
        "schema": "judge-check", "schema_version": 1, "ok": code == 0, "stage": stage if code else None,
        "reason": reason, "judge": judge_identity(commit), "extras": extras,
    }, indent=2))
    raise typer.Exit(code)


def claim_new(out: Path) -> None:
    """Take a new or empty folder, once."""
    try:
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError
        out.chmod(0o700)
        # Only one of two evals creates it.
        (out / EVAL_FILE).touch(exist_ok=False)
    except FileExistsError:
        raise typer.BadParameter("Folder must be new or empty", param_hint="--out") from None
    except OSError as exc:
        raise typer.BadParameter(f"Cannot use the folder: {exc.strerror}", param_hint="--out") from None


def fair_runner(full_s: int) -> Callable[..., subprocess.CompletedProcess]:
    """Run legs; blame only fairly timed hangs."""
    slowest = 0.0

    def run(cmd: list[str], **options: Any) -> subprocess.CompletedProcess:
        nonlocal slowest
        began = time.monotonic()
        proc = run_board(cmd, **options)
        code = proc.returncode
        if code == 0:
            slowest = max(slowest, time.monotonic() - began)
        elif code == TIMED_OUT and int(cmd[cmd.index("timeout") + 1]) < min(slowest or full_s, full_s):
            # Less time than a passing leg took.
            code = EXIT_ERROR
        return subprocess.CompletedProcess(cmd, code, stdout=proc.stdout)

    return run


@judge_app.command("legs", hidden=True)
def legs_command(
    state: Path = typer.Option(..., "--state"),
    candidate: Path = typer.Option(..., "--candidate"),
    out: Path = typer.Option(..., "--out"),
    label: str = typer.Option(..., "--label"),
    deadline: float = typer.Option(..., "--deadline", help="A time.monotonic() value on this host."),
) -> None:
    """Run every leg on a board `judge eval` booked."""
    # The waiting eval holds the state lock.
    paths = JudgeState(state)
    spec, _ = paths.load()
    legs, attempts, infra = run_legs(paths, spec, candidate, label, out, deadline, fair_runner(spec.eval_timeout_s),
                                     booked=True)
    typer.echo(json.dumps({"legs": legs, "attempts": attempts, "infra": infra}))


def read_reply(text: str, names: list[str]) -> Optional[tuple[dict[str, dict], dict[str, int], bool]]:
    """What `judge legs` printed; None if damaged."""
    try:
        reply = json.loads(text)
        legs, attempts, infra = reply["legs"], reply["attempts"], reply["infra"]
        ok = isinstance(infra, bool) and all(isinstance(leg["verdict"], str) for leg in legs.values())
        ok = ok and all(type(count) is int for count in attempts.values()) and set(attempts) <= set(legs)
        # Only a board failure ends early.
        ok = ok and bool(legs) and list(legs) == (names[:len(legs)] if infra else names)
    except (AttributeError, KeyError, RecursionError, TypeError, ValueError):
        return None
    return (legs, attempts, infra) if ok else None


def book_legs(paths: JudgeState, spec: JudgeSpec, tree: Path, label: str, out: Path, deadline: float,
              runner: Callable[..., subprocess.CompletedProcess]) -> tuple[dict[str, dict], dict[str, int], bool]:
    """Run every leg under one booking."""
    names, times, reply = [leg.name for leg in leg_order(spec)], _budget(spec, deadline), None
    if times is not None:
        cmd = farm_command(spec, f"judge {spec.name} {label}", times[0], [
            *paths.tester_cmd(), "judge", "legs", "--state", str(paths.root), "--candidate", str(tree),
            "--out", str(out), "--label", label, "--deadline", str(deadline)])
        with (out / f"{label}.farm.err").open("w", encoding="utf-8") as handle:
            try:
                proc = runner(cmd, cwd=paths.tester, stdout=subprocess.PIPE, stderr=handle, text=True, errors="replace",
                              timeout=deadline + RETURN_S - time.monotonic())
                reply = read_reply(proc.stdout, names)
            except subprocess.TimeoutExpired:
                # The job stalled outside its legs.
                pass
    return reply or ({names[0]: BOARD_FAILED}, {names[0]: 0 if times is None else 1}, True)


def check_sized(paths: JudgeState, spec: JudgeSpec, *args: Any) -> tuple[bool, dict[str, Any]]:
    """Check; an unmeasured size stops the legs."""
    ok, checked = run_check(paths, spec, *args)
    return ok and not size_failed(checked["code_size"], spec), checked


def judge_candidate(paths: JudgeState, spec: JudgeSpec, facts: dict[str, Any], candidate: Path, area: Path, label: str,
                    deadline: float) -> dict[str, Any]:
    """Check, run every leg, map the result."""
    commit = facts["tester"]["commit"]
    if _budget(spec, deadline) is None:
        return unjudged_core("error", "board", "Too little time left for a board run", commit, spec)
    judged = judge_tree(paths, spec, facts, candidate, area, label, area, deadline,
                        run_board, check_sized, book_legs)
    if size_failed(judged.checked.get("code_size") or {}, spec):
        return unjudged_core("error", "build", UNSIZED, commit, spec)
    return kernel_core(judged, spec, facts)


def plan_fresh(state: Path, spec: JudgeSpec, facts: dict[str, Any], candidate: Path, out: Path, hidden: Path,
               seed: Path) -> Setup:
    """Setup for the new seed; writes nothing."""
    if not spec.hidden_shapes:
        raise StateError("Spec has no hidden shapes to redraw")
    others = {"the state folder": state, "setup's hidden folder": Path(facts["hidden"]["dir"]),
              "the candidate": candidate, "the output folder": out, "the tester": repo_root(),
              "the kernels repo": spec.kernels_repo}
    check_apart("--hidden-dir", hidden, others)
    check_apart("--seed-file", seed, {**others, "the hidden folder": hidden})
    try:
        commitment = seed_commitment(read_seed(seed))
    except InitError as exc:
        raise StateError(str(exc)) from None
    if commitment == facts["hidden"]["seed_commitment"]:
        raise StateError("Seed matches setup; use a fresh one")
    root = state.resolve() / REJUDGE_DIR / commitment[:12]
    if root.resolve() != root:
        raise StateError(f"Remove the link in {state.resolve()}")
    given = {"State folder": root, "Hidden folder": hidden.absolute(), "Seed file": seed.absolute()}
    # The repo may have dropped this commit.
    base = replace(spec, kernels_repo=JudgeState(state.resolve()).base, base_ref=facts["base_commit"])
    return Setup(dry_run=False, state=JudgeState(root), hidden=hidden.resolve(), seed=seed.absolute(), given=given,
                 spec=base)


@contextmanager
def hold_fresh(run: Setup) -> Iterator[tuple[JudgeState, JudgeSpec, dict[str, Any]]]:
    """Record the new seed's state; keep it locked."""
    try:
        prepare_state(run)
    except SETUP_ERRORS as exc:
        raise SetupFailed(run.status, failure_reason(run, exc)) from exc
    with file_lock(run.state.root / LOCK_FILE, time.monotonic()):
        # Setup released it for a moment.
        paths, spec, facts = load_ready(run.state.root)
        check_files(paths, spec, facts)
        yield paths, spec, facts


def judge_once(state: Path, candidate: Path, out: Path, label: str, deadline_s: int,
               fresh: Optional[tuple[Path, Path]] = None) -> None:
    """Print one verdict; `fresh` holds secret paths."""
    if not NAME_RE.fullmatch(label):
        raise typer.BadParameter("Use lowercase letters, digits and dashes", param_hint="--label")
    commit, spec, area, inputs = None, None, None, {}
    try:
        deadline = time.monotonic() + deadline_s
        commit = tester_state(repo_root())["commit"]
        # Setup may still be running; wait.
        paths = JudgeState(state.resolve())
        spec, _ = paths.load()
        with file_lock(paths.root / LOCK_FILE, deadline - MIN_EVAL_S):
            paths, spec, facts = load_ready(paths.root)
            check_files(paths, spec, facts)
            check_places(state, spec, facts, candidate, out)
            run = plan_fresh(state, spec, facts, candidate, out, *fresh) if fresh else None
            folder = out.resolve()
            claim_new(folder)
            area = folder
            with hold_fresh(run) if run else nullcontext((paths, spec, facts)) as (paths, spec, facts):
                if run is not None:
                    hidden = facts["hidden"]
                    inputs["rejudge"] = {"seed_commitment": hidden["seed_commitment"], "hidden_cases": hidden["cases"]}
                    # Recording baselines costs the eval no time.
                    deadline = time.monotonic() + deadline_s
                verdict = judge_candidate(paths, spec, facts, candidate.resolve(), area, label, deadline)
            if run is not None and verdict["extras"]:
                verdict["extras"]["kind"] = "hct.kernel_rejudge"
    except typer.BadParameter:
        raise
    except SetupFailed as exc:
        verdict = unjudged_core(exc.status, "setup", str(exc), commit, spec)
    except CompilerChanged as exc:
        verdict = unjudged_core("error", "setup", str(exc), commit, spec)
    except StateError as exc:
        verdict = unjudged_core("refused", "setup", str(exc), commit, spec)
    except LockBusy:
        verdict = unjudged_core("error", "board", "Another judge command is using this state", commit, spec)
    except Exception as exc:
        verdict = unjudged_core("error", "eval", crash_reason(exc), commit, spec)
    verdict["inputs"] = inputs
    if area is not None:
        try:
            # The same bytes as stdout.
            write_state(area / VERDICT_FILE, verdict)
        except Exception as exc:
            verdict = {**unjudged_core("error", "eval", crash_reason(exc), commit, spec), "inputs": inputs}
    typer.echo(json.dumps(verdict, indent=2))
    raise typer.Exit(verdict["exit_code"])


@judge_app.command("eval")
def eval_command(
    state: Path = typer.Option(..., "--state", exists=True, file_okay=False, help="Finished judge state folder."),
    candidate: Path = typer.Option(..., "--candidate", exists=True, file_okay=False, help="Kernels tree to judge."),
    out: Path = typer.Option(..., "--out", file_okay=False, help="New or empty folder; keep agents out."),
    label: str = typer.Option("eval", "--label", help="Names the files and the farm reason."),
    deadline_s: int = typer.Option(540, "--deadline-s", min=1,
                                   help=f"Seconds for the whole eval; answer may take {RETURN_S} more."),
) -> None:
    """Judge a candidate on the board; print one verdict."""
    judge_once(state, candidate, out, label, deadline_s)


@judge_app.command("rejudge")
def rejudge_command(
    state: Path = typer.Option(..., "--state", exists=True, file_okay=False, help="Finished judge state folder."),
    candidate: Path = typer.Option(..., "--candidate", exists=True, file_okay=False, help="Kernels tree to judge."),
    hidden_dir: Path = typer.Option(..., "--hidden-dir", help="New folder, or this seed's earlier one."),
    seed_file: Path = typer.Option(..., "--seed-file", help="A new secret seed, unlike setup's."),
    out: Path = typer.Option(..., "--out", file_okay=False, help="New or empty folder; keep agents out."),
    label: str = typer.Option("rejudge", "--label", help="Names the files and the farm reason."),
    deadline_s: int = typer.Option(540, "--deadline-s", min=1,
                                   help=f"Seconds for the eval alone; answer may take {RETURN_S} more."),
) -> None:
    """Judge a candidate again on fresh hidden cases."""
    judge_once(state, candidate, out, label, deadline_s, (hidden_dir, seed_file))
