"""Judge side of `agent-loop init`."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from helia_core_tester.generation.random_shapes import hidden_secret
from helia_core_tester.hardware.boards import repo_root, resolve_board
from helia_core_tester.hardware.candidate_check import CheckError
from helia_core_tester.hardware.candidate_check import _git as check_git
from helia_core_tester.hardware.candidate_eval import read_baseline, run_suite
from helia_core_tester.hardware.run_summary import bundle_toolchain
from helia_core_tester.hardware.toolchain import DEFAULT_TOOLCHAIN, toolchain_spec
from helia_core_tester.judge.state import JudgePaths, StateError, clean_commit

from .config import AnySpec, Campaign, ConfigError, Leg
from .judge import apply_patch, farm_command, object_sizes, run_board
from .workspace import InitError, Workspace, kernel_lib

Echo = Callable[[str], None]
# Names the judge state using the folder.
OWNER_FILE = ".judge-state"
# Some `timeout 0` versions ignore stop signals.
DAY_S = "86400"


def _run(cmd: list[str], log: Path, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Run; stdout and stderr to log."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        rc = run_board(cmd, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT,
                       env=None if env is None else {**os.environ, **env}).returncode
    if rc != 0:
        raise InitError(f"{cmd[0]} {' '.join(cmd[1:4])} ... exited {rc}; see {log}")


def _git(*args: str, cwd: Path) -> str:
    try:
        return check_git(cwd, *args).decode().strip()
    except CheckError as exc:
        raise InitError(f"git {' '.join(args[:3])}: {str(exc)[-300:]}") from exc


def _inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def check_secret_path(name: str, path: Path, ws: JudgePaths, campaign: AnySpec) -> None:
    """Secrets live apart from everything else."""
    for other in (ws.root, campaign.kernels_repo, repo_root()):
        real = other.resolve()
        if _inside(path, real) or _inside(real, path):
            raise ConfigError(f"{name} must sit outside {other}")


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


def tree_at(dest: Path, sha: str, tag: bool) -> bool:
    """Clean checkout at sha, tagged if asked."""
    try:
        head = _git("rev-parse", "HEAD", cwd=dest)
        tagged = not tag or _git("rev-parse", "base^{commit}", cwd=dest) == sha
        clean = not _git("status", "--porcelain", cwd=dest)
    except InitError:
        return False
    return head == sha and tagged and clean


def shallow_tree(repo: Path, sha: str, dest: Path, tag: bool = False) -> None:
    """Standalone one-commit clone, no remote."""
    if dest.exists():
        if tree_at(dest, sha, tag):
            return
        # Interrupted earlier; start over.
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _git("init", "-q", str(dest), cwd=dest.parent)
    _git("fetch", "-q", "--depth", "1", f"file://{repo}", sha, cwd=dest)
    _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
    if tag:
        _git("tag", "base", cwd=dest)


def read_seed(seed: Path | None) -> bytes:
    """The secret, or refuse."""
    try:
        if seed is not None:
            return hidden_secret(seed.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    raise InitError("Seed file missing or short")


def check_seed_path(hidden: Path, seed: Path) -> None:
    """Refuse a seed the wipe would delete."""
    wiped = hidden.resolve()
    # A link inside dies too.
    if _inside(seed.resolve(), wiped) or any(p.resolve() == wiped for p in seed.absolute().parents):
        raise ConfigError("Seed file must sit outside the hidden folder")


def empty_folder(folder: Path) -> None:
    """Delete all but the folder and owner."""
    # A link's target is not ours.
    if folder.is_symlink() or not folder.is_dir():
        return
    for child in folder.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        elif child.name != OWNER_FILE:
            child.unlink()


def make_hidden(ws: JudgePaths, campaign: AnySpec, hidden: Path, seed: Path | None) -> None:
    """Private hidden set from the seed."""
    if (hidden / "done").is_file():
        return
    read_seed(seed)
    check_secret_path("Hidden folder", hidden.resolve(), ws, campaign)
    check_seed_path(hidden, seed)
    # A missing folder could be claimed elsewhere.
    empty_folder(hidden)
    cpu = resolve_board(campaign.board).cpu
    suite = run_suite((campaign.dtype,))
    _run([*ws.tester_cmd(), "generate", "--cpu", cpu, "--random-shapes", str(campaign.hidden_shapes),
          "--hidden-dir", str(hidden), "--hidden-seed-file", str(seed), "--op", campaign.op,
          "--dtype", campaign.dtype, *(["--suite", suite] if suite else [])], ws.logs / "hidden.log",
         cwd=ws.tester,
         # Probe the base tree's kernels.
         env={"CMSIS_NN_ROOT": str(ws.base)})
    hidden.chmod(0o700)
    (hidden / "done").write_text("", encoding="utf-8")


def recorded_toolchain(out: Path) -> Optional[dict]:
    """Compiler of the baseline's first run."""
    try:
        first = read_baseline(out)["sessions"][0]
    except ValueError:
        return None
    return bundle_toolchain(out / "bundles" / first)


def baseline_stale(out: Path, leg: Leg) -> bool:
    """Missing, or built by another compiler."""
    if not (out / "baseline.json").is_file():
        return True
    # Unknown on either side keeps it.
    old, now = recorded_toolchain(out), toolchain_spec(leg.toolchain).installed()
    return bool(old and now and old != now)


def baseline_command(ws: JudgePaths, campaign: AnySpec, leg: Leg, hidden: Path | None) -> list[str]:
    """`candidate baseline` for one leg."""
    cmd = [*ws.tester_cmd(), "candidate", "baseline", "--kernels", str(ws.base), "--board", campaign.board,
           "--out", str(ws.baseline(leg.name)), "--repeats", str(campaign.repeats), "--placement", leg.placement,
           *toolchain_args(leg.toolchain), "--op", campaign.op, "--dtype", campaign.dtype]
    for case_id in campaign.case_ids:
        cmd += ["--case-id", case_id]
    return cmd if hidden is None else [*cmd, "--hidden-set", str(hidden)]


def clear_baseline(ws: JudgePaths, leg: Leg, echo: Echo) -> None:
    """Remove what a new run replaces."""
    out = ws.baseline(leg.name)
    if (out / "baseline.json").is_file():
        echo(f"Compiler changed; re-recording the {leg.name} baseline.")
        # Its size ref is stale too.
        ws.size_ref_of(leg.toolchain).unlink(missing_ok=True)
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    # An old log would mislead.
    baseline_log(ws, leg).unlink(missing_ok=True)


def baseline_log(ws: JudgePaths, leg: Leg) -> Path:
    return ws.logs / f"baseline-{leg.name}.log"


def make_baselines(ws: JudgePaths, campaign: AnySpec, hidden: Path | None, echo: Echo = print, *,
                   reason_prefix: str = "agent-loop", on_done: Callable[[Path], None] = lambda path: None) -> None:
    """Record stale baselines under one booking."""
    stale = [leg for leg in campaign.runs if baseline_stale(ws.baseline(leg.name), leg)]
    # Vouch for old legs before the wait.
    for leg in campaign.runs:
        if leg not in stale:
            on_done(ws.baseline(leg.name))
    if not stale:
        return
    steps = []
    for leg in stale:
        clear_baseline(ws, leg, echo)
        steps.append(f"{shlex.join(baseline_command(ws, campaign, leg, hidden))} > "
                     f"{shlex.quote(str(baseline_log(ws, leg)))} 2>&1")
    # On a stop, sh outlives its step.
    script = "trap 'exit 143' TERM HUP INT; " + " && ".join(steps)
    # `timeout` passes stop signals to the step.
    cmd = farm_command(campaign, f"{reason_prefix} {campaign.name} baseline", campaign.lock_timeout_s,
                       ["timeout", DAY_S, "sh", "-c", script])
    log = ws.logs / "baselines.log"
    echo(f"Recording baselines on {campaign.bench_id}: {', '.join(leg.name for leg in stale)}...")
    try:
        _run(cmd, log, cwd=ws.tester)
    except BaseException as exc:
        # A rerun skips the finished legs.
        left = []
        for leg in stale:
            if (ws.baseline(leg.name) / "baseline.json").is_file():
                on_done(ws.baseline(leg.name))
            else:
                left.append(baseline_log(ws, leg))
        if not isinstance(exc, InitError):
            raise
        see = left[0] if left and left[0].is_file() else log
        raise InitError(f"Recording the baselines failed; see {see}") from exc
    for leg in stale:
        on_done(ws.baseline(leg.name))


def toolchain_args(toolchain: str) -> list[str]:
    """No flag for gcc: older testers lack it."""
    return [] if toolchain == DEFAULT_TOOLCHAIN else ["--toolchain", toolchain]


def make_size_ref(ws: JudgePaths, campaign: AnySpec, toolchain: str) -> None:
    """Base kernel code bytes per object."""
    ref, build = ws.size_ref_of(toolchain), ws.size_build_of(toolchain)
    if ref.is_file():
        return
    suffix = toolchain_spec(toolchain).dir_suffix
    _run([*ws.tester_cmd(), "hardware", "build", "--board", campaign.board, "--cmsis-nn-root", str(ws.base),
          *toolchain_args(toolchain), "--build-dir", str(build)], ws.logs / f"size-ref{suffix}.log",
         cwd=ws.tester)
    sizes = object_sizes(kernel_lib(build))
    ref.write_text(json.dumps(sizes, indent=1, sort_keys=True) + "\n", encoding="utf-8")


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


def setup_judge(ws: JudgePaths, campaign: AnySpec, facts: dict, hidden: Path | None, seed: Path | None,
                echo: Echo = print, *, reason_prefix: str = "agent-loop",
                on_done: Callable[[Path], None] = lambda path: None) -> None:
    """Judge setup steps; done steps are skipped.

    `on_done` gets each step's output path.
    """
    if bool(campaign.hidden_shapes) != (hidden is not None):
        raise InitError("Hidden folder must match hidden_shapes")
    if hidden is not None:
        make_hidden(ws, campaign, hidden, seed)
        on_done(hidden)
    make_baselines(ws, campaign, hidden, echo, reason_prefix=reason_prefix, on_done=on_done)
    # Submit refuses if these change.
    firsts: dict[str, str] = {}
    for leg in campaign.runs:
        firsts.setdefault(leg.toolchain, leg.name)
    facts["toolchains"] = {t: recorded_toolchain(ws.baseline(name)) for t, name in firsts.items()}
    ws.save(campaign, facts)
    for toolchain in campaign.toolchains:
        echo(f"Building the {toolchain} size reference...")
        make_size_ref(ws, campaign, toolchain)
        on_done(ws.size_ref_of(toolchain))
