"""Trusted judge: check, disasm and leg runs."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from helia_core_tester.hardware.candidate_check import _git
from helia_core_tester.hardware.candidate_eval import SNAPSHOT_TREES, CopyBudget, TooLarge, copy_tree
from helia_core_tester.hardware.candidate_scan import run_binutil
from helia_core_tester.hardware.session_runner import store_env_args

from helia_core_tester.hardware.nsx_app import PLACEMENTS
from helia_core_tester.hardware.toolchain import toolchain_spec
from helia_core_tester.judge.state import JudgePaths

from .config import AnySpec, Leg
from .legs import HELD_LOCKS, SKIPPED, LockBusy, file_lock, is_infra, merge_legs, skip_reason
from .workspace import Workspace, kernel_lib

EDIT_TREES = ("Source", "Include")
# Trees a candidate author must not read.
READ_DENY = ("Tests",)
FN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
DISASM_LINES = 600
BUILD_ERRORS = 40
RETRY_PAUSE_S = 30
# `timeout` exits 124 on expiry.
TIMED_OUT = 124
# Copy errors only a candidate causes.
COPY_ERRORS = (errno.EACCES, errno.ENAMETOOLONG, errno.ENOENT, errno.ENOTDIR, errno.ELOOP)
# Least lock wait and eval time.
MIN_LOCK_S = 10
MIN_EVAL_S = 60
BOARD_FAILED = {"verdict": "error", "stage": "board", "reason": "board busy or eval failed"}


def object_sizes(lib: Path) -> dict[str, int]:
    """Text bytes per object in an archive."""
    sizes = {}
    for line in run_binutil("arm-none-eabi-size", [str(lib)]).splitlines()[1:]:
        cols = line.split()
        if len(cols) >= 6:
            sizes[cols[5]] = int(cols[0])
    return sizes


def size_delta(ref: dict[str, int], cur: dict[str, int]) -> dict[str, Any]:
    """Kernel code bytes vs the base."""
    changed = {k: [ref.get(k, 0), cur.get(k, 0)] for k in sorted(set(ref) | set(cur)) if ref.get(k, 0) != cur.get(k, 0)}
    return {"kernel_text_bytes": [sum(ref.values()), sum(cur.values())],
            "delta_bytes": sum(cur.values()) - sum(ref.values()), "changed_objects": changed}


def tree_diff(paths: JudgePaths, tree: Path) -> bytes:
    """base -> tree diff over the edit trees."""
    if tree.is_relative_to(paths.root):
        return _diff_trees(paths.root, str(tree.relative_to(paths.root)))
    with tempfile.TemporaryDirectory() as folder:
        # Short names keep outer paths out.
        (Path(folder) / "base").symlink_to(paths.base)
        (Path(folder) / "tree").symlink_to(tree)
        return _diff_trees(Path(folder), "tree")


def _diff_trees(root: Path, tree: str) -> bytes:
    """Diff root/base against root/tree."""
    out = b""
    for name in EDIT_TREES:
        # A link could point at a secret.
        proc = subprocess.run(["diff", "-ruN", "--no-dereference", f"base/{name}", f"{tree}/{name}"], cwd=root,
                              capture_output=True)
        out += proc.stdout
    # diff echoes its flags; keep saved headers.
    return re.sub(rb"(?m)^diff -ruN --no-dereference ", b"diff -ruN ", out)


def stage_tree(paths: JudgePaths, base_sha: str, candidate: Path, area: Path) -> Path:
    """Fresh base clone with the candidate's trees."""
    tree = area / "tree"
    shutil.rmtree(tree, ignore_errors=True)
    area.mkdir(parents=True, exist_ok=True)
    _git(area, "clone", "-q", "--no-checkout", str(paths.base), tree.name)
    _git(tree, "checkout", "-q", base_sha)
    budget = CopyBudget()
    for name in SNAPSHOT_TREES:
        src, dst = candidate / name, tree / name
        shutil.rmtree(dst, ignore_errors=True)
        if src.is_symlink():
            # Flagged later; never leads anywhere.
            dst.symlink_to("link")
        elif src.is_dir():
            copy_tree(src, dst, budget)
    return tree


def _trim(lines: list[str], paths: JudgePaths, area: Path, build_dir: Path) -> list[str]:
    prefixes = (f"{build_dir}/nsx_app/modules/nsx-cmsis-nn/", f"{area / 'tree'}/", f"{paths.root}/")
    for prefix in prefixes:
        lines = [line.replace(prefix, "") for line in lines]
    return lines


class OutOfTime(Exception):
    """A bounded command hit the deadline."""


def run_bounded(cmd: list[str], deadline: float, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd: Optional[Path] = None, lock: Optional[int] = None) -> subprocess.CompletedProcess:
    """Run until deadline; kill the whole group."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise OutOfTime
    # If we die, the child keeps the lock.
    proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, text=True, start_new_session=True, cwd=cwd,
                            pass_fds=() if lock is None else (lock,))
    try:
        out, err = proc.communicate(timeout=left)
    except BaseException as exc:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        if isinstance(exc, subprocess.TimeoutExpired):
            raise OutOfTime from None
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def run_check(paths: JudgePaths, spec: AnySpec, base_sha: str, candidate: Path, area: Path, deadline: float
              ) -> tuple[bool, dict[str, Any]]:
    """Stage area/tree; rules, build, size."""
    try:
        return _check_steps(paths, spec, base_sha, candidate, area, deadline)
    except (LockBusy, OutOfTime):
        return False, {"check": {"ok": False, "error": "check or build timed out"}, "build": "timed out"}


def _check_steps(paths: JudgePaths, spec: AnySpec, base_sha: str, candidate: Path, area: Path, deadline: float
                 ) -> tuple[bool, dict[str, Any]]:
    out: dict[str, Any] = {}
    with file_lock(area / ".tree.lock", deadline) as lock:
        try:
            tree = stage_tree(paths, base_sha, candidate, area)
        except TooLarge as exc:
            out["check"] = {"ok": False, "error": str(exc)}
            return False, out
        except OSError as exc:
            if exc.errno not in COPY_ERRORS:
                raise
            out["check"] = {"ok": False, "error": f"Cannot copy the tree: {exc.strerror}"}
            return False, out
        proc = run_bounded([*paths.tester_cmd(), "candidate", "check", str(tree), "--base", base_sha], deadline,
                           cwd=paths.tester, lock=lock)
        (area / "check.err").write_text(proc.stderr, encoding="utf-8")
        try:
            report = json.loads(proc.stdout)
            out["check"] = {k: report.get(k) for k in ("ok", "findings", "error") if k in report}
        except ValueError:
            tail = _trim(proc.stderr.splitlines()[-20:], paths, area, area / "build")
            out["check"] = {"ok": False, "error": "\n".join(tail)[-1500:]}
        if proc.returncode != 0 or not out["check"].get("ok"):
            out["check"]["ok"] = False
            out["build"] = "skipped: check failed"
            return False, out
        builds, sizes = {}, {}
        for toolchain in spec.toolchains:
            builds[toolchain], sizes[toolchain] = _build_one(paths, spec, tree, area, toolchain, deadline, lock)
        # One toolchain keeps the flat shape.
        keyed = len(spec.toolchains) > 1
        out["build"] = builds if keyed else builds[spec.toolchains[0]]
        if all(b == "ok" for b in builds.values()):
            out["code_size"] = sizes if keyed else sizes[spec.toolchains[0]]
            return True, out
    return False, out


def _build_one(paths: JudgePaths, spec: AnySpec, tree: Path, area: Path, toolchain: str, deadline: float,
               lock: int) -> tuple[Any, dict]:
    """Build with one toolchain; size vs its ref."""
    compiler = toolchain_spec(toolchain)
    build_dir = compiler.build_dir(area / "build")
    log = area / f"build{compiler.dir_suffix}.log"
    with log.open("w", encoding="utf-8") as handle:
        build = run_bounded(
            [*paths.tester_cmd(), "hardware", "build", "--board", spec.board, "--cmsis-nn-root", str(tree),
             "--toolchain", toolchain, "--build-dir", str(build_dir)], deadline, stdout=handle, stderr=subprocess.STDOUT,
            cwd=paths.tester, lock=lock,
        )
    if build.returncode != 0:
        lines = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
                 if re.search(r"error|warning", line)]
        return {"ok": False, "errors": _trim(lines[:BUILD_ERRORS], paths, area, build_dir)}, {}
    try:
        ref = json.loads(paths.size_ref_of(toolchain).read_text(encoding="utf-8"))
        return "ok", size_delta(ref, object_sizes(kernel_lib(build_dir)))
    except (OSError, ValueError) as exc:
        return "ok", {"error": str(exc)}


def check(ws: Workspace) -> dict[str, Any]:
    """The no-board check view."""
    campaign, facts = ws.load()
    deadline = time.monotonic() + campaign.submit_deadline_s
    ok, out = run_check(ws, campaign, facts["base_commit"], ws.agent, ws.check_dir, deadline)
    return {"result": "ok" if ok else "not_ok", **out}


def disasm(ws: Workspace, name: str, toolchain: str = "") -> int:
    """Print one function from the check build."""
    campaign, _ = ws.load()
    code, text = disasm_text(campaign, ws.check_dir, name, toolchain)
    print(text)
    return code


def disasm_text(spec: AnySpec, area: Path, name: str, toolchain: str = "") -> tuple[int, str]:
    """Exit code, and the function or problem."""
    toolchain = toolchain or spec.toolchains[0]
    if not FN_RE.fullmatch(name or "") or toolchain not in spec.toolchains:
        return 2, f"usage: disasm <function_name> [--toolchain {'|'.join(spec.toolchains)}]   (run check first)"
    try:
        lib = kernel_lib(toolchain_spec(toolchain).build_dir(area / "build"))
        text = run_binutil(toolchain_spec(toolchain).objdump(), ["-d", "--no-show-raw-insn", str(lib)])
    except FileNotFoundError:
        return 2, "no build yet: run check first"
    except (OSError, ValueError):
        return 2, "objdump failed on the check build"
    lines, on = [], False
    for line in text.splitlines():
        if line.endswith(f"<{name}>:"):
            on = True
        if on:
            if not line.strip():
                break
            lines.append(line)
    if not lines:
        return 1, f"function {name} not found in the kernel library"
    shown = lines[:DISASM_LINES]
    if len(lines) > DISASM_LINES:
        shown.append(f"... truncated: {len(lines)} lines total")
    return 0, "\n".join(shown)


def toolchain_drift(campaign: AnySpec, facts: dict) -> bool:
    """A compiler differs from the baselines'."""
    for toolchain in campaign.toolchains:
        old, now = facts["toolchains"].get(toolchain), toolchain_spec(toolchain).installed()
        if old and now and old != now:
            return True
    return False


def farm_command(spec: AnySpec, reason: str, lock_s: int, cmd: list[str]) -> list[str]:
    """Book the board for one command."""
    return ["farm-agent", "run", spec.bench_id, "--reason", reason, "--timeout", str(lock_s), "--", *store_env_args(),
            *cmd]


# From farm-agent, Ctrl-C or a lost terminal.
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


def _stop(signum: int, _frame: Any) -> None:
    """Unwind once; later signals change nothing."""
    for each in STOP_SIGNALS:
        signal.signal(each, signal.SIG_IGN)
    raise SystemExit(128 + signum)


@contextmanager
def stop_on_signal() -> Iterator[None]:
    """Turn stop signals into SystemExit."""
    # nohup: stay ignored.
    old = {each: signal.getsignal(each) for each in STOP_SIGNALS if signal.getsignal(each) != signal.SIG_IGN}
    for each in old:
        signal.signal(each, _stop)
    try:
        yield
    finally:
        for each, handler in old.items():
            signal.signal(each, handler)


def run_board(cmd: list[str], timeout: Optional[float] = None, **options: Any) -> subprocess.CompletedProcess:
    """Run a command; a stop or timeout ends it."""
    with stop_on_signal():
        # The locks last as long as it runs.
        proc = subprocess.Popen(cmd, pass_fds=tuple(HELD_LOCKS), **options)
        try:
            out, _ = proc.communicate(timeout=timeout)
        except BaseException:
            # farm-agent stops its job, then exits.
            proc.terminate()
            # A full pipe would block its exit.
            proc.communicate()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=out)


def leg_command(paths: JudgePaths, spec: AnySpec, tree: Path, leg: str, eval_s: int) -> list[str]:
    """One timed `candidate eval`."""
    cmd = ["timeout", str(eval_s), *paths.tester_cmd(), "candidate", "eval", "--kernels", str(tree), "--baseline",
           str(paths.baseline(leg))]
    if spec.min_score is not None:
        cmd += ["--min-score", str(spec.min_score)]
    return cmd


def _budget(spec: AnySpec, deadline: float) -> Optional[tuple[int, int]]:
    """Lock wait and eval time left."""
    left = int(deadline - time.monotonic())
    eval_s = min(spec.eval_timeout_s, left - MIN_LOCK_S)
    if eval_s < MIN_EVAL_S:
        return None
    return min(spec.lock_timeout_s, left - eval_s), eval_s


def run_leg(paths: JudgePaths, spec: AnySpec, tree: Path, label: str, leg: str, out: Path, deadline: float,
            runner=subprocess.run, booked: bool = False) -> tuple[dict, int]:
    """One leg; retry errors while time lasts."""
    verdict: Optional[dict] = None
    # A charged error outlives later busy retries.
    charged: Optional[dict] = None
    attempt = 0
    # A booked board needs no lock wait.
    end = deadline + MIN_LOCK_S if booked else deadline
    while attempt <= spec.retries:
        if attempt:
            # Skip a pause no retry can follow.
            if _budget(spec, end - RETRY_PAUSE_S) is None:
                break
            time.sleep(RETRY_PAUSE_S)
        times = _budget(spec, end)
        if times is None:
            break
        attempt += 1
        cmd = leg_command(paths, spec, tree, leg, times[1])
        if not booked:
            cmd = farm_command(spec, f"agent-loop {spec.name} {label} {leg}", times[0], cmd)
        err = out / f"{label}.{leg}.err"
        with err.open("a", encoding="utf-8") as handle:
            proc = runner(cmd, cwd=paths.tester, stdout=subprocess.PIPE, stderr=handle, text=True)
        (out / f"{label}.{leg}.{attempt}.json").write_text(proc.stdout or "", encoding="utf-8")
        try:
            verdict = json.loads(proc.stdout)
        except (TypeError, ValueError):
            verdict = None
        if verdict is None and proc.returncode == TIMED_OUT:
            # A hang is the candidate's.
            return {"verdict": "error", "stage": "run", "reason": f"eval timed out after {times[1]} s"}, attempt
        if is_infra(verdict):
            continue
        if verdict.get("verdict") != "error":
            return verdict, attempt
        charged = verdict
    verdict = charged or verdict
    if not isinstance(verdict, dict) or not verdict.get("verdict"):
        # Never pass raw stderr on.
        verdict = BOARD_FAILED
    return {k: verdict.get(k) for k in ("verdict", "stage", "reason") if verdict.get(k)}, attempt


def leg_order(spec: AnySpec) -> list[Leg]:
    """tcm, mram, sram: each gates the next."""
    return sorted(spec.runs, key=lambda r: (spec.toolchains.index(r.toolchain), PLACEMENTS.index(r.placement)))


def run_legs(paths: JudgePaths, spec: AnySpec, tree: Path, label: str, out: Path, deadline: float,
             runner=subprocess.run, booked: bool = False) -> tuple[dict[str, dict], dict[str, int], bool]:
    """Legs, attempts, and whether the board failed."""
    legs: dict[str, dict] = {}
    attempts: dict[str, int] = {}
    for run in leg_order(spec):
        reason = skip_reason(run, legs, spec.runs)
        if reason:
            legs[run.name] = {"verdict": SKIPPED, "reason": reason}
            continue
        legs[run.name], attempts[run.name] = run_leg(paths, spec, tree, label, run.name, out, deadline, runner, booked)
        if is_infra(legs[run.name]) or legs[run.name].get("stage") == "board":
            return legs, attempts, True
    return legs, attempts, False


@dataclass
class Judged:
    """One judged tree, before any bookkeeping."""

    # Check and build passed.
    ok: bool
    checked: dict[str, Any]
    size: dict[str, Any]
    diff: bytes
    legs: dict[str, dict]
    attempts: dict[str, int]
    # The board or setup failed.
    infra: bool
    overall: str


def judge_tree(paths: JudgePaths, spec: AnySpec, facts: dict, candidate: Path, area: Path, label: str, out: Path,
               deadline: float, runner=subprocess.run, checker=run_check, leg_runs=run_legs) -> Judged:
    """Freeze, check, run every leg, merge."""
    # Legs judge this frozen copy.
    ok, checked = checker(paths, spec, facts["base_commit"], candidate, area, deadline)
    diff = tree_diff(paths, area / "tree")
    (out / f"{label}.diff").write_bytes(diff)
    size = checked.get("code_size") or {"error": "no build"}
    if not ok:
        return Judged(ok, checked, size, diff, legs={}, attempts={}, infra=False, overall="rejected")
    legs, attempts, infra = leg_runs(paths, spec, area / "tree", label, out, deadline, runner)
    overall = "error" if infra else merge_legs(legs, spec.leg_names)
    return Judged(ok, checked, size, diff, legs, attempts, infra, overall)


HUNK_RE = re.compile(rb"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
# Git extended headers we accept.
GIT_META = (b"diff ", b"index ", b"new file mode ", b"deleted file mode ")


def _rewrite_path(mark: bytes, line: bytes) -> bytes:
    """Map any diff path to a/<tree>/..."""
    body = line.rstrip(b"\r\n")
    path, sep, tail = body[4:].partition(b"\t")
    tail += line[len(body):]
    if path == b"/dev/null":
        return line
    for tree in EDIT_TREES:
        key = tree.encode() + b"/"
        at = path.find(b"/" + key)
        rel = path[at + 1:] if at >= 0 else path if path.startswith(key) else None
        if rel is not None and b"/../" not in b"/" + rel + b"/":
            side = b"a/" if mark == b"--- " else b"b/"
            return mark + side + rel + sep + tail
    raise ValueError(f"patch touches {path.decode(errors='replace')}, outside Source/Include")


def clean_patch(diff: bytes) -> bytes:
    """Strict parse; every header pair checked."""
    lines = diff.splitlines(keepends=True)
    out, i, headers = [], 0, False
    while i < len(lines):
        line = lines[i]
        if line.startswith(b"--- "):
            if i + 1 >= len(lines) or not lines[i + 1].startswith(b"+++ "):
                raise ValueError("patch: --- without +++")
            out += [_rewrite_path(b"--- ", line), _rewrite_path(b"+++ ", lines[i + 1])]
            i, headers = i + 2, True
            continue
        hunk = HUNK_RE.match(line)
        if hunk:
            if not headers:
                raise ValueError("patch: hunk before file headers")
            old = int(hunk.group(1) or 1)
            new = int(hunk.group(2) or 1)
            out.append(line)
            i += 1
            # Consume exactly the hunk body.
            while old > 0 or new > 0:
                if i >= len(lines):
                    raise ValueError("patch: hunk ends early")
                body, kind = lines[i], lines[i][:1]
                if kind == b" ":
                    old, new = old - 1, new - 1
                elif kind == b"-":
                    old -= 1
                elif kind == b"+":
                    new -= 1
                elif kind != b"\\":
                    raise ValueError("patch: bad hunk line")
                if old < 0 or new < 0:
                    raise ValueError("patch: hunk longer than its header")
                out.append(body)
                i += 1
            while i < len(lines) and lines[i].startswith(b"\\"):
                out.append(lines[i])
                i += 1
            continue
        if line.startswith(GIT_META):
            out.append(line)
            i += 1
            continue
        raise ValueError(f"patch: unexpected line {line[:60]!r}")
    return b"".join(out)


def apply_patch(tree: Path, diff: bytes) -> None:
    """Apply a base -> agent diff to tree."""
    proc = subprocess.run(["patch", "-p1", "--batch", "--forward", "-d", str(tree)], input=clean_patch(diff),
                          capture_output=True)
    if proc.returncode != 0:
        raise ValueError(f"start patch does not apply: {proc.stdout.decode(errors='replace')[-500:]}")
