"""CMake configure/build helpers for FVP orchestration."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import List, Optional, Set

from .env import REPO_ROOT
from .errors import FvpScriptError


def active_test_list(generated_tests_dir: Optional[Path]) -> Optional[Set[str]]:
    """Return the set of test-case names the last generation run for
    ``generated_tests_dir`` admitted, or ``None`` when there is no such list
    to constrain against.

    ``manifest.json`` is rewritten from scratch by every generation run
    (``generation/test_ops.py::test_generation``) to hold exactly the cases
    the active filter (``--op``, ``--name``, ``--float-precision``, ...)
    produced. Build and run steps key their working trees on cpu+suite only
    (see ``core/path_layout.py``), not on that filter, so a build/run against
    a narrower filter can still see binaries a previous, wider run left in the
    same tree -- CMake never deletes the output of a target it no longer
    defines. Reading the manifest back out here is how that active list is
    carried from generation into the build and run steps, which never see the
    filter directly (they run as separate subprocess invocations). ``None``
    preserves the historical "use whatever is on disk" behaviour when there is
    no manifest to consult (e.g. a tree never generated through this pipeline)
    -- but ``None`` is reserved strictly for that "no manifest file" case.

    A manifest that exists but admitted zero cases (every descriptor
    capability-skipped for this cpu, e.g. the f16 float suite on cortex-m0) is a
    real, empty active list, not "no constraint" -- it must return ``set()``,
    not ``None``, or build/run would fall back to unfiltered discovery and
    happily prune nothing / run every stale ``.elf`` in the tree.

    A manifest that exists but is unreadable, not valid JSON, or not shaped
    the way this pipeline always writes it -- a JSON object with a ``tests``
    list of objects, each carrying a non-empty ``name`` -- fails closed with
    ``FvpScriptError`` rather than falling back to ``None`` or quietly
    treating the gap as "no test here". A corrupt manifest is itself a sign
    something already went wrong (a crash mid-write, concurrent runs sharing
    a tree, schema drift, ...), and silently under-counting the active list at
    that moment -- pruning or refusing to run a case that was actually meant
    to be there -- would be worse than surfacing it loudly.
    See issue #66.
    """
    if generated_tests_dir is None:
        return None
    manifest_path = Path(generated_tests_dir) / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except OSError as exc:
        raise FvpScriptError(f"Could not read manifest {manifest_path}: {exc}") from exc
    except ValueError as exc:
        raise FvpScriptError(f"Manifest {manifest_path} is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise FvpScriptError(
            f"Manifest {manifest_path} must be a JSON object, got {type(manifest).__name__}"
        )
    if "tests" not in manifest:
        raise FvpScriptError(f"Manifest {manifest_path} is missing required field 'tests'")
    tests = manifest["tests"]
    if not isinstance(tests, list):
        raise FvpScriptError(
            f"Manifest {manifest_path} field 'tests' must be a list, got {type(tests).__name__}"
        )
    names: Set[str] = set()
    for entry in tests:
        if not isinstance(entry, dict):
            raise FvpScriptError(
                f"Manifest {manifest_path} has a 'tests' entry that is not an object: {entry!r}"
            )
        name = entry.get("name")
        if not name:
            raise FvpScriptError(
                f"Manifest {manifest_path} has a 'tests' entry with no non-empty 'name': {entry!r}"
            )
        names.add(str(name))
    return names


def active_test_paths(generated_tests_dir: Optional[Path]) -> Optional[Set[str]]:
    """``<family>/<name>`` of every case the manifest admits, matching ``tests/<family>/<name>.elf``, or
    None when the manifest is absent or an entry predates ``relative_test_dir``. Two libraries can share a
    case name in different families, so a name alone can pick a stale ELF another library's build left."""
    names = active_test_list(generated_tests_dir)
    if names is None:
        return None
    manifest = json.loads((Path(generated_tests_dir) / "manifest.json").read_text())
    paths: Set[str] = set()
    for entry in manifest["tests"]:
        relative = entry.get("relative_test_dir")
        if not isinstance(relative, str) or not relative:
            return None
        rel = PurePosixPath(relative)
        if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2:
            raise FvpScriptError(f"Manifest entry {entry.get('name')!r} has relative_test_dir {relative!r}, which "
                                 "is not <family>/<name>")
        paths.add(f"{rel.parent.as_posix()}/{entry['name']}")
    return paths


def _elf_key(tests_dir: Path, elf: Path) -> str:
    return elf.relative_to(tests_dir).with_suffix("").as_posix()


def _prune_stale_test_elves(
    build_dir: Path, active_names: Optional[Set[str]], verbosity: int = 0,
    active_paths: Optional[Set[str]] = None,
) -> List[Path]:
    """Delete ``build_dir/tests/**/*.elf`` files that fell out of the active
    test list before a (re)configure, so a filtered build in a tree a wider
    run already built does not leave excluded-case binaries behind for a
    later ``--no-build`` run step to discover and execute. No-op when
    ``active_names`` is ``None`` (no list to prune against). See issue #66.
    """
    tests_dir = build_dir / "tests"
    if active_names is None or not tests_dir.exists():
        return []
    removed: List[Path] = []
    for elf in tests_dir.rglob("*.elf"):
        stale = elf.stem not in active_names or (active_paths is not None and _elf_key(tests_dir, elf) not in active_paths)
        if elf.is_file() and stale:
            elf.unlink()
            removed.append(elf)
    if removed and verbosity >= 1:
        print(f"Pruned {len(removed)} stale test ELF(s) outside the active test list under {tests_dir}")
    return removed


def _clear_stale_gcda(build_dir: Path) -> None:
    """Remove leftover .gcda files so a rebuild can never desync from stale
    coverage data. Recompiling a source file regenerates its .gcno with a
    new stamp; an old .gcda left next to it causes gcov to abort with
    'stamp mismatch with notes file'. Any real coverage is regenerated by
    the FVP run(s) that follow and re-merged via merge-stream, so it's safe
    to drop existing .gcda here.
    """
    if not build_dir.exists():
        return
    for gcda in build_dir.rglob("*.gcda"):
        gcda.unlink(missing_ok=True)


_COMPILER_LAUNCHER_ENV = "HELIA_CORE_TESTER_COMPILER_LAUNCHER"
_COMPILER_LAUNCHER_TOOLS = ("ccache", "sccache")
_COMPILER_LAUNCHER_OFF = ("", "none")


def resolve_compiler_launcher() -> Optional[str]:
    """The compiler cache to route this build through, or ``None``.

    Opt-in by presence only: nothing here installs a tool and no image ships
    one, so a host that already has ccache or sccache gets warm rebuilds and a
    host that has neither builds exactly as before. See issue #107.

    ``HELIA_CORE_TESTER_COMPILER_LAUNCHER`` names a specific tool, or is set to
    ``none`` (or empty) to disable caching outright even where ccache is on
    ``PATH`` -- a build that has to be reproducible wants the compiler invoked
    directly. A name that is not on ``PATH`` raises:
    silently building uncached under a launcher the caller explicitly asked for
    hides exactly the misconfiguration the override exists to express.
    """
    override = os.environ.get(_COMPILER_LAUNCHER_ENV)
    if override is not None:
        override = override.strip()
        if override.lower() in _COMPILER_LAUNCHER_OFF:
            return None
        resolved = shutil.which(override)
        if resolved is None:
            raise FvpScriptError(
                f"{_COMPILER_LAUNCHER_ENV}={override!r} is not on PATH. "
                f"Name a compiler launcher that is installed, or set it to "
                f"'none' to build without one."
            )
        return resolved
    for tool in _COMPILER_LAUNCHER_TOOLS:
        found = shutil.which(tool)
        if found:
            return found
    return None


def compiler_launcher_args(verbosity: int = 0) -> List[str]:
    """CMake defines routing compilation through an available compiler cache."""
    launcher = resolve_compiler_launcher()
    if not launcher:
        return []
    if verbosity >= 1:
        print(f"Compiler launcher: {launcher}")
    return [f"-DCMAKE_C_COMPILER_LAUNCHER={launcher}"]


def read_cmake_cache_value(build_dir: Path, key: str) -> Optional[str]:
    """Raw value of one CMakeCache.txt entry (any type), or None when absent or unreadable."""
    cache = build_dir / "CMakeCache.txt"
    try:
        text = cache.read_text(errors="ignore")
    except OSError:
        return None
    match = re.search(rf"^{re.escape(key)}(?::[^=]*)?=(.*)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def cmake_truthy(value: str) -> bool:
    """CMake's if(<constant>) truth rule for cache values."""
    upper = value.strip().upper()
    if upper in {"1", "ON", "YES", "TRUE", "Y"}:
        return True
    try:
        return float(upper) != 0
    except ValueError:
        return False


def read_cmake_cache_path(build_dir: Path, key: str) -> Optional[Path]:
    cache = build_dir / "CMakeCache.txt"
    if not cache.exists():
        return None
    prefix = f"{key}:PATH="
    for line in cache.read_text(errors="ignore").splitlines():
        if line.startswith(prefix):
            value = line[len(prefix):].strip()
            if value:
                return Path(value).resolve()
    return None


def cmake_configure(
    source_dir: Path,
    build_dir: Path,
    toolchain_file: Path,
    cpu: str,
    cmsis5: Path,
    optimization: str,
    extra_defs: List[str],
    generator: Optional[str],
    generated_tests_dir: Optional[Path],
    enable_coverage: bool,
    verbosity: int,
    env: dict,
) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    # Until a build succeeds the directory certifies no library: a failed rebuild for another library
    # must not leave the previous library's stamp beside ELFs it may still hold.
    (build_dir / LIBRARY_STAMP).unlink(missing_ok=True)

    cmake_cache = build_dir / "CMakeCache.txt"
    if cmake_cache.exists():
        cmake_cache.unlink()

    if enable_coverage:
        _clear_stale_gcda(build_dir)

    _prune_stale_test_elves(build_dir, active_test_list(generated_tests_dir), verbosity,
                            active_paths=active_test_paths(generated_tests_dir))

    cmd = [
        "cmake",
        "-S", str(source_dir),
        "-B", str(build_dir),
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain_file}",
        f"-DTARGET_CPU={cpu}",
        f"-DCMSIS_PATH={cmsis5}",
        f"-DCMSIS_OPTIMIZATION_LEVEL={optimization}",
    ] + compiler_launcher_args(verbosity) + [f"-D{item}" for item in extra_defs]
    if generated_tests_dir is not None:
        cmd.append(f"-DGENERATED_TESTS_DIR={generated_tests_dir}")
    if enable_coverage:
        cmd.append("-DENABLE_COVERAGE=ON")

    if generator:
        cmd += ["-G", generator]
    if verbosity >= 2:
        print(f"Configure: {' '.join(cmd)}")
    stdout = subprocess.DEVNULL if verbosity <= 1 else None
    rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env, stdout=stdout, stderr=None)
    if rc != 0:
        raise FvpScriptError(f"CMake configure failed for {cpu} (rc={rc})")
    _clean_if_compiler_changed(build_dir, verbosity, env)
    check_configured_library(build_dir)


LIBRARY_STAMP = ".hct-library.json"


def library_identity() -> dict:
    """The library the run builds and runs: its name and resolved source root (ns-cmsis-nn's without a profile)."""
    from helia_core_tester.core.harness import HarnessProfileError, current_library

    try:
        profile = current_library()
    except HarnessProfileError as exc:
        raise FvpScriptError(f"cannot resolve the run's library: {exc}") from exc
    if profile is None:
        return {"library": "cmsis-nn", "source_root": None, "build": _selection(None, None)}
    build = getattr(profile, "build", None)
    return {"library": profile.library, "source_root": str(Path(profile.source_root).resolve()),
            "build": _selection(build.project, build.target) if build is not None else _selection(None, None)}


def _selection(project, target) -> dict:
    return {"project": str(Path(project).resolve()) if project else None, "target": target or None}


def configured_library(build_dir: Path) -> dict:
    """The library CMake was configured to build: HCT_LIBRARY_DIR and HCT_LIBRARY_TARGET from the cache."""
    return _selection(read_cmake_cache_value(build_dir, "HCT_LIBRARY_DIR"),
                      read_cmake_cache_value(build_dir, "HCT_LIBRARY_TARGET"))


def check_configured_library(build_dir: Path) -> None:
    """Refuse a configuration whose CMake definitions (--cmake-def included) select another library than the run's."""
    expected = library_identity()
    configured = configured_library(build_dir)
    if configured != expected["build"]:
        raise FvpScriptError(f"{build_dir} is configured to build {configured['target'] or 'cmsis-nn'} from "
                             f"{configured['project'] or 'CMSIS_NN_ROOT'}, but this run is {expected['library']}, "
                             f"which builds {expected['build']['target'] or 'cmsis-nn'} from "
                             f"{expected['build']['project'] or 'CMSIS_NN_ROOT'}")


def record_library_identity(build_dir: Path) -> None:
    try:
        (build_dir / LIBRARY_STAMP).write_text(json.dumps(library_identity(), sort_keys=True) + "\n")
    except OSError as exc:
        raise FvpScriptError(f"cannot record the library {build_dir} is built for: {exc}") from exc


def check_library_identity(build_dir: Path) -> None:
    """Refuse to run ELFs built for another library: a run that skips the build reuses the build directory,
    whose path and test names carry no library."""
    stamp = build_dir / LIBRARY_STAMP
    try:
        built = json.loads(stamp.read_text())
    except FileNotFoundError:
        raise FvpScriptError(f"{build_dir} records no library it was built for; build it again") from None
    except (OSError, ValueError) as exc:
        raise FvpScriptError(f"cannot read {stamp}: {exc}; build it again") from exc
    expected = library_identity()
    if built != expected:
        raise FvpScriptError(f"{build_dir} was built for {built.get('library')} at {built.get('source_root')}, but "
                             f"this run is {expected['library']} at {expected['source_root']}; build it again")


COMPILER_STAMP = ".hct-compiler.json"


def _configured_compiler(build_dir: Path, env: dict) -> Optional[Path]:
    """The C compiler CMake configured: the newest CMakeCCompiler.cmake probe (a toolchain
    file's plain set() never reaches the cache), else CMAKE_C_COMPILER from the cache.
    A bare name is looked up on env's PATH."""
    value: Optional[str] = None
    probes = sorted(build_dir.glob("CMakeFiles/*/CMakeCCompiler.cmake"), key=lambda p: p.stat().st_mtime)
    if probes:
        match = re.search(r'^set\(CMAKE_C_COMPILER "([^"]+)"\)', probes[-1].read_text(errors="ignore"), re.MULTILINE)
        value = match.group(1) if match else None
    cache = build_dir / "CMakeCache.txt"
    if value is None and cache.is_file():
        for line in cache.read_text(errors="ignore").splitlines():
            key, sep, rest = line.partition("=")
            if sep and key.split(":", 1)[0] == "CMAKE_C_COMPILER" and rest.strip():
                value = rest.strip()
                break
    if not value:
        return None
    if os.path.isabs(value):
        return Path(value)
    found = shutil.which(value, path=env.get("PATH"))
    return Path(found) if found else None


def _compiler_identity(build_dir: Path, env: dict) -> Optional[dict]:
    """The configured C compiler's resolved path, version and file stat, or None
    when CMake recorded no compiler that exists."""
    compiler = _configured_compiler(build_dir, env)
    if compiler is None:
        return None
    try:
        resolved = compiler.resolve(strict=True)
        st = resolved.stat()
    except OSError:
        return None
    try:
        done = subprocess.run(
            [str(resolved), "-dumpversion"], capture_output=True, text=True, timeout=30, env=env, check=True
        )
        version = done.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        version = None
    return {"path": str(resolved), "version": version, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _clean_if_compiler_changed(build_dir: Path, verbosity: int, env: dict) -> None:
    """Ninja does not rebuild when the compiler binary at a configured path changes, so
    an in-place toolchain swap would link old objects. Clean the build tree when the
    configured compiler differs from the one the last configure recorded, or when no
    record exists (outputs from an unknown compiler)."""
    identity = _compiler_identity(build_dir, env)
    if identity is None:
        return
    stamp = build_dir / COMPILER_STAMP
    try:
        recorded = json.loads(stamp.read_text())
    except (OSError, ValueError):
        recorded = None
    if recorded == identity:
        return
    if verbosity >= 1:
        before = recorded.get("version") if isinstance(recorded, dict) else "unrecorded"
        print(f"Compiler changed ({before} -> {identity['version']}); cleaning {build_dir}")
    stdout = subprocess.DEVNULL if verbosity <= 1 else None
    rc = subprocess.call(
        ["cmake", "--build", str(build_dir), "--target", "clean"],
        cwd=str(REPO_ROOT), env=env, stdout=stdout, stderr=None,
    )
    if rc != 0:
        stamp.unlink(missing_ok=True)
        raise FvpScriptError(f"Cleaning {build_dir} after a compiler change failed (rc={rc})")
    stamp.write_text(json.dumps(identity))


def cmake_build(build_dir: Path, verbosity: int, env: dict, jobs: Optional[int]) -> None:
    cmd = ["cmake", "--build", str(build_dir)]
    if jobs and jobs > 0:
        cmd += ["--", f"-j{jobs}"]
    if verbosity >= 2:
        print(f"Build: {' '.join(cmd)}")
    stdout = subprocess.DEVNULL if verbosity <= 1 else None
    rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env, stdout=stdout, stderr=None)
    if rc != 0:
        raise FvpScriptError(f"CMake build failed (rc={rc})")
    check_configured_library(build_dir)
    record_library_identity(build_dir)


def find_elves(build_dir: Path, active_names: Optional[Set[str]] = None,
               active_paths: Optional[Set[str]] = None) -> List[Path]:
    """Discover built test ELFs under ``build_dir``.

    ``active_names``, when given, restricts discovery to the current run's
    active test list (see ``active_test_list``) so a stale binary left behind
    by a wider previous run -- e.g. a ``--no-build`` run step that never gets
    a chance to prune -- is never picked up and executed, even though it is
    still on disk. Purely a discovery-time filter: it never deletes anything.
    """
    tests_dir = build_dir / "tests"
    root = tests_dir if tests_dir.exists() else build_dir
    elves = [path for path in root.rglob("*.elf") if path.is_file()]
    if active_names is not None:
        elves = [path for path in elves if path.stem in active_names]
    if active_paths is not None and tests_dir.exists():
        elves = [path for path in elves if _elf_key(tests_dir, path) in active_paths]
    return elves
