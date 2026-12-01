"""A kernel library's host reference build: its plain-C configuration for the host CPU.

The library builds it with its own CMake project, which the profile's ``host_reference`` block names
(for ns-cmsis-nn, ``NS_CMSIS_NN_HOST_REFERENCE=ON`` on the checkout itself), and describes the result in a manifest (schema ``hct/host-reference/1``): the archive, the
include directories and definitions a caller compiles against, the libraries to link, the
compiler and how it spells ``float16_t``. hct reads the manifest instead of guessing flags.

Builds are cached under ``<cache_root>/<key>/``, keyed by the library's build inputs, the
recipe and the compiler identity, built under a lock and marked complete by a stamp written
last. A CMake build directory cannot be moved after configure (the manifest holds absolute
paths), so an incomplete directory is wiped and rebuilt rather than renamed into place.

A recipe may name ``variants``: builds of the same project with extra cache definitions, each for the
CPUs it lists. The goldens of such a CPU are recorded from its variant (for a target path that sums
floats in another order than the plain C one, say). A variant build must say in its manifest
(``reference_definitions``) which definitions it took, so a project that ignores one is refused
rather than recorded from.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from helia_core_tester.utils.file_lock import exclusive_lock
from helia_core_tester.utils.host_compiler import compiler_identity, find_host_cc

SCHEMA = "hct/host-reference/1"
FLOAT16_TYPES = ("__fp16", "_Float16")
# Bump when what goes into a cached build changes without the key's other inputs changing.
_CACHE_SCHEMA = 1
_STAMP = "complete.json"
_LOG_TAIL_LINES = 40
_CONFIGURE_TIMEOUT_S = 600
_BUILD_TIMEOUT_S = 1800


class HostReferenceError(RuntimeError):
    """The host reference could not be built, or its manifest is unusable."""


Definitions = Tuple[Tuple[str, str], ...]


@dataclass(frozen=True)
class ReferenceVariant:
    """A build of the recipe's project with extra cache definitions, for the CPUs it lists."""

    name: str
    definitions: Definitions
    cpus: Tuple[str, ...]


@dataclass(frozen=True)
class HostReferenceRecipe:
    """How a library turns on its host reference build and names its manifest."""

    library: str
    option: str
    manifest: str
    # Paths, relative to the library root, whose content decides what the build produces.
    build_inputs: Tuple[str, ...]
    # The CMake project that builds it, relative to the library root.
    project: str = "."
    # True when a profile names the recipe: the build must then exist, rather than being skipped
    # when the project does not offer the option.
    declared: bool = False
    variants: Tuple[ReferenceVariant, ...] = ()
    # Set by select(): the variant this recipe builds and the definitions it adds. "" is the plain build.
    variant: str = ""
    definitions: Definitions = ()

    def variant_for(self, cpu: Optional[str]) -> str:
        """The variant that records `cpu`'s goldens; "" for the plain reference."""
        if cpu is None or not self.variants:
            return ""
        from helia_core_tester.core.cpu_targets import normalize_cpu

        try:
            canon = normalize_cpu(cpu)
        except ValueError:
            return ""
        for variant in self.variants:
            if canon in variant.cpus:
                return variant.name
        return ""

    def select(self, variant: str) -> "HostReferenceRecipe":
        """The recipe that builds `variant`; "" is the plain build."""
        if not variant:
            return replace(self, variant="", definitions=())
        for known in self.variants:
            if known.name == variant:
                return replace(self, variant=known.name, definitions=known.definitions)
        names = ", ".join(v.name for v in self.variants) or "none"
        raise HostReferenceError(
            f"{self.library}: no host reference variant {variant!r} (the profile names: {names})")


_OPTION_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MANIFEST_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*\.json$")
_VARIANT_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_DEFINITION_VALUE_RE = re.compile(r"^[A-Za-z0-9_.+-]{1,64}$")
_MAX_BUILD_INPUTS = 64
_MAX_VARIANTS = 8
_MAX_VARIANT_DEFINITIONS = 16
# Names a variant may not set: hct sets the compiler, and CMake's own variables change the build
# in ways the manifest does not state.
_RESERVED_DEFINITION_PREFIXES = ("CMAKE_",)


def _relative(where: str, field: str, value: Any, root: Optional[Path]) -> str:
    """A POSIX path relative to the library root that stays inside it."""
    if not isinstance(value, str) or not value or "\0" in value or len(value) > 1024:
        raise HostReferenceError(f"{where}: '{field}' must be a non-empty path")
    if os.path.isabs(value) or "\\" in value or ".." in PurePosixPath(value).parts:
        raise HostReferenceError(f"{where}: '{field}' {value!r} must be a relative POSIX path without '..'")
    if root is not None:
        try:
            target = (root / value).resolve()
        except (OSError, RuntimeError) as exc:
            raise HostReferenceError(f"{where}: '{field}' {value!r} cannot be resolved ({exc})") from None
        if target != root and root not in target.parents:
            raise HostReferenceError(f"{where}: '{field}' {value!r} ({target}) is outside the library root {root}")
        if not target.exists():
            raise HostReferenceError(f"{where}: '{field}' {value!r} does not exist under {root}")
    return PurePosixPath(value).as_posix()


def parse_recipe(library: str, data: Any, where: str, root: Optional[Path] = None) -> HostReferenceRecipe:
    """A profile's ``host_reference`` block. With `root`, every path must exist inside it, and the
    project's CMakeLists.txt must lie in a build input, so an edit to it rebuilds the reference."""
    if not isinstance(data, dict):
        raise HostReferenceError(f"{where}: must be a mapping")
    unknown = sorted(set(data) - {"project", "option", "manifest", "build_inputs", "variants"})
    if unknown:
        raise HostReferenceError(f"{where}: unknown field(s) {', '.join(map(repr, unknown))}")
    option = data.get("option")
    if not isinstance(option, str) or not _OPTION_RE.match(option) or len(option) > 128:
        raise HostReferenceError(f"{where}: 'option' must be a CMake option name, got {option!r}")
    manifest = data.get("manifest")
    if not isinstance(manifest, str) or not _MANIFEST_RE.match(manifest) or len(manifest) > 128:
        raise HostReferenceError(f"{where}: 'manifest' must be a bare .json file name, got {manifest!r}")
    inputs = data.get("build_inputs")
    if not isinstance(inputs, list) or not inputs or len(inputs) > _MAX_BUILD_INPUTS:
        raise HostReferenceError(f"{where}: 'build_inputs' must be a list of 1 to {_MAX_BUILD_INPUTS} paths")
    root = Path(root).resolve() if root is not None else None
    build_inputs = tuple(_relative(where, "build_inputs", value, root) for value in inputs)
    if len(set(build_inputs)) != len(build_inputs):
        raise HostReferenceError(f"{where}: 'build_inputs' has duplicates")
    project = _relative(where, "project", data.get("project", "."), root)
    if root is not None:
        if not (root / project / "CMakeLists.txt").is_file():
            raise HostReferenceError(f"{where}: project {project!r} has no CMakeLists.txt")
        listed = PurePosixPath(project, "CMakeLists.txt")
        # Compared resolved: the cache digest does not follow a symlinked directory, so a project
        # reached through one is covered only by an input that holds its real file.
        real = (root / listed).resolve()
        covered = any(
            real == (root / i).resolve() or (root / i).resolve() in real.parents for i in build_inputs
        )
        if not covered:
            raise HostReferenceError(
                f"{where}: no build input covers {listed}; an edit to it would reuse a stale reference")
    variants = _parse_variants(data.get("variants"), option, f"{where}: 'variants'")
    return HostReferenceRecipe(library=library, option=option, manifest=manifest,
                               build_inputs=build_inputs, project=project, declared=root is not None,
                               variants=variants)


def _parse_definitions(data: Any, option: str, where: str) -> Definitions:
    if not isinstance(data, dict) or not data or len(data) > _MAX_VARIANT_DEFINITIONS:
        raise HostReferenceError(f"{where} must map 1 to {_MAX_VARIANT_DEFINITIONS} cache names to values")
    out = []
    for name, value in data.items():
        # fullmatch: '$' alone would let a trailing newline through to the configure command.
        if not isinstance(name, str) or not _OPTION_RE.fullmatch(name) or len(name) > 128:
            raise HostReferenceError(f"{where}: {name!r} is not a CMake cache name")
        if name == option:
            raise HostReferenceError(f"{where}: {name} is the recipe's own option")
        if name.startswith(_RESERVED_DEFINITION_PREFIXES):
            raise HostReferenceError(f"{where}: {name} is CMake's own; a variant sets the project's options only")
        if not isinstance(value, str) or not _DEFINITION_VALUE_RE.fullmatch(value):
            raise HostReferenceError(
                f"{where}: {name} = {value!r} must be a string of 1 to 64 letters, digits and '_.+-'")
        out.append((name, value))
    return tuple(sorted(out))


def _parse_variants(data: Any, option: str, where: str) -> Tuple[ReferenceVariant, ...]:
    """The recipe's ``variants`` block: no CPU in two variants, no two variants with one build."""
    if data is None:
        return ()
    if not isinstance(data, dict) or not data or len(data) > _MAX_VARIANTS:
        raise HostReferenceError(f"{where} must map 1 to {_MAX_VARIANTS} variant names to their builds")
    from helia_core_tester.core.cpu_targets import normalize_cpu

    variants = []
    owner: Dict[str, str] = {}
    builds: Dict[Definitions, str] = {}
    for name, body in data.items():
        if not isinstance(name, str) or not _VARIANT_RE.fullmatch(name):
            raise HostReferenceError(
                f"{where}: {name!r} is not a variant name (a lower-case letter, then up to 31 of a-z, 0-9, _)")
        here = f"{where}.{name}"
        if not isinstance(body, dict):
            raise HostReferenceError(f"{here} must be a mapping with 'definitions' and 'cpus'")
        unknown = sorted(set(body) - {"definitions", "cpus"})
        if unknown:
            raise HostReferenceError(f"{here}: unknown field(s) {', '.join(map(repr, unknown))}")
        definitions = _parse_definitions(body.get("definitions"), option, f"{here}.definitions")
        if definitions in builds:
            raise HostReferenceError(f"{here}: the same definitions as {builds[definitions]!r}; name the build once")
        builds[definitions] = name
        cpus = body.get("cpus")
        if not isinstance(cpus, list) or not cpus:
            raise HostReferenceError(f"{here}.cpus must list at least one CPU")
        canon_cpus = []
        for cpu in cpus:
            try:
                canon = normalize_cpu(cpu) if isinstance(cpu, str) else None
            except ValueError:
                canon = None
            if canon is None:
                raise HostReferenceError(f"{here}.cpus: {cpu!r} is not a CPU hct builds for")
            if canon in owner:
                raise HostReferenceError(
                    f"{here}.cpus: {canon} is already recorded from "
                    f"{'this variant' if owner[canon] == name else repr(owner[canon])}")
            owner[canon] = name
            canon_cpus.append(canon)
        variants.append(ReferenceVariant(name=name, definitions=definitions, cpus=tuple(sorted(canon_cpus))))
    return tuple(sorted(variants, key=lambda v: v.name))


@dataclass(frozen=True)
class HostReference:
    manifest_path: Path
    library: str
    source_dir: Path
    archive: Path
    include_dirs: Tuple[Path, ...]
    compile_definitions: Tuple[str, ...]
    library_compile_options: Tuple[str, ...]
    link_libraries: Tuple[str, ...]
    float16_type: str
    compiler: Path
    compiler_id: str
    compiler_version: str
    key: str = ""
    # The variant definitions the build says it took (the manifest's reference_definitions).
    reference_definitions: Definitions = ()

    def compile_flags(self) -> List[str]:
        """What a translation unit compiled against the library needs."""
        flags = [f"-D{d}" for d in self.compile_definitions]
        for directory in self.include_dirs:
            flags += ["-I", str(directory)]
        return flags

    def link_inputs(self) -> List[str]:
        return [str(self.archive), *[f"-l{name}" for name in self.link_libraries]]

    def to_json(self) -> Dict[str, object]:
        return {
            "library": self.library,
            "manifest": str(self.manifest_path),
            "archive": str(self.archive),
            "float16_type": self.float16_type,
            "compiler": f"{self.compiler_id} {self.compiler_version}",
            "key": self.key,
        }


def supports(tree: Path, recipe: HostReferenceRecipe) -> bool:
    """True when the recipe's project CMakeLists.txt offers the recipe's option."""
    cmakelists = Path(tree) / recipe.project / "CMakeLists.txt"
    try:
        return recipe.option in cmakelists.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _require(cond: bool, path: Path, what: str) -> None:
    if not cond:
        raise HostReferenceError(f"host reference manifest {path}: {what}")


def _string_list(data: dict, field: str, path: Path, allow_empty: bool = False) -> Tuple[str, ...]:
    value = data.get(field)
    if not isinstance(value, list):
        raise HostReferenceError(f"host reference manifest {path}: '{field}' must be a list")
    _require(all(isinstance(v, str) and v for v in value), path, f"'{field}' must hold non-empty strings")
    _require(allow_empty or bool(value), path, f"'{field}' is empty")
    _require(len(set(value)) == len(value), path, f"'{field}' has duplicates")
    return tuple(value)


def load_manifest(path: Path, library: Optional[str] = None) -> HostReference:
    """Read and validate a manifest; every problem is a HostReferenceError."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HostReferenceError(f"host reference manifest {path} does not exist") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HostReferenceError(f"host reference manifest {path} is unreadable: {exc}") from exc
    _require(isinstance(data, dict), path, "top level must be an object")
    _require(data.get("schema") == SCHEMA, path, f"schema is {data.get('schema')!r}, expected {SCHEMA!r}")
    name = data.get("library")
    _require(isinstance(name, str) and bool(name), path, "'library' must be a non-empty string")
    _require(library is None or name == library, path, f"library is {name!r}, expected {library!r}")
    for field in ("source_dir", "archive", "float16_type"):
        _require(isinstance(data.get(field), str) and bool(data[field]), path, f"'{field}' must be a non-empty string")
    _require(data["float16_type"] in FLOAT16_TYPES, path, f"'float16_type' must be one of {FLOAT16_TYPES}")
    compiler = data.get("c_compiler")
    _require(isinstance(compiler, dict), path, "'c_compiler' must be an object")
    for field in ("path", "id", "version"):
        _require(isinstance(compiler.get(field), str) and bool(compiler[field]), path, f"'c_compiler.{field}' must be a non-empty string")

    archive = Path(data["archive"])
    _require(archive.is_absolute(), path, "'archive' must be an absolute path")
    _require(archive.is_file(), path, f"archive {archive} does not exist (is the library built?)")
    include_dirs = tuple(Path(d) for d in _string_list(data, "include_dirs", path))
    for directory in include_dirs:
        _require(directory.is_absolute() and directory.is_dir(), path, f"include dir {directory} is not an existing absolute directory")
    definitions = _string_list(data, "compile_definitions", path, allow_empty=True)
    _require(all(not d.startswith("-") for d in definitions), path, "'compile_definitions' must not carry flags")
    link_libraries = _string_list(data, "link_libraries", path, allow_empty=True)
    _require(all(not l.startswith("-") and "/" not in l for l in link_libraries), path, "'link_libraries' must be bare library names")
    taken = data.get("reference_definitions", {})
    _require(isinstance(taken, dict), path, "'reference_definitions' must be an object")
    _require(all(isinstance(k, str) and k and isinstance(v, str) for k, v in taken.items()), path,
             "'reference_definitions' must map names to strings")
    return HostReference(
        manifest_path=path,
        library=name,
        source_dir=Path(data["source_dir"]),
        archive=archive,
        include_dirs=include_dirs,
        compile_definitions=definitions,
        library_compile_options=_string_list(data, "library_compile_options", path, allow_empty=True),
        link_libraries=link_libraries,
        float16_type=data["float16_type"],
        compiler=Path(compiler["path"]),
        compiler_id=compiler["id"],
        compiler_version=compiler["version"],
        reference_definitions=tuple(sorted(taken.items())),
    )


def _input_digest(tree: Path, inputs: Sequence[str]) -> str:
    from helia_core_tester.generation.reuse import _subtree_digest

    return _subtree_digest(tree, inputs)


def _cmake() -> str:
    cmake = shutil.which("cmake")
    if cmake is None:
        raise HostReferenceError("cmake is not on PATH; the host reference is built with the library's CMake")
    return cmake


def _tool_version(tool: str) -> str:
    try:
        proc = subprocess.run([tool, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HostReferenceError(f"`{tool} --version` failed: {exc}") from exc
    lines = (proc.stdout or "").strip().splitlines()
    return lines[0] if lines else ""


def host_reference_key(tree: Path, recipe: HostReferenceRecipe, cc: str, cmake: str) -> str:
    payload = {
        "schema": _CACHE_SCHEMA,
        "recipe": [recipe.library, recipe.option, recipe.manifest, list(recipe.build_inputs), recipe.project],
        "inputs": _input_digest(tree, recipe.build_inputs),
        "compiler": compiler_identity(cc),
        "cmake": _tool_version(cmake),
    }
    # Only a variant adds to the payload, so the plain build keeps the key it had.
    if recipe.definitions:
        payload["definitions"] = [list(pair) for pair in recipe.definitions]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def default_cache_root() -> Path:
    from helia_core_tester.core.discovery import find_repo_root

    return find_repo_root() / "artifacts" / "host_reference"


def _tail(text: str) -> str:
    return "\n".join((text or "").strip().splitlines()[-_LOG_TAIL_LINES:])


def _run(cmd: List[str], what: str, timeout: int) -> None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise HostReferenceError(f"host reference {what} timed out after {timeout}s: {' '.join(cmd)}") from exc
    except OSError as exc:
        raise HostReferenceError(f"host reference {what} could not start: {exc}") from exc
    if proc.returncode != 0:
        raise HostReferenceError(
            f"host reference {what} failed (exit {proc.returncode}): {' '.join(cmd)}\n{_tail(proc.stdout + proc.stderr)}"
        )


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve() or os.path.samefile(a, b)
    except OSError:
        return False


def _validated(manifest: Path, tree: Path, recipe: HostReferenceRecipe, cc: str, key: str) -> HostReference:
    ref = load_manifest(manifest, library=recipe.library)
    if not _same_file(ref.source_dir, tree):
        raise HostReferenceError(f"host reference manifest {manifest} describes {ref.source_dir}, not {tree}")
    if not _same_file(ref.compiler, Path(cc)):
        raise HostReferenceError(f"host reference manifest {manifest} was built by {ref.compiler}, not {cc}")
    if ref.reference_definitions != recipe.definitions:
        said = ", ".join(f"{k}={v}" for k, v in ref.reference_definitions) or "none"
        asked = ", ".join(f"{k}={v}" for k, v in recipe.definitions) or "none"
        raise HostReferenceError(
            f"host reference manifest {manifest}: the build was configured with variant definitions ({asked}) "
            f"but its 'reference_definitions' says {said}; a project that ignores a definition would record "
            "the plain goldens under the variant's name")
    return HostReference(**{**ref.__dict__, "key": key})


def ensure_host_reference(
    tree: Path,
    recipe: HostReferenceRecipe,
    cache_root: Optional[Path] = None,
    cc: Optional[str] = None,
    jobs: Optional[int] = None,
) -> HostReference:
    """Build (or reuse) the library's host reference and return its validated manifest."""
    tree = Path(tree).resolve()
    if not tree.is_dir():
        raise HostReferenceError(f"{tree} is not a directory")
    if not supports(tree, recipe):
        raise HostReferenceError(
            f"{tree} has no host reference build: {tree / recipe.project / 'CMakeLists.txt'} "
            f"does not offer {recipe.option}"
        )
    if jobs is not None and jobs < 1:
        raise HostReferenceError(f"jobs must be >= 1, got {jobs}")
    cmake = _cmake()
    cc = cc or find_host_cc()
    key = host_reference_key(tree, recipe, cc, cmake)
    root = Path(cache_root) if cache_root is not None else default_cache_root()
    final = root / key
    build_dir = final / "build"
    manifest = build_dir / recipe.manifest
    stamp = final / _STAMP

    if stamp.is_file():
        return _validated(manifest, tree, recipe, cc, key)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(root / f".{key}.lock"):
        if stamp.is_file():
            return _validated(manifest, tree, recipe, cc, key)
        if final.exists():
            shutil.rmtree(final)
        build_dir.mkdir(parents=True)
        try:
            _run(
                [cmake, "-S", str(tree / recipe.project), "-B", str(build_dir), f"-D{recipe.option}=ON",
                 f"-DCMAKE_C_COMPILER={cc}", *[f"-D{name}={value}" for name, value in recipe.definitions]],
                "configure",
                _CONFIGURE_TIMEOUT_S,
            )
            if not manifest.is_file():
                raise HostReferenceError(
                    f"{recipe.library} configured with {recipe.option}=ON but wrote no {recipe.manifest}"
                )
            _run(
                [cmake, "--build", str(build_dir), "--parallel", str(jobs or os.cpu_count() or 4)],
                "build",
                _BUILD_TIMEOUT_S,
            )
            ref = _validated(manifest, tree, recipe, cc, key)
            stamp.write_text(json.dumps({"key": key, **ref.to_json()}, indent=2) + "\n", encoding="utf-8")
        except BaseException:
            shutil.rmtree(final, ignore_errors=True)
            raise
    return ref
