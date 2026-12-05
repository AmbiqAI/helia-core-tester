"""Bridge real generated CMSIS-NN kernel tests (descriptor.yaml + golden C arrays
produced by `helia_core_tester generate`) into hardware CaseBundles so they can
be streamed to and executed on real hardware over HCTP/RTT, instead of only the
hand-authored synthetic demo cases in case_bundle.py.

Bridged (family, operator) pairs are registered in `_BUILDERS` below. Builders own
header/source extraction, admission and per-operator policy; shared assembly stages
write blobs and the ordered manifest without inferring those policies. The
kernel_id sent to firmware for each is looked up from the shared registry in
`assets/kernel_registry.yaml` via `kernel_registry.py` -- see that file's header comment
for the full list of currently-bridged kernels and how to add new ones.

Anything not in `_BUILDERS` (or that fails dtype/shape preconditions inside a builder)
raises UnsupportedGeneratedTestError with a clear reason so callers can skip/report it
instead of silently fabricating results.
"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np
import yaml

from .case_bundle import (
    DEGENERATE_REASON_KEY, BlobInfo, CaseBundle, _blob_info, _case_root, _manifest_blob_entry, _write_blob, _write_manifest,
)
from .kernel_registry import (
    AmbiguousKernelError,
    UnknownKernelError,
    check_blob_contract,
    lookup_entry_id,
    lookup_kernel_id,
)
from .pathutil import display_path
from helia_core_tester.generation.io.descriptors import descriptor_matches_op
from helia_core_tester.generation.kernel_dispatch import autovectorize_declines_if
from helia_core_tester.generation.io.dtypes import (
    default_comparison_for_dtype,
    descriptor_matches_dtype_filter,
    normalize_dtype,
    resolve_comparison,
)
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder


class UnsupportedGeneratedTestError(Exception):
    """Raised when a generated test's operator/dtype isn't bridgeable to real firmware dispatch yet."""


def _kernel_id(project_root, **lookup):
    """``lookup_kernel_id`` with the conversion its own contract asks callers to make.

    An unregistered (family, operator, dtype) tuple is a case this bridge cannot
    map to firmware dispatch, which is precisely what UnsupportedGeneratedTestError
    means: callers already catch it and skip. Letting the raw UnknownKernelError
    escape instead aborts the whole bundle run over one unbridgeable case, so a
    descriptor family gaining a dtype the registry does not carry -- float GATHER
    is the case that exposed this -- takes every other case down with it.

    An ambiguous registry is the opposite situation and stays fatal. Skipping there would
    turn a self-contradicting registry into a quiet drop of every case for the duplicated
    tuple, reported only by a skip count that fails nothing.
    """
    try:
        return lookup_kernel_id(project_root, **lookup)
    except AmbiguousKernelError:
        # Deliberately not converted. A registry holding two entries for one tuple is
        # corrupt data, not a gap: converting it would silently drop every case for that
        # tuple from the run behind a "skipped N" line that fails nothing.
        raise
    except UnknownKernelError as exc:
        raise UnsupportedGeneratedTestError(str(exc)) from exc


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return (value + alignment - 1) // alignment * alignment


def _check_case_arena_capacity(generated_test: GeneratedTestCase, manifest: dict, blobs: tuple[BlobInfo, ...]) -> None:
    """Retained as a compatibility hook; capacity is negotiated from target TARGET_INFO."""
    del generated_test, manifest, blobs


@dataclass(frozen=True)
class GeneratedTestCase:
    """A discovered generated-test directory paired with its parsed descriptor."""

    name: str
    cpu: str
    family: str
    directory: Path
    descriptor: dict
    suite: str = "int"
    board: str | None = None

    @property
    def target(self) -> str:
        """Staging key: the board, else the CPU."""
        return self.board or self.cpu


HW_CASE_SUFFIX = "_hw_generated"


@dataclass(frozen=True)
class CaseSelection:
    """Op, dtype and case-id filters (OR within, AND across).

    `ops` and `dtypes` match exactly like `generate --op/--dtype`.
    `case_ids` take a test name or its `_hw_generated` case id."""

    ops: tuple[str, ...] = ()
    dtypes: tuple[str, ...] = ()
    case_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Fail on bad dtypes before any I/O.
        object.__setattr__(self, "dtypes", tuple(normalize_dtype(d) for d in self.dtypes))
        bare = (i.removesuffix(HW_CASE_SUFFIX) for i in self.case_ids)
        object.__setattr__(self, "case_ids", tuple(dict.fromkeys(bare)))

    def matches(self, name: str, descriptor: dict) -> bool:
        if self.case_ids and name not in self.case_ids:
            return False
        if self.ops and not any(descriptor_matches_op(descriptor, op) for op in self.ops):
            return False
        return not self.dtypes or any(descriptor_matches_dtype_filter(descriptor, d) for d in self.dtypes)

    def unmatched_ids(self, names: list[str]) -> list[str]:
        """Requested ids absent from these test names."""
        return [i for i in self.case_ids if i not in set(names)]


_INT_ARRAY_RE = re.compile(r"=\s*\{([^}]*)\}")
_CMSIS_NN_STATUS_CODES = {
    "ARM_CMSIS_NN_SUCCESS": 0,
    "ARM_CMSIS_NN_ARG_ERROR": -1,
    "ARM_CMSIS_NN_NO_IMPL_ERROR": -2,
}
_NULL_ARG_INPUT0_BIT = 1 << 0
_NULL_ARG_INPUT1_BIT = 1 << 1
_NULL_ARG_INPUT2_BIT = 1 << 2
_NULL_ARG_PARAMS_BIT = 1 << 3
_NULL_ARG_OUTPUT_BIT = 1 << 4


def _find_header_file(directory: Path) -> Path:
    includes_dir = directory / "includes"
    candidates = sorted(includes_dir.glob("*.h")) if includes_dir.is_dir() else []
    if not candidates:
        candidates = sorted(directory.glob("*.h"))
    if not candidates:
        raise UnsupportedGeneratedTestError(f"No generated header (.h) found under {directory}")
    return candidates[0]


def _find_source_file(directory: Path) -> Path:
    candidates = sorted(directory.glob("*.c"))
    if not candidates:
        raise UnsupportedGeneratedTestError(f"No generated source (.c) found under {directory}")
    return candidates[0]


def _load_generation_sidecar(directory: Path) -> dict | None:
    """Load the structured `<name>_<suffix>.sidecar.json` written alongside a generated
    test's .c/.h source (see OperationBase._write_op_outputs()), if one exists.

    The sidecar is rendered from the *same* fully-resolved Jinja context used to produce
    the .c file, so its `scalars` dict is guaranteed in sync with the actual generated
    kernel call -- letting bridge builders read scalar call args structurally instead of
    regex-extracting them from generated C source via `_extract_call_args()`. Not every
    op-generator file emits a sidecar yet (only those routed through
    `_write_op_outputs()`); callers must fall back to regex extraction when this returns
    None.
    """
    candidates = sorted(directory.glob("*.sidecar.json"))
    if not candidates:
        return None
    import json

    return json.loads(candidates[0].read_text(encoding="utf-8"))


def _extract_call_args(source_text: str, function_name: str, *, expected_count: int) -> list[str]:
    """Extract the positional argument expressions from the first `function_name(...)` call
    in `source_text` (as generated by the standalone test-harness templates).

    Elementwise ops (unlike Convolve's `cmsis_nn_conv_params` struct) don't have a named
    scalar-params struct in the generated header -- their quant scalars are inlined directly
    as call arguments (with `// name` or `/* name */` comments) in the generated `.c` file. This is
    positional/fragile by nature (relies on the generator's fixed CMSIS-NN argument order),
    so callers must pass `expected_count` to fail loudly on any drift instead of silently
    misreading arguments.
    """
    pattern = re.compile(rf"\b{re.escape(function_name)}\s*\((.*?)\);", re.DOTALL)
    match = pattern.search(source_text)
    if match is None:
        raise UnsupportedGeneratedTestError(f"Could not find call to `{function_name}(...)` in generated source")
    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group(1), flags=re.DOTALL)
    args = [a.strip() for a in body.split(",") if a.strip() != ""]
    if len(args) != expected_count:
        raise UnsupportedGeneratedTestError(
            f"Call to `{function_name}(...)` has {len(args)} arguments, expected {expected_count} -- "
            f"the generator's argument order/signature may have changed; positional extraction is unsafe."
        )
    return args


def _extract_array(header_text: str, array_name: str) -> list[int]:
    pattern = re.compile(rf"\b{re.escape(array_name)}\s*(?:\[[^\]]*\])?\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    match = pattern.search(header_text)
    if match is None:
        raise UnsupportedGeneratedTestError(f"Could not find array `{array_name}` in generated header")
    raw = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group(1), flags=re.DOTALL)
    values = [v.strip() for v in raw.replace("\n", " ").split(",") if v.strip() != ""]
    return [int(v) for v in values]


def _extract_float_array(header_text: str, array_name: str) -> list[float]:
    """Same as `_extract_array()` but for float32/float16 arrays (values written with an `f`
    suffix, e.g. `0.133486f`, optionally preceded by a `(float16_t)` cast for FP16 arrays) --
    used by Quantize (float input), Dequantize (float expected output), and the FP32/FP16
    data-movement operators."""
    pattern = re.compile(rf"\b{re.escape(array_name)}\s*(?:\[[^\]]*\])?\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    match = pattern.search(header_text)
    if match is None:
        raise UnsupportedGeneratedTestError(f"Could not find array `{array_name}` in generated header")
    raw = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group(1), flags=re.DOTALL)
    raw = re.sub(r"\(\s*float16_t\s*\)", "", raw)
    values = [v.strip() for v in raw.replace("\n", " ").split(",") if v.strip() != ""]
    return [float(v.rstrip("fF")) for v in values]


def _extract_bool_array(header_text: str, array_name: str) -> list[bool]:
    pattern = re.compile(rf"\b{re.escape(array_name)}\s*(?:\[[^\]]*\])?\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    match = pattern.search(header_text)
    if match is None:
        raise UnsupportedGeneratedTestError(f"Could not find array `{array_name}` in generated header")
    raw = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group(1), flags=re.DOTALL)
    values = [v.strip() for v in raw.replace("\n", " ").split(",") if v.strip() != ""]
    result: list[bool] = []
    for value in values:
        lowered = value.lower()
        if lowered == "true":
            result.append(True)
        elif lowered == "false":
            result.append(False)
        else:
            raise UnsupportedGeneratedTestError(f"Array `{array_name}` contains non-bool value {value!r}")
    return result


def _extract_typed_array(header_text: str, array_name: str, dtype: str) -> np.ndarray:
    if dtype == "BOOL":
        return np.array(_extract_bool_array(header_text, array_name), dtype=np.bool_)
    if dtype == "FP32":
        return np.array(_extract_float_array(header_text, array_name), dtype=np.float32)
    if dtype == "FP16":
        return np.array(_extract_float_array(header_text, array_name), dtype=np.float16)
    numpy_dtype = {
        "S8": np.int8,
        "S16": np.int16,
        "S32": np.int32,
        "S64": np.int64,
    }.get(dtype)
    if numpy_dtype is None:
        raise UnsupportedGeneratedTestError(f"Unsupported array dtype {dtype!r} for `{array_name}`")
    return np.array(_extract_array(header_text, array_name), dtype=numpy_dtype)


def _extract_array_if_present(header_text: str, array_name: str, dtype: str) -> np.ndarray | None:
    try:
        return _extract_typed_array(header_text, array_name, dtype)
    except UnsupportedGeneratedTestError:
        return None


def _extract_all_call_args(source_text: str, function_name: str, *, expected_count: int) -> list[list[str]]:
    pattern = re.compile(rf"\b{re.escape(function_name)}\s*\((.*?)\);", re.DOTALL)
    matches = list(pattern.finditer(source_text))
    if not matches:
        raise UnsupportedGeneratedTestError(f"Could not find call to `{function_name}(...)` in generated source")
    parsed: list[list[str]] = []
    for match in matches:
        body = re.sub(r"/\*.*?\*/|//[^\n]*", "", match.group(1), flags=re.DOTALL)
        args = [a.strip() for a in body.split(",") if a.strip() != ""]
        if len(args) != expected_count:
            continue
        parsed.append(args)
    if not parsed:
        raise UnsupportedGeneratedTestError(
            f"Could not find a concrete call to `{function_name}(...)` with {expected_count} arguments in generated source"
        )
    return parsed


def _extract_first_cmsis_function_name(source_text: str) -> str:
    """The first `arm_*(` call in the source. The harness's parity assert spells the return type
    `arm_cmsis_nn_status (` ahead of any call, so the status type is not a candidate."""
    for match in re.finditer(r"\b(arm_[A-Za-z0-9_]+)\s*\(", source_text):
        if match.group(1) != "arm_cmsis_nn_status":
            return str(match.group(1))
    raise UnsupportedGeneratedTestError("Could not find a CMSIS-NN `arm_*` call in generated source")


def _comparison_from_generated_source(source_text: str) -> dict[str, int | float | str]:
    for args in _extract_all_call_args(source_text, "HELIA_VALIDATE_OUTPUTS", expected_count=9):
        mode = args[0].strip()
        if mode not in {"EXACT_INT", "TOLERANT_INT", "BOOL", "FLOAT", "NONE"}:
            continue
        tolerance = int(str(args[4]).rstrip("fF"))
        atol = float(str(args[5]).rstrip("fF"))
        rtol = float(str(args[6]).rstrip("fF"))
        if mode == "EXACT_INT":
            return {"mode": "exact_int"}
        if mode == "TOLERANT_INT":
            return {"mode": "tolerant_int", "tolerance": tolerance}
        if mode == "BOOL":
            return {"mode": "bool"}
        if mode == "FLOAT":
            return {"mode": "float", "atol": atol, "rtol": rtol}
        if mode == "NONE":
            return {"mode": "none"}
    raise UnsupportedGeneratedTestError("Could not find a concrete HELIA_VALIDATE_OUTPUTS(...) call in generated source")


_FLOAT_ROUTE_FEATURES = {
    autovectorize_declines_if("float16_t"): "mve_f16",
    autovectorize_declines_if("float"): "mvef",
}
_ROUTED_VALIDATION = re.compile(
    r"^[ \t]*#if[ \t]+(?P<cond>" + "|".join(map(re.escape, _FLOAT_ROUTE_FEATURES)) + r")[ \t]*\n"
    r"(?P<scalar>.*?)^[ \t]*#else[ \t]*\n(?P<vector>.*?)^[ \t]*#endif\b[^\n]*\n?",
    re.DOTALL | re.MULTILINE,
)


def _board_float_route(source: str, cpu: Optional[str]) -> str:
    """`source` with each routed validation (validation.j2's routed_validation_outputs) reduced to the
    branch the board's firmware compiles. Board firmware never defines the coverage-only
    HELIA_CMSIS_NN_FLOAT_AUTOVECTORIZE, so the scalar branch applies exactly when the CPU lacks the
    MVE float feature the condition names."""
    if _ROUTED_VALIDATION.search(source) is None:
        return source
    if cpu is None:
        raise ValueError("a routed float validation needs the board CPU to pick its branch")
    from helia_core_tester.generation.kernel_gate import cpu_features

    features = cpu_features(cpu)  # ValueError on an unknown CPU
    return _ROUTED_VALIDATION.sub(
        lambda m: m.group("vector" if _FLOAT_ROUTE_FEATURES[m.group("cond")] in features else "scalar"), source)


def _emitted_float_comparison(directory: Path, resolved: dict, cpu: Optional[str] = None) -> dict:
    """A float case's comparison as its generated source states it: the generator may tighten the
    descriptor's comparison to the kernel-faithful tolerance or widen it by a derived bound, and the
    hardware leg must judge the case the way the FVP leg does. A routed comparison takes the branch
    `cpu`'s firmware compiles. Non-float cases keep `resolved`."""
    if resolved.get("mode") != "float":
        return resolved
    try:
        source = _find_source_file(directory).read_text(encoding="utf-8")
    except (UnsupportedGeneratedTestError, OSError):
        return resolved
    source = _board_float_route(source, cpu)
    try:
        emitted = _comparison_from_generated_source(source)
        if emitted.get("mode") == "float":
            return emitted
    except (UnsupportedGeneratedTestError, ValueError):
        pass
    try:
        masked = _extract_all_call_args(source, "HELIA_VALIDATE_FLOATS_MASKED", expected_count=8)
        atol, rtol = (float(str(masked[0][i]).strip().rstrip("fF")) for i in (4, 5))
    except (UnsupportedGeneratedTestError, ValueError, IndexError):
        return resolved
    return {**resolved, "mode": "float", "atol": atol, "rtol": rtol}


def _extract_expected_status_from_source(source_text: str) -> str | None:
    match = re.search(
        r'HELIA_VALIDATE_EXPECTED_STATUS\(\s*"[^"]+"\s*,\s*status\s*,\s*(ARM_CMSIS_NN_[A-Z_]+)\s*\)',
        source_text,
        re.DOTALL,
    )
    return None if match is None else str(match.group(1))


def _resolve_cmsis_nn_status_code(status_name: str) -> int:
    try:
        return _CMSIS_NN_STATUS_CODES[status_name]
    except KeyError as exc:
        raise UnsupportedGeneratedTestError(f"Unsupported CMSIS-NN status name {status_name!r}.") from exc


def _status_comparison(expected_status_name: str) -> dict[str, int | str]:
    return {
        "mode": "exact_status",
        "expected_status": _resolve_cmsis_nn_status_code(expected_status_name),
        "expected_status_name": expected_status_name,
    }


def _extract_scalar(header_text: str, struct_name: str, field: str) -> int:
    struct_pattern = re.compile(rf"\b{re.escape(struct_name)}\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    struct_match = struct_pattern.search(header_text)
    if struct_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find struct `{struct_name}` in generated header")
    body = struct_match.group(1)
    field_pattern = re.compile(rf"\.{re.escape(field)}\s*=\s*(-?\d+)")
    field_match = field_pattern.search(body)
    if field_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find field `.{field}` on struct `{struct_name}`")
    return int(field_match.group(1))


def _extract_enum_scalar(header_text: str, struct_name: str, field: str) -> str:
    """Extracts a `.field = SOME_ENUM_NAME` identifier value (as opposed to a numeric
    literal, see `_extract_scalar`) from a generated struct initializer -- used for e.g.
    `.weight_format = ARM_NN_WEIGHT_FORMAT_STANDARD` / `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`."""
    struct_pattern = re.compile(rf"\b{re.escape(struct_name)}\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    struct_match = struct_pattern.search(header_text)
    if struct_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find struct `{struct_name}` in generated header")
    body = struct_match.group(1)
    field_pattern = re.compile(rf"\.{re.escape(field)}\s*=\s*(\w+)")
    field_match = field_pattern.search(body)
    if field_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find field `.{field}` on struct `{struct_name}`")
    return field_match.group(1)


def _extract_bool_scalar(header_text: str, struct_name: str, field: str) -> bool:
    struct_pattern = re.compile(rf"\b{re.escape(struct_name)}\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    struct_match = struct_pattern.search(header_text)
    if struct_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find struct `{struct_name}` in generated header")
    body = struct_match.group(1)
    field_pattern = re.compile(rf"\.{re.escape(field)}\s*=\s*(true|false)")
    field_match = field_pattern.search(body)
    if field_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find field `.{field}` on struct `{struct_name}`")
    return field_match.group(1) == "true"

def _extract_bare_scalar(header_text: str, variable_name: str) -> int | None:
    """Extract a plain `static int32_t <variable_name> = <value>;` declaration (as opposed
    to `_extract_array()`'s `<name>[] = {...}` or `_extract_scalar()`'s struct-field form).
    Used by FullyConnected, whose per-tensor-quantized descriptors emit a bare
    `..._multiplier_val`/`..._shift_val` scalar instead of a `..._multiplier[]`/`..._shift[]`
    array. Returns None (rather than raising) when not found, so callers can fall back to
    `_extract_array()` for the per-channel case.
    """
    pattern = re.compile(rf"\b{re.escape(variable_name)}\s*=\s*(-?\d+)\s*;")
    match = pattern.search(header_text)
    return int(match.group(1)) if match is not None else None


def _extract_define_int(source_text: str, name: str) -> int:
    pattern = re.compile(rf"^\s*#define\s+{re.escape(name)}\s+\(?(-?\d+|true|false)\)?\s*$", re.MULTILINE)
    match = pattern.search(source_text)
    if match is None:
        raise UnsupportedGeneratedTestError(f"Could not find #define `{name}` in generated source")
    return {"true": 1, "false": 0}.get(match.group(1)) if match.group(1) in ("true", "false") else int(match.group(1))


def _extract_array_c_type(header_text: str, array_name: str) -> str | None:
    """Element C type of `array_name`'s definition (e.g. `int32_t`), None when not declared as an array."""
    pattern = re.compile(rf"\b([A-Za-z_][A-Za-z0-9_]*)\s+{re.escape(array_name)}\s*\[[^\]]*\]\s*=")
    match = pattern.search(header_text)
    return match.group(1) if match else None


def _extract_null_pointer_decl(header_text: str, variable_name: str) -> bool:
    pattern = re.compile(rf"\b{re.escape(variable_name)}\s*=\s*NULL\s*;")
    return pattern.search(header_text) is not None


def _extract_dims(header_text: str, struct_name: str) -> dict[str, int]:
    struct_pattern = re.compile(rf"\b{re.escape(struct_name)}\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    match = struct_pattern.search(header_text)
    if match is None:
        raise UnsupportedGeneratedTestError(f"Could not find dims struct `{struct_name}` in generated header")
    body = match.group(1)
    dims: dict[str, int] = {}
    for field in ("n", "h", "w", "c"):
        field_match = re.search(rf"\.{field}\s*=\s*(-?\d+)", body)
        if field_match is None:
            raise UnsupportedGeneratedTestError(f"Dims struct `{struct_name}` missing field `.{field}`")
        dims[field] = int(field_match.group(1))
    return dims


def _extract_nested_scalar(header_text: str, struct_name: str, nested_field: str, field: str) -> int:
    """Extract `.field` from a nested sub-struct inside `struct_name`. Two nested-struct
    initializer styles are seen across generated headers: braced (e.g.
    `.padding = {.w = 0, .h = 0}`, used by Convolve/DepthwiseConv's cmsis_nn_conv_params/
    cmsis_nn_dw_conv_params) and flattened-dotted (e.g. `.padding.w = 0`, used by
    Pooling's cmsis_nn_pool_params) -- both are tried here since `struct_name` may have
    multiple nested `{w, h}`/`{min, max}` sub-fields, so a flat search for `.h`/`.w`/`.min`
    across the whole struct body could match the wrong one either way.
    """
    struct_pattern = re.compile(rf"\b{re.escape(struct_name)}\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    struct_match = struct_pattern.search(header_text)
    if struct_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find struct `{struct_name}` in generated header")
    body = struct_match.group(1)

    dotted_pattern = re.compile(rf"\.{re.escape(nested_field)}\.{re.escape(field)}\s*=\s*(-?\d+)")
    dotted_match = dotted_pattern.search(body)
    if dotted_match is not None:
        return int(dotted_match.group(1))

    nested_pattern = re.compile(rf"\.{re.escape(nested_field)}\s*=\s*\{{([^}}]*)\}}")
    nested_match = nested_pattern.search(body)
    if nested_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find nested field `.{nested_field}` on struct `{struct_name}`")
    nested_body = nested_match.group(1)
    field_pattern = re.compile(rf"\.{re.escape(field)}\s*=\s*(-?\d+)")
    field_match = field_pattern.search(nested_body)
    if field_match is None:
        raise UnsupportedGeneratedTestError(
            f"Could not find field `.{field}` on nested `.{nested_field}` of struct `{struct_name}`"
        )
    return int(field_match.group(1))


def _extract_nested_float_scalar(header_text: str, struct_name: str, nested_field: str, field: str) -> float:
    """Float counterpart of `_extract_nested_scalar()` -- for F32 pooling's
    `cmsis_nn_pool_params_f32.activation.{min,max}`, which are real floats (e.g.
    `1.0e+30f`), not the int32 clamps every other adapter's activation.min/max uses."""
    struct_pattern = re.compile(rf"\b{re.escape(struct_name)}\s*=\s*\{{(.*?)\}}\s*;", re.DOTALL)
    struct_match = struct_pattern.search(header_text)
    if struct_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find struct `{struct_name}` in generated header")
    body = struct_match.group(1)

    float_re = r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)[fF]?"
    dotted_pattern = re.compile(rf"\.{re.escape(nested_field)}\.{re.escape(field)}\s*=\s*{float_re}")
    dotted_match = dotted_pattern.search(body)
    if dotted_match is not None:
        return float(dotted_match.group(1))

    nested_pattern = re.compile(rf"\.{re.escape(nested_field)}\s*=\s*\{{([^}}]*)\}}")
    nested_match = nested_pattern.search(body)
    if nested_match is None:
        raise UnsupportedGeneratedTestError(f"Could not find nested field `.{nested_field}` on struct `{struct_name}`")
    nested_body = nested_match.group(1)
    field_pattern = re.compile(rf"\.{re.escape(field)}\s*=\s*{float_re}")
    field_match = field_pattern.search(nested_body)
    if field_match is None:
        raise UnsupportedGeneratedTestError(
            f"Could not find field `.{field}` on nested `.{nested_field}` of struct `{struct_name}`"
        )
    return float(field_match.group(1))


def _shape_to_padded_nhwc(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    if len(shape) > 4:
        raise UnsupportedGeneratedTestError(f"Only ranks up to 4 are bridgeable, got shape {shape}.")
    padded = list(int(x) for x in shape) + [1] * (4 - len(shape))
    return int(padded[0]), int(padded[1]), int(padded[2]), int(padded[3])


def _dims_dict_to_shape(dims: dict[str, int], rank: int = 4) -> tuple[int, ...]:
    ordered = (int(dims["n"]), int(dims["h"]), int(dims["w"]), int(dims["c"]))
    if rank < 1 or rank > 4:
        raise UnsupportedGeneratedTestError(f"Only ranks in [1, 4] are bridgeable, got rank={rank}.")
    return ordered[:rank]


def _shape_product(shape: tuple[int, ...]) -> int:
    return int(np.prod(shape, dtype=np.int64))


def _reshape_generated_prefix(
    flat: np.ndarray,
    shape: tuple[int, ...],
    *,
    generated_test: GeneratedTestCase,
    tensor_name: str,
    context: str,
) -> np.ndarray:
    """Reshape the first dims-implied slice of a generated tensor.

    Some real generated standalone harnesses export full multi-batch input/output arrays
    even though the header `cmsis_nn_dims` they pass to CMSIS-NN hardcode `.n = 1`; the
    harness itself therefore only validates the first batch slice. To mirror that existing
    standalone/FVP behavior exactly, accept oversized arrays here and truncate them to the
    first `prod(shape)` elements before reshaping. Undersized arrays remain a hard error.
    """
    expected_size = _shape_product(shape)
    if flat.size < expected_size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated {tensor_name} array size ({flat.size}) is smaller than the "
            f"header dims product ({expected_size}) for {context}."
        )
    if flat.size == expected_size:
        return flat.reshape(shape)
    return flat[:expected_size].reshape(shape)


def _is_convolve_1x1(input_dims: dict[str, int], filter_dims: dict[str, int], *, pad_h: int, pad_w: int, dilation_h: int, dilation_w: int) -> bool:
    return (
        pad_w == 0
        and pad_h == 0
        and filter_dims["w"] == 1
        and filter_dims["h"] == 1
        and dilation_w == 1
        and dilation_h == 1
        and input_dims["c"] == filter_dims["c"]
    )


def _is_convolve_1x1_fast(*, stride_h: int, stride_w: int) -> bool:
    return stride_w == 1 and stride_h == 1


def _calculate_convolve_s4_scratch_bytes(
    input_dims: dict[str, int],
    filter_dims: dict[str, int],
    output_dims: dict[str, int],
    *,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
) -> int:
    if _is_convolve_1x1(input_dims, filter_dims, pad_h=pad_h, pad_w=pad_w, dilation_h=dilation_h, dilation_w=dilation_w):
        return 0
    # Bound every non-1x1 route's sizer.
    return TemplateContextBuilder.calculate_buffer_size_max(input_dims, filter_dims, output_dims, output_dtype="S8")


def _calculate_depthwise_conv_s4_scratch_bytes(
    input_dims: dict[str, int],
    filter_dims: dict[str, int],
    output_dims: dict[str, int],
    *,
    dilation_h: int,
    dilation_w: int,
) -> int:
    if (
        input_dims["n"] == 1
        and input_dims["c"] == output_dims["c"]
        and dilation_h == 1
        and dilation_w == 1
    ):
        return TemplateContextBuilder.calculate_depthwise_buffer_size_max(
            input_dims,
            filter_dims,
            output_dims,
            output_dtype="S8",
        )
    return 0


def _with_weight_sums(scratch: int, channels: int) -> int:
    """Mirror place_weight_sums: aligned int32 sums."""
    return _align_up(int(scratch), 16) + channels * 4


def _entry_ctx_buffer(descriptor: Optional[Mapping[str, Any]]) -> Optional[tuple[str, str]]:
    """(record id, buffer) of the manifest record whose sized ctx buffer a descriptor's entry takes, else None."""
    if not descriptor or not descriptor.get("entry"):
        return None
    from helia_core_tester.contract import render
    from helia_core_tester.generation.entry import ENTRY_IMPLEMENTATION_KEY, apply_entry_manifest, ctx_buffer

    contracts = render.load_current_contracts()
    if not contracts.present:
        return None
    desc = apply_entry_manifest(descriptor, contracts)
    record_id = desc.get(ENTRY_IMPLEMENTATION_KEY)
    if record_id is None:
        return None
    record = next(r for r in contracts.implementations_of(str(desc["entry"]).strip()) if r.id == record_id)
    buffer = ctx_buffer(record, f"{desc.get('name', '<unnamed>')}: entry {desc['entry']!r}")
    return (record_id, buffer.name) if buffer is not None and buffer.size_query is not None else None


def _depthwise_s8_scratch_bytes(
    input_dims: dict[str, int], filter_dims: dict[str, int], output_dims: dict[str, int], *, ch_mult: int,
    stride: tuple[int, int], padding: tuple[int, int], dilation: tuple[int, int],
    descriptor: Optional[Mapping[str, Any]] = None,
) -> int:
    """The wrapper's scratch on every build (the checkout's planner, which counts the DW->conv route's
    transposed filter too) or, for a manifest entry, the larger of that and its ctx buffer's, plus weight sums."""
    from helia_core_tester.contract import planner
    from helia_core_tester.generation.ops.ConvolutionFunctions.depthwise_conv import dw_operands

    dims = {name: tuple(int(d[k]) for k in "nhwc") for name, d in
            (("input_dims", input_dims), ("filter_dims", filter_dims), ("output_dims", output_dims))}
    layer = dict(dims, ch_mult=int(ch_mult), stride=tuple(stride), padding=tuple(padding), dilation=tuple(dilation))
    scratch = planner.planned_ctx_bytes("depthwise_conv_wrapper_s8", None, **layer)
    entry = _entry_ctx_buffer(descriptor)
    if entry is not None:
        scratch = max(scratch, planner.planned_buffer_bytes(*entry, None, **dw_operands(layer)))
    return _with_weight_sums(scratch, output_dims["c"])


def discover_generated_tests(
    project_root: Path,
    *,
    cpu: str = "cortex-m55",
    family: str = "ConvolutionFunctions",
    name_filter: str | None = None,
    limit: int | None = None,
    suite: str = "int",
    select: CaseSelection | None = None,
    tests_root: Path | None = None,
) -> list[GeneratedTestCase]:
    """Discover generated-test directories with a parseable descriptor.yaml under
    artifacts/generated_tests/<suite>/<cpu>/<family>. `suite="int"` (default) covers the
    quantized/S4/S8/S16/S32 test tree; `suite="float"` covers the FP16/FP32 tree.
    `select` filters before `limit` counts. `tests_root` replaces project_root as the tree."""
    root = (tests_root or project_root) / "artifacts" / "generated_tests" / suite / cpu / family
    if not root.is_dir():
        return []
    results: list[GeneratedTestCase] = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        descriptor_path = directory / "descriptor.yaml"
        if not descriptor_path.is_file():
            continue
        name = directory.name
        if name_filter is not None and name_filter not in name:
            continue
        descriptor = yaml.safe_load(descriptor_path.read_text(encoding="utf-8"))
        if select is not None and not select.matches(name, descriptor):
            continue
        descriptor["resolved_comparison"] = _emitted_float_comparison(
            directory,
            resolve_comparison(descriptor, descriptor.get("resolved_tensor_dtypes")),
            cpu,
        )
        results.append(GeneratedTestCase(name=name, cpu=cpu, family=family, directory=directory, descriptor=descriptor, suite=suite))
        if limit is not None and len(results) >= limit:
            break
    return results


def _persist_nonfinite_mask(generated_test: GeneratedTestCase, bundle: CaseBundle) -> None:
    """Carry the emitted don't-care bitmap; zeroed golden values cannot recover it."""
    if str(generated_test.descriptor.get("nonfinite_policy", "strict")).strip().lower() != "mask":
        return
    try:
        source = _find_source_file(generated_test.directory).read_text(encoding="utf-8")
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.DOTALL)
        source = _board_float_route(source, generated_test.cpu)
        header = _find_header_file(generated_test.directory).read_text(encoding="utf-8")
        if len(re.findall(r"\bHELIA_VALIDATE_FLOATS_MASKED\s*\(", source)) != 1:
            raise ValueError("missing or ambiguous masked validation calls")
        calls = _extract_all_call_args(source, "HELIA_VALIDATE_FLOATS_MASKED", expected_count=8)
        if len(calls) != 1:
            raise ValueError("ambiguous masked validation calls")
        output, expected, mask_name, count, *_ = calls[0]
        prefix = generated_test.name
        if output != f"{prefix}_output" or expected != f"{prefix}_expected_output":
            raise ValueError("masked validation does not identify the bridged output")
        if not re.fullmatch(r"[A-Za-z_]\w*", mask_name):
            raise ValueError("masked validation must name an emitted bitmap")
        definitions = re.findall(rf"\b{re.escape(mask_name)}\s*\[[^\]]*\]\s*=", source)
        if len(definitions) != 1:
            raise ValueError("missing or ambiguous mask definition")
        mask = _extract_array(source, mask_name)
        if count.isdecimal():
            size = int(count)
        else:
            # Admitted templates emit OUTPUT_SIZE as a product of literal dimensions.
            if count != f"{prefix.upper()}_OUTPUT_SIZE":
                raise ValueError("masked validation has an unknown output count")
            counts = re.findall(rf"^\s*#define\s+{re.escape(count)}[ \t]+([^\n]+)", source, re.MULTILINE)
            if len(counts) != 1 or not re.fullmatch(r"\(\s*\d+(?:\s*\*\s*\d+)*\s*\)", counts[0]):
                raise ValueError("masked output count must be one literal dimension product")
            size = 1
            for dimension in re.findall(r"\d+", counts[0]):
                size *= int(dimension)
        blob = bundle.expected_output
        expected_values = np.asarray(_extract_typed_array(header, expected, blob.dtype),
                                     dtype=np.float16 if blob.dtype == "FP16" else np.float32)
        if (bundle.comparison["mode"] != "float" or blob.dtype not in {"FP16", "FP32"}
                or expected_values.tobytes() != blob.path.read_bytes()
                or size != int(np.prod(blob.dimensions)) or len(mask) != size):
            raise ValueError("mask/output count or golden data does not match the bridged output")
        if any(value not in (0, 1) for value in mask) or all(mask):
            raise ValueError("generated mask must be binary and retain at least one checked lane")
    except (UnsupportedGeneratedTestError, ValueError) as exc:
        # Artifact corruption must not become an optional unsupported-case skip.
        raise ValueError(f"{generated_test.name}: invalid nonfinite mask: {exc}") from exc
    bundle.manifest["correctness_comparison"]["nonfinite_mask"] = mask
    _write_manifest(bundle.root_dir, bundle.manifest)


def build_case_bundle_from_generated_test(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
    require_fvp_pass: bool = True,
    fvp_gate: str | None = None,
) -> CaseBundle:
    """Convert one real generated CMSIS-NN kernel test (with its real golden data) into a
    streamable hardware CaseBundle. Dispatches to a per-(family, operator) builder
    registered in `_BUILDERS` -- each builder owns its own header/source extraction logic.

    FVP-pass gate (`require_fvp_pass`, default True): before bridging, checks the
    most recently recorded FVP test_report_<cpu>_*.json for this exact case name. If FVP
    itself recorded a non-PASS result for this case, refuses to bridge it onto real
    hardware (raises fvp_gate.FvpCaseFailedGateError) rather than silently shipping a
    hardware result for a case FVP doesn't believe is correct -- this is the same class of
    silent divergence that convolve_grouped_conv_case_01_s8 exposed. If no FVP report is
    available at all (e.g. this sandbox cannot run FVP, or the case is new since the last
    FVP run), the gate is a no-op rather than a hard failure -- pass
    `require_fvp_pass=False` to skip the check entirely (e.g. for host-only bridge unit
    tests that don't have a real FVP report to check against).
    """
    from .fvp_gate import DEFAULT_GATE, GATE_POLICIES, evaluate_fvp_gate
    from .known_limitations import lookup_known_limitation

    known_limitation = lookup_known_limitation(generated_test.name)
    if known_limitation is not None:
        raise UnsupportedGeneratedTestError(f"{generated_test.name}: {known_limitation.reason}")

    fault = generated_test.descriptor.get("fault")
    if fault:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: fault case ({fault}) asserts a kernel status only and "
            "has no golden output to stream"
        )

    entry = generated_test.descriptor.get("entry")
    if entry and lookup_entry_id(project_root, str(entry)) is None:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: direct-entry case ({entry}) has no firmware adapter"
        )
    expected_status = generated_test.descriptor.get("expected_status", "ARM_CMSIS_NN_SUCCESS")
    if entry and expected_status != "ARM_CMSIS_NN_SUCCESS":
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: direct-entry case ({entry}) expects {expected_status}; nothing to time"
        )

    policy = fvp_gate if fvp_gate is not None else (DEFAULT_GATE if require_fvp_pass else "off")
    if policy not in GATE_POLICIES:
        raise ValueError(f"fvp_gate must be one of {GATE_POLICIES}, got {policy!r}")

    # Always classify, even under "off": the result is recorded as per-case
    # provenance on the bundle regardless of whether it is enforced, so a
    # result bundle can always say how well corroborated each number is.
    outcome = evaluate_fvp_gate(
        project_root,
        generated_test.name,
        cpu=generated_test.cpu,
        suite=generated_test.suite,
        case_dir=generated_test.directory,
    )
    if policy != "off":
        # A recorded FAIL for these exact artifacts is evidence the kernel is
        # wrong, so it blocks under every enforcing policy. "stale"/"absent"
        # are statements about the report's freshness, not about the kernel --
        # only "strict" (e.g. a CI job that just ran the FVP suite) treats
        # those as blocking.
        blocked = outcome.status == "failed" or (policy == "strict" and outcome.status in ("stale", "absent"))
        if blocked:
            # Raised as UnsupportedGeneratedTestError so existing callers (which
            # only catch that one type to skip/report unbridgeable cases) handle
            # a gate rejection like any other "not bridgeable" reason.
            raise UnsupportedGeneratedTestError(outcome.detail)

    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    builder = _BUILDERS.get((generated_test.family, operator))
    if builder is None:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: family/operator '{generated_test.family}/{operator}' has no real "
            f"hardware benchmark firmware dispatch yet (bridged today: "
            f"{sorted(f'{fam}/{op}' for fam, op in _BUILDERS)})."
        )
    bundle = builder(project_root, generated_test, output_root=output_root)
    check_blob_contract(
        project_root, bundle.kernel_id, ((blob.role, blob.dtype) for blob in bundle.streamable_blobs)
    )
    _check_case_arena_capacity(generated_test, bundle.manifest, bundle.blobs)
    _persist_nonfinite_mask(generated_test, bundle)
    # Gate provenance is attached after assembly and mask persistence.
    bundle.manifest["fvp_status"] = outcome.status
    return bundle


def _case_kernel_id(project_root: Path, generated_test: GeneratedTestCase, **lookup) -> int:
    """The named entry's kernel_id, else the operator's."""
    entry = generated_test.descriptor.get("entry")
    if entry:
        return lookup_entry_id(project_root, str(entry))
    return _kernel_id(project_root, **lookup)


def _write_generated_blobs(blobs_dir: Path, arrays: list, *, numpy_dtype=None) -> list[BlobInfo]:
    """Emit the caller's ordered blobs, preserving its optional storage cast."""
    blobs: list[BlobInfo] = []
    for blob_id, role, dtype, dims, array, mutable_data, host_only in arrays:
        path = blobs_dir / f"{role}.bin"
        data = np.asarray(array) if numpy_dtype is None else np.asarray(array, dtype=numpy_dtype)
        _write_blob(path, data)
        blobs.append(_blob_info(
            path, blob_id=blob_id, role=role, dtype=dtype, dimensions=dims,
            mutable_data=mutable_data, host_only=host_only,
        ))
    return blobs


def _generated_manifest_header(
    project_root: Path,
    generated_test: GeneratedTestCase,
    case_id: str,
    descriptor_path: Path,
    descriptor_text: str,
) -> dict:
    """Build identity before the caller evaluates kernel lookup and policy fields."""
    header = {
        "schema_name": "hct.case_manifest",
        "schema_version": 1,
        "case_id": case_id,
        "descriptor_name": generated_test.name,
        "descriptor_path": display_path(descriptor_path, project_root),
        "descriptor_sha256": hashlib.sha256(descriptor_text.encode("utf-8")).hexdigest(),
    }
    # Intended constant goldens stay timing-valid.
    reason = generated_test.descriptor.get(DEGENERATE_REASON_KEY)
    if reason:
        header[DEGENERATE_REASON_KEY] = str(reason)
    return header


def _finish_generated_bundle(
    case_root: Path,
    blobs: list[BlobInfo],
    manifest_header: dict,
    *,
    operator: str,
    family: str,
    target_cpu: str,
    kernel_id: int,
    scalar_parameters: dict,
    tensor_dtypes: dict,
    blob_roles: list[dict],
    expected_output: dict,
    comparison: dict,
    scratch_bytes: int,
    capabilities: list[str],
) -> CaseBundle:
    """Write common schema in wire-visible order, keeping caller policy explicit.

    Identity, blob writes and policy evaluation stay separate to retain failure
    ordering. Blob metadata is evaluated by the caller before expected-output and
    scratch expressions, just as it was in each inline manifest.
    """
    manifest = {
        **manifest_header,
        "operator": operator,
        "family": family,
        "target_cpu": target_cpu,
        "kernel_id": kernel_id,
        "adapter_metadata_schema": 1,
        "source": "generated_test_bridge",
        "serialized_scalar_parameters": scalar_parameters,
        "tensor_dtypes": tensor_dtypes,
        "blob_roles": blob_roles,
        "expected_output": expected_output,
        "correctness_comparison": comparison,
        "scratch_buffer": {"bytes": scratch_bytes},
        "required_target_capabilities": capabilities,
        "repeated_invocation_safe": True,
        "timing": {"warmups": 2, "samples": 5, "iterations_per_sample": 4, "min_cycles": 1024, "max_iterations": 256},
    }
    return CaseBundle(
        root_dir=case_root, manifest_path=_write_manifest(case_root, manifest),
        manifest=manifest, blobs=tuple(blobs),
    )


def _build_convolve_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Convert one real generated CMSIS-NN Convolve test (with its real golden data) into a
    streamable hardware CaseBundle, reusing the actual generator-produced input/weights/
    bias/expected_output arrays rather than fabricating new ones.
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    weight_dtype = str(descriptor.get("weight_dtype", descriptor.get("resolved_tensor_dtypes", {}).get("weights", "")))
    activation_dtype = str(descriptor.get("activation_dtype", ""))

    if (
        operator != "Convolve"
        or activation_dtype not in ("S8", "S16", "FP32", "FP16")
        or (weight_dtype == "S4" and activation_dtype != "S8")
        or weight_dtype not in (("S8", "S4") if activation_dtype in ("S8", "S16") else ("FP32", "FP16"))
    ):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: weight_dtype={weight_dtype!r} activation_dtype={activation_dtype!r} "
            f"is not bridgeable -- hardware benchmark firmware only dispatches arm_convolve_wrapper_s4, "
            f"arm_convolve_wrapper_s8, arm_convolve_wrapper_s16, arm_convolve_f32, and arm_convolve_f16."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    filter_dims = _extract_dims(header_text, f"{prefix}_filter_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    if input_dims["n"] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size {input_dims['n']} > 1 is not yet supported by the "
            f"hardware bridge (firmware runs one invocation per case)."
        )
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    filter_shape = (filter_dims["h"], filter_dims["w"], filter_dims["c"], filter_dims["n"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])
    output_channels = filter_dims["n"]

    if activation_dtype == "S16":
        activation_numpy_dtype = np.int16
        # arm_convolve_wrapper_s16 takes cmsis_nn_bias_data: int64 by default, int32 when
        # the descriptor pins `bias_dtype: S32` (the header then declares int32_t biases).
        bias_c_type = _extract_array_c_type(header_text, f"{prefix}_biases")
        if bias_c_type == "int32_t":
            bias_numpy_dtype = np.int32
            bias_wire_dtype = "S32"
        elif bias_c_type in ("int64_t", None):
            bias_numpy_dtype = np.int64
            bias_wire_dtype = "S64"
        else:
            raise UnsupportedGeneratedTestError(
                f"{generated_test.name}: S16 Convolve bias array has unexpected C type {bias_c_type!r} "
                f"(expected int32_t or int64_t)."
            )
    elif activation_dtype == "S8":
        activation_numpy_dtype = np.int8
        bias_numpy_dtype = np.int32
        bias_wire_dtype = "S32"
    else:
        activation_numpy_dtype = np.float16 if activation_dtype == "FP16" else np.float32
        bias_numpy_dtype = np.float16 if activation_dtype == "FP16" else np.float32
        bias_wire_dtype = activation_dtype

    if activation_dtype in ("FP32", "FP16"):
        weights_flat = np.array(_extract_typed_array(header_text, f"{prefix}_weights", weight_dtype), dtype=activation_numpy_dtype)
    else:
        weights_flat = np.array(_extract_array(header_text, f"{prefix}_weights"), dtype=np.int8)
    has_bias = not _extract_null_pointer_decl(header_text, f"{prefix}_biases")
    if has_bias:
        bias_values = (
            _extract_typed_array(header_text, f"{prefix}_biases", activation_dtype)
            if activation_dtype in ("FP32", "FP16")
            else _extract_array(header_text, f"{prefix}_biases")
        )
        biases = np.array(bias_values, dtype=bias_numpy_dtype)
    else:
        biases = None
    extract_data = _extract_typed_array if activation_dtype in ("FP32", "FP16") else _extract_array
    input_flat = np.array(extract_data(header_text, f"{prefix}_input", activation_dtype) if extract_data is _extract_typed_array else extract_data(header_text, f"{prefix}_input"), dtype=activation_numpy_dtype)
    expected_flat = np.array(extract_data(header_text, f"{prefix}_expected_output", activation_dtype) if extract_data is _extract_typed_array else extract_data(header_text, f"{prefix}_expected_output"), dtype=activation_numpy_dtype)
    multiplier = shift = None
    if activation_dtype in ("S8", "S16"):
        multiplier = np.array(_extract_array(header_text, f"{prefix}_multiplier"), dtype=np.int32)
        shift = np.array(_extract_array(header_text, f"{prefix}_shift"), dtype=np.int32)

    expected_weight_bytes = (int(np.prod(filter_shape)) + 1) // 2 if weight_dtype == "S4" else int(np.prod(filter_shape))
    if input_flat.size < _shape_product(input_shape) or weights_flat.size < expected_weight_bytes:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated array sizes (input={input_flat.size}, weights={weights_flat.size}) "
            f"don't match header dims (input_shape={input_shape}, filter_shape={filter_shape}, "
            f"expected_weight_bytes={expected_weight_bytes}) -- the standalone "
            f"test harness and hardware bridge both require at least the first dims-implied slice."
        )
    input_data = _reshape_generated_prefix(
        input_flat,
        input_shape,
        generated_test=generated_test,
        tensor_name="input",
        context=f"input_shape={input_shape}",
    )

    if activation_dtype in ("FP32", "FP16"):
        input_offset = 0
        output_offset = 0
        activation_min = float(_extract_nested_float_scalar(header_text, f"{prefix}_conv_params", "activation", "min"))
        activation_max = float(_extract_nested_float_scalar(header_text, f"{prefix}_conv_params", "activation", "max"))
    else:
        input_offset = _extract_scalar(header_text, f"{prefix}_conv_params", "input_offset")
        output_offset = _extract_scalar(header_text, f"{prefix}_conv_params", "output_offset")
        activation_min = _extract_scalar(header_text, f"{prefix}_conv_params", "min")
        activation_max = _extract_scalar(header_text, f"{prefix}_conv_params", "max")
    strides = tuple(int(v) for v in descriptor["strides"])
    padding = str(descriptor["padding"])
    # Ground-truth padding actually used to generate the reference output, read directly
    # from the generated header rather than re-derived from the VALID/SAME keyword above.
    # Firmware must use these (and output_dims below) verbatim -- re-deriving them from a
    # SAME/VALID formula can silently diverge from the real generator's padding/output-size
    # convention (asymmetric splits, rounding, etc.), corrupting both output size and values.
    pad_h = _extract_nested_scalar(header_text, f"{prefix}_conv_params", "padding", "h")
    pad_w = _extract_nested_scalar(header_text, f"{prefix}_conv_params", "padding", "w")
    # Ground-truth dilation, likewise read directly from the generated header rather than
    # assumed to be 1 -- firmware previously hardcoded dilation.w/h=1 unconditionally, which
    # silently produced wrong output for any real generated test with dilation != 1.
    dilation_h = _extract_nested_scalar(header_text, f"{prefix}_conv_params", "dilation", "h")
    dilation_w = _extract_nested_scalar(header_text, f"{prefix}_conv_params", "dilation", "w")
    # Ground-truth weight_format, likewise read directly from the generated header rather
    # than assumed to be STANDARD -- firmware previously hardcoded ARM_NN_WEIGHT_FORMAT_
    # STANDARD unconditionally for the float dispatch path, which silently corrupted (or
    # hung, since arm_convolve_f32/f16 interprets the weights blob completely differently
    # for the two formats) any real generated *_packed_* case using the real
    # ARM_NN_WEIGHT_FORMAT_NT_N_PACKED layout CMSIS-NN's own test generator emits for those
    # cases. Only relevant for the float path (S8/S16 select STANDARD vs NT_N_PACKED via a
    # wholly separate kernel_id -- S4 -- rather than a runtime enum).
    weight_format_name = (
        _extract_enum_scalar(header_text, f"{prefix}_conv_params", "weight_format")
        if activation_dtype in ("FP32", "FP16")
        else "ARM_NN_WEIGHT_FORMAT_STANDARD"
    )
    is_packed_weights = weight_format_name == "ARM_NN_WEIGHT_FORMAT_NT_N_PACKED"
    # Packing pads output channels; send all.
    weights_data = weights_flat if is_packed_weights else weights_flat[:expected_weight_bytes]

    if expected_flat.size < _shape_product(output_shape):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match header "
            f"output_dims product ({int(np.prod(output_shape))})"
        )
    expected_output = _reshape_generated_prefix(
        expected_flat,
        output_shape,
        generated_test=generated_test,
        tensor_name="expected_output",
        context=f"output_shape={output_shape}",
    )

    input_dims_dict = input_dims
    filter_dims_dict = {"h": filter_dims["h"], "w": filter_dims["w"], "c": filter_dims["c"], "n": filter_dims["n"]}
    output_dims_dict = output_dims
    if weight_dtype == "S4":
        scratch_bytes = _calculate_convolve_s4_scratch_bytes(
            input_dims_dict,
            filter_dims_dict,
            output_dims_dict,
            pad_h=pad_h,
            pad_w=pad_w,
            dilation_h=dilation_h,
            dilation_w=dilation_w,
        )
    else:
        scratch_bytes = TemplateContextBuilder.calculate_buffer_size_max(
            input_dims_dict, filter_dims_dict, output_dims_dict, output_dtype=activation_dtype
        )
        if activation_dtype == "S8":
            scratch_bytes = _with_weight_sums(scratch_bytes, output_channels)

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "ConvolutionFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "weights", weight_dtype, filter_shape, weights_data, False, False),
    ]
    next_blob_id = 3
    if has_bias and biases is not None:
        arrays.append((next_blob_id, "bias", bias_wire_dtype, (output_channels,), biases, False, False))
        next_blob_id += 1
    if activation_dtype in ("S8", "S16"):
        arrays.append((next_blob_id, "multiplier", "S32", (output_channels,), multiplier, False, False))
        arrays.append((next_blob_id + 1, "shift", "S32", (output_channels,), shift, False, False))
        next_blob_id += 2
    arrays.append((next_blob_id, "expected_output", activation_dtype, tuple(int(v) for v in expected_output.shape), expected_output, False, True))
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    # Falls back to bit-exact only for integer activations; FP16/FP32 Convolve
    # legitimately diverges between MVE and scalar accumulation and must use a float
    # atol/rtol default instead (matches the DepthwiseConv builder's same policy).
    comparison = dict(
        descriptor.get("resolved_comparison", {"mode": "exact_int"} if activation_dtype not in ("FP32", "FP16") else default_comparison_for_dtype(activation_dtype))
    )
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="ConvolutionFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_case_kernel_id(
            project_root,
            generated_test,
            family="ConvolutionFunctions",
            operator="Convolve",
            dtype=activation_dtype,
            weight_dtype=weight_dtype,
        ),
        scalar_parameters={
            "stride_h": strides[0],
            "stride_w": strides[1],
            "padding": padding,
            "pad_h": pad_h,
            "pad_w": pad_w,
            "dilation_h": dilation_h,
            "dilation_w": dilation_w,
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
            **(
                {
                    "input_offset": input_offset,
                    "output_offset": output_offset,
                    "activation_min": activation_min,
                    "activation_max": activation_max,
                }
                if activation_dtype in ("S8", "S16")
                else {
                    "float_activation_min_bits": _quant_scale_to_bits(activation_min),
                    "float_activation_max_bits": _quant_scale_to_bits(activation_max),
                    "weight_format_is_packed": int(is_packed_weights),
                }
            ),
        },
        tensor_dtypes={"input": activation_dtype, "weights": weight_dtype, **({"bias": bias_wire_dtype} if has_bias else {}), "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=int(scratch_bytes),
        capabilities=[
            "convolve_s4"
            if weight_dtype == "S4"
            else (
                "convolve_s8"
                if activation_dtype == "S8"
                else ("convolve_s16" if activation_dtype == "S16" else ("convolve_f32" if activation_dtype == "FP32" else "convolve_f16"))
            )
        ],
    )


def _build_nn_activation_float_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    tensor_dtypes = descriptor.get("resolved_tensor_dtypes", descriptor.get("tensor_dtypes", {}))
    input_dtype = str(tensor_dtypes.get("input", ""))
    if operator != "NNActivationFloat" or input_dtype not in ("FP32", "FP16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} input_dtype={input_dtype!r} is not "
            "bridgeable -- hardware benchmark firmware only dispatches arm_nn_activation_f32/f16."
        )

    header_text = _find_header_file(generated_test.directory).read_text(encoding="utf-8")
    source_text = _find_source_file(generated_test.directory).read_text(encoding="utf-8")
    prefix = generated_test.name
    input_name = f"{prefix}_input"
    expected_name = f"{prefix}_expected_output"
    input_flat = _extract_typed_array(header_text, input_name, input_dtype)
    expected_flat = _extract_typed_array(header_text, expected_name, input_dtype)
    block_size = input_flat.size
    if expected_flat.size != block_size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match input size ({block_size})."
        )
    sidecar = _load_generation_sidecar(generated_test.directory)
    cmsis_function = "arm_nn_activation_f16" if input_dtype == "FP16" else "arm_nn_activation_f32"
    if sidecar is not None:
        scalars = sidecar["scalars"]
        activation_symbol = str(scalars["activation_symbol"])
        act_param = float(str(scalars["act_param_literal"]).rstrip("fF"))
        block_size = int(scalars["size"])
    else:
        args = _extract_call_args(source_text, cmsis_function, expected_count=5)
        block_size = int(args[2])
        activation_symbol = str(args[3])
        act_param = float(str(args[4]).rstrip("fF"))
    if block_size != input_flat.size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: block_size {block_size} does not match extracted input size {input_flat.size}."
        )

    # Values must match the real CMSIS-NN arm_nn_activation_type_flt enum
    # (Include/arm_nn_types_flt.h) exactly, since the firmware casts the
    # streamed integer straight to that enum type. These intentionally live
    # in a dedicated 32+ range to avoid overlap with the legacy quantized
    # arm_nn_activation_type enum (ARM_SIGMOID=0, ARM_TANH=1).
    activation_kind_map = {
        "ARM_NN_FLT_ACT_NONE": 32,
        "ARM_NN_FLT_ACT_SIGMOID": 33,
        "ARM_NN_FLT_ACT_TANH": 34,
        "ARM_NN_FLT_ACT_RELU": 35,
        "ARM_NN_FLT_ACT_RELU6": 36,
        "ARM_NN_FLT_ACT_HARDSWISH": 37,
        "ARM_NN_FLT_ACT_LEAKY_RELU": 38,
    }
    if activation_symbol not in activation_kind_map:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: unsupported float activation enum {activation_symbol!r}."
        )

    numpy_dtype = np.float16 if input_dtype == "FP16" else np.float32
    input_shape = (1, 1, 1, block_size)
    expected_shape = (1, 1, 1, block_size)
    input_data = _reshape_generated_prefix(np.array(input_flat, dtype=numpy_dtype), input_shape, generated_test=generated_test, tensor_name="input", context=f"block_size={block_size}")
    expected_output = _reshape_generated_prefix(np.array(expected_flat, dtype=numpy_dtype), expected_shape, generated_test=generated_test, tensor_name="expected_output", context=f"block_size={block_size}")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", input_dtype, input_shape, input_data, False, False),
        (2, "expected_output", input_dtype, expected_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays, numpy_dtype=numpy_dtype)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=input_dtype),
        scalar_parameters={
            "block_size": block_size,
            "activation_kind": activation_kind_map[activation_symbol],
            "scale_bits": _quant_scale_to_bits(act_param),
        },
        tensor_dtypes={"input": input_dtype, "output": input_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": input_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor.get("resolved_comparison", {"mode": "float"})),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


def _build_reduce_sum_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    tensor_dtypes = descriptor.get("resolved_tensor_dtypes", descriptor.get("tensor_dtypes", {}))
    input_dtype = str(tensor_dtypes.get("input", ""))
    if operator != "ReduceSum" or input_dtype not in ("FP32", "FP16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} input_dtype={input_dtype!r} is not "
            "bridgeable -- hardware benchmark firmware only dispatches arm_reduce_sum_f32/f16."
        )

    header_text = _find_header_file(generated_test.directory).read_text(encoding="utf-8")
    prefix = generated_test.name
    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    axis_dims = _extract_dims(header_text, f"{prefix}_axis_dims")
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])
    numpy_dtype = np.float16 if input_dtype == "FP16" else np.float32
    input_flat = np.array(_extract_typed_array(header_text, f"{prefix}_input", input_dtype), dtype=numpy_dtype)
    expected_flat = np.array(_extract_typed_array(header_text, f"{prefix}_expected_output", input_dtype), dtype=numpy_dtype)
    if input_flat.size < int(np.prod(input_shape)) or expected_flat.size < int(np.prod(output_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated arrays do not match input/output dims ({input_shape} -> {output_shape})."
        )
    input_data = _reshape_generated_prefix(input_flat, input_shape, generated_test=generated_test, tensor_name="input", context=f"input_shape={input_shape}")
    expected_output = _reshape_generated_prefix(expected_flat, output_shape, generated_test=generated_test, tensor_name="expected_output", context=f"output_shape={output_shape}")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    arrays = [
        (1, "input_0", input_dtype, input_shape, input_data, False, False),
        (2, "expected_output", input_dtype, output_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays, numpy_dtype=numpy_dtype)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    cmsis_function = "arm_reduce_sum_f16" if input_dtype == "FP16" else "arm_reduce_sum_f32"
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=input_dtype),
        scalar_parameters={
            "output_n": output_dims["n"],
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
            "axis_n": axis_dims["n"],
            "axis_h": axis_dims["h"],
            "axis_w": axis_dims["w"],
            "axis_c": axis_dims["c"],
        },
        tensor_dtypes={"input": input_dtype, "output": input_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": input_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor.get("resolved_comparison", {"mode": "float"})),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


def _build_batch_norm_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    tensor_dtypes = descriptor.get("resolved_tensor_dtypes", descriptor.get("tensor_dtypes", {}))
    input_dtype = str(tensor_dtypes.get("input", ""))
    if operator != "BatchNorm" or input_dtype not in ("FP32", "FP16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} input_dtype={input_dtype!r} is not "
            "bridgeable -- hardware benchmark firmware only dispatches arm_batch_norm_f32/f16."
        )

    header_text = _find_header_file(generated_test.directory).read_text(encoding="utf-8")
    source_text = _find_source_file(generated_test.directory).read_text(encoding="utf-8")
    prefix = generated_test.name
    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    numpy_dtype = np.float16 if input_dtype == "FP16" else np.float32
    input_flat = np.array(_extract_typed_array(header_text, f"{prefix}_input", input_dtype), dtype=numpy_dtype)
    scale = np.array(_extract_typed_array(header_text, f"{prefix}_scale", input_dtype), dtype=numpy_dtype)
    bias = np.array(_extract_typed_array(header_text, f"{prefix}_bias", input_dtype), dtype=numpy_dtype)
    expected_flat = np.array(_extract_typed_array(header_text, f"{prefix}_expected_output", input_dtype), dtype=numpy_dtype)
    if input_flat.size < int(np.prod(input_shape)) or expected_flat.size < int(np.prod(input_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input/expected sizes do not match input dims {input_shape}."
        )
    if scale.size != input_dims["c"] or bias.size != input_dims["c"]:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: scale/bias channel counts ({scale.size}, {bias.size}) do not match input C={input_dims['c']}."
        )
    cmsis_function = "arm_batch_norm_f16" if input_dtype == "FP16" else "arm_batch_norm_f32"
    args = _extract_call_args(source_text, cmsis_function, expected_count=6)
    layout_map = {"ARM_NN_LAYOUT_NHWC": 0, "ARM_NN_LAYOUT_NCHW": 1}
    layout_symbol = str(args[5])
    if layout_symbol not in layout_map:
        raise UnsupportedGeneratedTestError(f"{generated_test.name}: unsupported batch norm layout {layout_symbol!r}.")

    input_data = _reshape_generated_prefix(input_flat, input_shape, generated_test=generated_test, tensor_name="input", context=f"input_shape={input_shape}")
    expected_output = _reshape_generated_prefix(expected_flat, input_shape, generated_test=generated_test, tensor_name="expected_output", context=f"input_shape={input_shape}")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    arrays = [
        (1, "input_0", input_dtype, input_shape, input_data, False, False),
        (3, "bias", input_dtype, (input_dims["c"],), bias, False, False),
        (4, "multiplier", input_dtype, (input_dims["c"],), scale, False, False),
        (5, "expected_output", input_dtype, input_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays, numpy_dtype=numpy_dtype)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=input_dtype),
        scalar_parameters={"activation_kind": layout_map[layout_symbol]},
        tensor_dtypes={"input": input_dtype, "bias": input_dtype, "multiplier": input_dtype, "output": input_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": input_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor.get("resolved_comparison", {"mode": "float"})),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


def _build_depthwise_conv_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Convert one real generated CMSIS-NN DepthwiseConv test into a streamable
    hardware CaseBundle.

    Supported paths:
    - S8 activation + S8 weights -> arm_depthwise_conv_wrapper_s8
    - S8 activation + S4 weights -> arm_depthwise_conv_wrapper_s4
    - S16 activation + S8 weights -> arm_depthwise_conv_wrapper_s16
    - FP32 activation + FP32 weights -> arm_depthwise_conv_f32
    - FP16 activation + FP16 weights -> arm_depthwise_conv_f16

    Filter dims stay in the generated header's native (N, H, W, C_OUT) order:
    depthwise's `cmsis_nn_dw_conv_params` filter convention already matches that
    layout, unlike full Convolve's reordered `(H, W, C, N)` bridge format.
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    weight_dtype = str(descriptor.get("weight_dtype", descriptor.get("resolved_tensor_dtypes", {}).get("weights", "")))
    activation_dtype = str(descriptor.get("activation_dtype", ""))

    if (
        operator != "DepthwiseConv"
        or activation_dtype not in ("S8", "S16", "FP32", "FP16")
        or (weight_dtype == "S4" and activation_dtype != "S8")
        or weight_dtype not in (("S8", "S4") if activation_dtype in ("S8", "S16") else ("FP32", "FP16"))
    ):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: weight_dtype={weight_dtype!r} activation_dtype={activation_dtype!r} "
            f"is not bridgeable -- hardware benchmark firmware only dispatches arm_depthwise_conv_wrapper_s8, "
            f"arm_depthwise_conv_wrapper_s4, arm_depthwise_conv_wrapper_s16, arm_depthwise_conv_f32, and arm_depthwise_conv_f16."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    filter_dims = _extract_dims(header_text, f"{prefix}_filter_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    if input_dims["n"] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size {input_dims['n']} > 1 is not yet supported by the "
            f"hardware bridge (firmware runs one invocation per case)."
        )
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    # Native (N, H, W, C_OUT) order, per arm_depthwise_conv_s8's filter_dims docstring.
    filter_shape = (filter_dims["n"], filter_dims["h"], filter_dims["w"], filter_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])
    output_channels = output_dims["c"]

    if activation_dtype == "S16":
        activation_numpy_dtype = np.int16
        bias_numpy_dtype = np.int64
        bias_wire_dtype = "S64"
    elif activation_dtype == "S8":
        activation_numpy_dtype = np.int8
        bias_numpy_dtype = np.int32
        bias_wire_dtype = "S32"
    else:
        activation_numpy_dtype = np.float16 if activation_dtype == "FP16" else np.float32
        bias_numpy_dtype = np.float16 if activation_dtype == "FP16" else np.float32
        bias_wire_dtype = activation_dtype
    if activation_dtype in ("FP32", "FP16"):
        weights_flat = np.array(_extract_typed_array(header_text, f"{prefix}_weights", weight_dtype), dtype=activation_numpy_dtype)
    else:
        weights_flat = np.array(_extract_array(header_text, f"{prefix}_weights"), dtype=np.int8)
    # The generator (post-F004) legitimately emits `<prefix>_biases = NULL;` for no-bias
    # descriptors -- treat that as a real all-zero bias array rather than an error: the
    # firmware's run_depthwise_conv_once() unconditionally requires a non-NULL bias blob,
    # and an all-zero bias is mathematically identical to "no bias" for the kernel.
    has_generated_bias = not _extract_null_pointer_decl(header_text, f"{prefix}_biases")
    biases = (
        np.array(_extract_typed_array(header_text, f"{prefix}_biases", bias_wire_dtype), dtype=bias_numpy_dtype)
        if has_generated_bias
        else np.zeros((output_channels,), dtype=bias_numpy_dtype)
    )
    extract_data = _extract_typed_array if activation_dtype in ("FP32", "FP16") else _extract_array
    input_flat = np.array(extract_data(header_text, f"{prefix}_input", activation_dtype) if extract_data is _extract_typed_array else extract_data(header_text, f"{prefix}_input"), dtype=activation_numpy_dtype)
    expected_flat = np.array(extract_data(header_text, f"{prefix}_expected_output", activation_dtype) if extract_data is _extract_typed_array else extract_data(header_text, f"{prefix}_expected_output"), dtype=activation_numpy_dtype)
    multiplier = shift = None
    if activation_dtype in ("S8", "S16"):
        multiplier = np.array(_extract_array(header_text, f"{prefix}_multiplier"), dtype=np.int32)
        shift = np.array(_extract_array(header_text, f"{prefix}_shift"), dtype=np.int32)

    expected_weight_bytes = (int(np.prod(filter_shape)) + 1) // 2 if weight_dtype == "S4" else _shape_product(filter_shape)
    if input_flat.size < _shape_product(input_shape) or weights_flat.size < expected_weight_bytes:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated array sizes (input={input_flat.size}, weights={weights_flat.size}) "
            f"don't match header dims (input_shape={input_shape}, filter_shape={filter_shape}, "
            f"expected_weight_bytes={expected_weight_bytes})."
        )
    input_data = _reshape_generated_prefix(
        input_flat,
        input_shape,
        generated_test=generated_test,
        tensor_name="input",
        context=f"input_shape={input_shape}",
    )
    weights_data = (
        weights_flat[:expected_weight_bytes]
        if weight_dtype == "S4"
        else _reshape_generated_prefix(
            weights_flat,
            filter_shape,
            generated_test=generated_test,
            tensor_name="weights",
            context=f"filter_shape={filter_shape}",
        )
    )

    if expected_flat.size < _shape_product(output_shape):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match header "
            f"output_dims product ({int(np.prod(output_shape))})"
        )
    expected_output = _reshape_generated_prefix(
        expected_flat,
        output_shape,
        generated_test=generated_test,
        tensor_name="expected_output",
        context=f"output_shape={output_shape}",
    )

    params_struct = f"{prefix}_dw_conv_params"
    is_float_dw = activation_dtype in ("FP32", "FP16")
    input_offset = 0 if is_float_dw else _extract_scalar(header_text, params_struct, "input_offset")
    output_offset = 0 if is_float_dw else _extract_scalar(header_text, params_struct, "output_offset")
    ch_mult = _extract_scalar(header_text, params_struct, "ch_mult")
    if is_float_dw:
        # Float dw_conv_params.activation.{min,max} are real floats (e.g. -1.0e+30f), not
        # the int32 quantized clamps every S8/S16 adapter's activation.min/max uses --
        # _extract_nested_scalar's integer regex silently truncates "-1.0e+30f" to -1,
        # producing a bogus [-1, 1] clamp instead of the intended no-op [-1e30, 1e30].
        activation_min = _extract_nested_float_scalar(header_text, params_struct, "activation", "min")
        activation_max = _extract_nested_float_scalar(header_text, params_struct, "activation", "max")
    else:
        activation_min = _extract_nested_scalar(header_text, params_struct, "activation", "min")
        activation_max = _extract_nested_scalar(header_text, params_struct, "activation", "max")
    stride_h = _extract_nested_scalar(header_text, params_struct, "stride", "h")
    stride_w = _extract_nested_scalar(header_text, params_struct, "stride", "w")
    pad_h = _extract_nested_scalar(header_text, params_struct, "padding", "h")
    pad_w = _extract_nested_scalar(header_text, params_struct, "padding", "w")
    dilation_h = _extract_nested_scalar(header_text, params_struct, "dilation", "h")
    dilation_w = _extract_nested_scalar(header_text, params_struct, "dilation", "w")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "ConvolutionFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    if weight_dtype == "S4":
        scratch_bytes = _calculate_depthwise_conv_s4_scratch_bytes(
            input_dims,
            filter_dims,
            output_dims,
            dilation_h=dilation_h,
            dilation_w=dilation_w,
        )
    elif activation_dtype == "S16":
        scratch_bytes = TemplateContextBuilder.calculate_depthwise_buffer_size_max(
            input_dims,
            filter_dims,
            output_dims,
            output_dtype="S16",
        )
    elif activation_dtype in ("FP32", "FP16"):
        scratch_bytes = TemplateContextBuilder.calculate_depthwise_buffer_size_max(
            input_dims,
            filter_dims,
            output_dims,
            output_dtype=activation_dtype,
        )
    else:
        scratch_bytes = _depthwise_s8_scratch_bytes(
            input_dims, filter_dims, output_dims, ch_mult=ch_mult or 1, stride=(stride_h or 1, stride_w or 1),
            padding=(pad_h, pad_w), dilation=(dilation_h or 1, dilation_w or 1),
            descriptor=generated_test.descriptor,
        )

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "weights", weight_dtype, filter_shape, weights_data, False, False),
        (3, "bias", bias_wire_dtype, (output_channels,), biases, False, False),
    ]
    next_blob_id = 4
    if activation_dtype in ("S8", "S16"):
        arrays.extend([
            (next_blob_id, "multiplier", "S32", (output_channels,), multiplier, False, False),
            (next_blob_id + 1, "shift", "S32", (output_channels,), shift, False, False),
        ])
        next_blob_id += 2
    arrays.append((next_blob_id, "expected_output", activation_dtype, tuple(int(v) for v in expected_output.shape), expected_output, False, True))
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    # Policy: integer (S8/S16) convolution operators require an exact (0 tolerance)
    # match. Real hardware has been observed to diverge from the scalar/golden
    # reference by up to 2 LSB on the dilation/non-optimized accumulation path, but
    # that is a known CMSIS-NN kernel-level MVE-vs-scalar rounding issue, not something to be
    # papered over with test tolerance for a convolution op. Float (FP16/FP32)
    # activations legitimately diverge between MVE and scalar accumulation and must use
    # the descriptor's resolved float tolerance instead, matching the Convolve builder.
    comparison = (
        dict(descriptor.get("resolved_comparison", default_comparison_for_dtype(activation_dtype)))
        if activation_dtype in ("FP32", "FP16")
        else {"mode": "exact_int"}
    )
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="ConvolutionFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_case_kernel_id(
            project_root,
            generated_test,
            family="ConvolutionFunctions",
            operator="DepthwiseConv",
            dtype=activation_dtype,
            weight_dtype=weight_dtype,
        ),
        scalar_parameters={
            "stride_h": stride_h,
            "stride_w": stride_w,
            "pad_h": pad_h,
            "pad_w": pad_w,
            "dilation_h": dilation_h,
            "dilation_w": dilation_w,
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
            "input_offset": input_offset,
            "output_offset": output_offset,
            **({
                "float_activation_min_bits": _quant_scale_to_bits(activation_min),
                "float_activation_max_bits": _quant_scale_to_bits(activation_max),
            } if activation_dtype in ("FP32", "FP16") else {
                "activation_min": activation_min,
                "activation_max": activation_max,
            }),
            "ch_mult": ch_mult,
        },
        tensor_dtypes={"input": activation_dtype, "weights": weight_dtype, "bias": bias_wire_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=int(scratch_bytes),
        capabilities=[
            "depthwise_conv_s4"
            if weight_dtype == "S4"
            else (
                "depthwise_conv_s8"
                if activation_dtype == "S8"
                else (
                    "depthwise_conv_s16"
                    if activation_dtype == "S16"
                    else ("depthwise_conv_f32" if activation_dtype == "FP32" else "depthwise_conv_f16")
                )
            )
        ],
    )


def _build_transpose_conv_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    weight_dtype = str(descriptor.get("weight_dtype", descriptor.get("resolved_tensor_dtypes", {}).get("weights", "")))
    combos = {("S8", "S8"), ("S16", "S8"), ("FP32", "FP32"), ("FP16", "FP16")}
    if operator != "TransposeConv" or (activation_dtype, weight_dtype) not in combos:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: weight_dtype={weight_dtype!r} activation_dtype={activation_dtype!r} is not "
            "bridgeable -- hardware benchmark firmware only dispatches arm_transpose_conv_wrapper_s8, "
            "arm_transpose_conv_s16, arm_transpose_conv_f32, and arm_transpose_conv_f16."
        )
    quantized = activation_dtype in ("S8", "S16")

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name
    upper_prefix = prefix.upper()

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    filter_dims = _extract_dims(header_text, f"{prefix}_filter_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    # The s8 adapter takes one image.
    batched = activation_dtype != "S8" and input_dims["n"] == output_dims["n"]
    if not batched and (input_dims["n"] != 1 or output_dims["n"] != 1):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size > 1 is not yet supported by the hardware bridge."
        )
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    filter_shape = (filter_dims["n"], filter_dims["h"], filter_dims["w"], filter_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])
    output_channels = output_dims["c"]

    if quantized:
        numpy_dtype = np.int16 if activation_dtype == "S16" else np.int8
        input_flat = np.array(_extract_array(header_text, f"{prefix}_input"), dtype=numpy_dtype)
        weights_flat = np.array(_extract_array(header_text, f"{prefix}_weights"), dtype=np.int8)
        expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=numpy_dtype)
        multiplier = np.array(_extract_array(header_text, f"{prefix}_multiplier"), dtype=np.int32)
        shift = np.array(_extract_array(header_text, f"{prefix}_shift"), dtype=np.int32)
    else:
        numpy_dtype = np.float32 if activation_dtype == "FP32" else np.float16
        input_flat = np.array(_extract_float_array(header_text, f"{prefix}_input"), dtype=numpy_dtype)
        weights_flat = np.array(_extract_float_array(header_text, f"{prefix}_weights"), dtype=numpy_dtype)
        expected_flat = np.array(_extract_float_array(header_text, f"{prefix}_expected_output"), dtype=numpy_dtype)
    expected_input_size = int(np.prod(input_shape))
    expected_filter_size = int(np.prod(filter_shape))
    expected_output_size = int(np.prod(output_shape))
    if input_flat.size < expected_input_size or weights_flat.size < expected_filter_size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated array sizes (input={input_flat.size}, weights={weights_flat.size}) "
            f"don't match header dims (input_shape={input_shape}, filter_shape={filter_shape})."
        )
    if expected_flat.size < expected_output_size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match output dims ({output_shape})."
        )
    # Some generated TransposeConv headers currently emit a trailing duplicate block after the
    # real tensor payload while still validating only the first NHWC-sized slice in the
    # standalone harness (the output-size macros in the generated C source remain the true
    # dims product). Mirror that real harness behavior here by truncating any oversized
    # arrays to the dims-declared payload instead of rejecting otherwise-dispatchable cases.
    input_flat = input_flat[:expected_input_size]
    weights_flat = weights_flat[:expected_filter_size]
    expected_flat = expected_flat[:expected_output_size]
    if quantized and (multiplier.size != output_channels or shift.size != output_channels):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: quant array sizes (multiplier={multiplier.size}, shift={shift.size}) do not "
            f"match output channels ({output_channels})."
        )

    params_struct = f"{prefix}_transpose_conv_params"
    stride_h = _extract_nested_scalar(header_text, params_struct, "stride", "h")
    stride_w = _extract_nested_scalar(header_text, params_struct, "stride", "w")
    dilation_h = _extract_nested_scalar(header_text, params_struct, "dilation", "h")
    dilation_w = _extract_nested_scalar(header_text, params_struct, "dilation", "w")
    pad_h = _extract_nested_scalar(header_text, params_struct, "padding", "h")
    pad_w = _extract_nested_scalar(header_text, params_struct, "padding", "w")
    pad_offset_h = _extract_nested_scalar(header_text, params_struct, "padding_offsets", "h")
    pad_offset_w = _extract_nested_scalar(header_text, params_struct, "padding_offsets", "w")
    if quantized:
        input_offset = _extract_scalar(header_text, params_struct, "input_offset")
        output_offset = _extract_scalar(header_text, params_struct, "output_offset")
        activation_min = _extract_nested_scalar(header_text, params_struct, "activation", "min")
        activation_max = _extract_nested_scalar(header_text, params_struct, "activation", "max")
    else:
        input_offset = 0
        output_offset = 0
        activation_min = float(_extract_nested_float_scalar(header_text, params_struct, "activation", "min"))
        activation_max = float(_extract_nested_float_scalar(header_text, params_struct, "activation", "max"))

    has_bias = not _extract_null_pointer_decl(header_text, f"{prefix}_biases")
    # S16 takes int64 bias.
    bias_wire_dtype = {"S8": "S32", "S16": "S64"}.get(activation_dtype, activation_dtype)
    biases = _extract_typed_array(header_text, f"{prefix}_biases", bias_wire_dtype) if has_bias else None
    if has_bias and biases.size != output_channels:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: bias array size ({biases.size}) does not match output channels ({output_channels})."
        )

    ctx_upper = _extract_define_int(source_text, f"{upper_prefix}_BUFFER_SIZE_MAX")
    if activation_dtype == "S16":
        # One ctx; the kernel sizes it.
        scratch_bytes = int(_align_up(ctx_upper, 16))
    else:
        reverse_upper = _extract_define_int(source_text, f"{upper_prefix}_REVERSE_CONV_CTX_SIZE")
        weight_sum_bytes = output_channels * 4 if activation_dtype == "S8" else 0
        scratch_bytes = int(_align_up(_align_up(ctx_upper, 16) + reverse_upper, 16) + weight_sum_bytes)

    input_data = _reshape_generated_prefix(input_flat, input_shape, generated_test=generated_test, tensor_name="input", context=f"input_shape={input_shape}")
    weights = _reshape_generated_prefix(weights_flat, filter_shape, generated_test=generated_test, tensor_name="weights", context=f"filter_shape={filter_shape}")
    expected_output = _reshape_generated_prefix(expected_flat, output_shape, generated_test=generated_test, tensor_name="expected_output", context=f"output_shape={output_shape}")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "ConvolutionFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays: list[tuple[int, str, str, tuple[int, ...], np.ndarray, bool, bool]] = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "weights", weight_dtype, filter_shape, weights, False, False),
    ]
    next_blob_id = 3
    if quantized:
        arrays.extend([
            (3, "multiplier", "S32", (output_channels,), multiplier, False, False),
            (4, "shift", "S32", (output_channels,), shift, False, False),
        ])
        next_blob_id = 5
    if has_bias and biases is not None:
        arrays.append((next_blob_id, "bias", bias_wire_dtype, (output_channels,), biases, False, False))
        expected_blob_id = next_blob_id + 1
    else:
        expected_blob_id = next_blob_id
    arrays.append((expected_blob_id, "expected_output", activation_dtype, output_shape, expected_output, False, True))

    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=activation_dtype, weight_dtype=weight_dtype),
        scalar_parameters={
            "stride_h": stride_h,
            "stride_w": stride_w,
            "pad_h": pad_h,
            "pad_w": pad_w,
            "pad_offset_h": pad_offset_h,
            "pad_offset_w": pad_offset_w,
            "output_n": output_dims["n"],
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
            "dilation_h": dilation_h,
            "dilation_w": dilation_w,
            **(
                {
                    "input_offset": input_offset,
                    "output_offset": output_offset,
                    "activation_min": activation_min,
                    "activation_max": activation_max,
                }
                if quantized
                else {
                    "float_activation_min_bits": _quant_scale_to_bits(activation_min),
                    "float_activation_max_bits": _quant_scale_to_bits(activation_max),
                }
            ),
        },
        tensor_dtypes={"input": activation_dtype, "weights": weight_dtype, **({"bias": bias_wire_dtype} if has_bias else {}), "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor["resolved_comparison"]),
        scratch_bytes=scratch_bytes,
        capabilities=[{
            "S8": "arm_transpose_conv_wrapper_s8", "S16": "arm_transpose_conv_s16", "FP32": "arm_transpose_conv_f32",
        }.get(activation_dtype, "arm_transpose_conv_f16")],
    )


def _build_pooling_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Convert one real generated CMSIS-NN AvgPool/MaxPool test (S8 or S16 activation)
    into a streamable hardware CaseBundle. Unlike Convolve/DepthwiseConv, pooling has
    no weights/bias/quant-multiplier blobs at all (a pool window has no learned
    parameters) and no input/output zero-point offsets (`cmsis_nn_pool_params` has only
    stride/padding/activation -- see arm_nn_types.h). The pool window size (pool_h/w) is
    sent as new scalar fields since there is no weights blob to read filter dims off of.
    MaxPool never needs a scratch buffer; AvgPool needs one sized via
    `arm_avgpool_{s8,s16}_get_buffer_size()`, which can legitimately be 0 for many cases.
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if operator not in ("AvgPool", "MaxPool") or activation_dtype not in ("S8", "S16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_avgpool_s8/s16 and "
            f"arm_max_pool_s8/s16 (S8 or S16 activation)."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    filter_dims = _extract_dims(header_text, f"{prefix}_filter_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    if input_dims["n"] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size {input_dims['n']} > 1 is not yet supported by the "
            f"hardware bridge (firmware dispatches a single pooling invocation per case)."
        )
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])

    activation_numpy_dtype = np.int16 if activation_dtype == "S16" else np.int8
    extract_data = _extract_typed_array if activation_dtype in ("FP32", "FP16") else _extract_array
    input_flat = np.array(extract_data(header_text, f"{prefix}_input", activation_dtype) if extract_data is _extract_typed_array else extract_data(header_text, f"{prefix}_input"), dtype=activation_numpy_dtype)
    expected_flat = np.array(extract_data(header_text, f"{prefix}_expected_output", activation_dtype) if extract_data is _extract_typed_array else extract_data(header_text, f"{prefix}_expected_output"), dtype=activation_numpy_dtype)

    if input_flat.size < _shape_product(input_shape):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input array size ({input_flat.size}) doesn't match header "
            f"input_dims (input_shape={input_shape})."
        )
    input_data = _reshape_generated_prefix(
        input_flat,
        input_shape,
        generated_test=generated_test,
        tensor_name="input",
        context=f"input_shape={input_shape}",
    )
    if expected_flat.size < _shape_product(output_shape):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match header "
            f"output_dims product ({int(np.prod(output_shape))})"
        )
    expected_output = _reshape_generated_prefix(
        expected_flat,
        output_shape,
        generated_test=generated_test,
        tensor_name="expected_output",
        context=f"output_shape={output_shape}",
    )

    params_struct = f"{prefix}_pool_params"
    activation_min = _extract_nested_scalar(header_text, params_struct, "activation", "min")
    activation_max = _extract_nested_scalar(header_text, params_struct, "activation", "max")
    stride_h = _extract_nested_scalar(header_text, params_struct, "stride", "h")
    stride_w = _extract_nested_scalar(header_text, params_struct, "stride", "w")
    pad_h = _extract_nested_scalar(header_text, params_struct, "padding", "h")
    pad_w = _extract_nested_scalar(header_text, params_struct, "padding", "w")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "PoolingFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    if operator == "AvgPool" and activation_dtype == "S8":
        from helia_core_tester.contract import planner

        # arm_avgpool_s8's scratch on every build, from the checkout's planner.
        scratch_bytes = planner.planned_ctx_bytes(
            "pool_s8", None, max_pool=False, input_dims=input_shape, kernel_hw=(filter_dims["h"], filter_dims["w"]),
            output_dims=output_shape, stride=(stride_h or 1, stride_w or 1), padding=(pad_h, pad_w))
    elif operator == "AvgPool":
        scratch_bytes = int(TemplateContextBuilder.calculate_pooling_buffer_size_max(
            input_dims, output_dims, pooling_type="AVERAGE", output_dtype=activation_dtype))
    else:
        scratch_bytes = 0

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (6, "expected_output", activation_dtype, tuple(int(v) for v in expected_output.shape), expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    comparison = dict(descriptor.get("resolved_comparison", {"mode": "exact_int"}))
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="PoolingFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="PoolingFunctions", operator=operator, dtype=activation_dtype),
        scalar_parameters={
            "stride_h": stride_h,
            "stride_w": stride_w,
            "pad_h": pad_h,
            "pad_w": pad_w,
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
            "activation_min": activation_min,
            "activation_max": activation_max,
            "pool_h": filter_dims["h"],
            "pool_w": filter_dims["w"],
        },
        tensor_dtypes={"input": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=int(scratch_bytes),
        capabilities=[f"{operator.lower()}_{activation_dtype.lower()}"],
    )


def _build_pooling_float_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Convert one real generated CMSIS-NN AvgPool/MaxPool FP32/FP16 test into a streamable
    hardware CaseBundle. Like the quantized pooling builder above, there are no weights/
    bias blobs (a pool window has no learned parameters). Unlike the quantized path, there is
    no input/output zero-point, and the activation clamp (`cmsis_nn_pool_params_f32`/
    `cmsis_nn_pool_params_f16.activation.{min,max}`) is a real float (e.g. +/-1e30), not an
    int32 quantized clamp -- it is bit-cast through int32 on the wire (see
    `_quant_scale_to_bits`/`float_activation_min_bits` in benchmark_server_session.h).
    Scratch remains zero for the real generated float cases currently emitted. Both the plain
    and `_nhwc` alias entrypoints share the same kernel_id/firmware dispatch."""
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    tensor_dtypes = descriptor.get("resolved_tensor_dtypes", descriptor.get("tensor_dtypes", {}))
    input_dtype = str(tensor_dtypes.get("input", ""))
    if operator not in ("AvgPool", "MaxPool") or input_dtype not in ("FP32", "FP16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} input_dtype={input_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_avg/max_pool_f32/f16 "
            f"(including _nhwc aliases) for FP32/FP16 input/output."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_text = _find_source_file(generated_test.directory).read_text(encoding="utf-8")
    suffix = "f16" if input_dtype == "FP16" else "f32"
    plain_fn = f"arm_{'avg' if operator == 'AvgPool' else 'max'}_pool_{suffix}("
    nhwc_fn = f"arm_{'avg' if operator == 'AvgPool' else 'max'}_pool_nhwc_{suffix}("
    if plain_fn not in source_text and nhwc_fn not in source_text:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: no supported pooling call ({plain_fn} or {nhwc_fn}) found in generated source."
        )
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    filter_dims = _extract_dims(header_text, f"{prefix}_filter_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    if input_dims["n"] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size {input_dims['n']} > 1 is not yet supported by the "
            f"hardware bridge (firmware dispatches a single pooling invocation per case)."
        )
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])

    numpy_dtype = np.float16 if input_dtype == "FP16" else np.float32
    input_flat = _extract_float_array(header_text, f"{prefix}_input")
    expected_flat = _extract_float_array(header_text, f"{prefix}_expected_output")
    input_arr = np.array(input_flat, dtype=numpy_dtype)
    expected_arr = np.array(expected_flat, dtype=numpy_dtype)

    if input_arr.size < _shape_product(input_shape):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input array size ({input_arr.size}) doesn't match header "
            f"input_dims (input_shape={input_shape})."
        )
    input_data = _reshape_generated_prefix(
        input_arr,
        input_shape,
        generated_test=generated_test,
        tensor_name="input",
        context=f"input_shape={input_shape}",
    )
    if expected_arr.size < _shape_product(output_shape):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_arr.size}) does not match header "
            f"output_dims product ({int(np.prod(output_shape))})"
        )
    expected_output = _reshape_generated_prefix(
        expected_arr,
        output_shape,
        generated_test=generated_test,
        tensor_name="expected_output",
        context=f"output_shape={output_shape}",
    )

    params_struct = f"{prefix}_pool_params"
    activation_min = _extract_nested_float_scalar(header_text, params_struct, "activation", "min")
    activation_max = _extract_nested_float_scalar(header_text, params_struct, "activation", "max")
    stride_h = _extract_nested_scalar(header_text, params_struct, "stride", "h")
    stride_w = _extract_nested_scalar(header_text, params_struct, "stride", "w")
    pad_h = _extract_nested_scalar(header_text, params_struct, "padding", "h")
    pad_w = _extract_nested_scalar(header_text, params_struct, "padding", "w")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "PoolingFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", input_dtype, input_shape, input_data, False, False),
        (6, "expected_output", input_dtype, tuple(int(v) for v in expected_output.shape), expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays, numpy_dtype=numpy_dtype)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    comparison = dict(descriptor.get("resolved_comparison", {"mode": "float"}))
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="PoolingFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="PoolingFunctions", operator=operator, dtype=input_dtype),
        scalar_parameters={
            "stride_h": stride_h,
            "stride_w": stride_w,
            "pad_h": pad_h,
            "pad_w": pad_w,
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
            "float_activation_min_bits": _quant_scale_to_bits(activation_min),
            "float_activation_max_bits": _quant_scale_to_bits(activation_max),
            "pool_h": filter_dims["h"],
            "pool_w": filter_dims["w"],
        },
        tensor_dtypes={"input": input_dtype, "output": input_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": input_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=0,
        capabilities=[plain_fn.rstrip("(")],
    )


def _build_pooling_case_dispatch(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Route to the quantized (S8/S16) or FP32 AvgPool/MaxPool builder based on the
    generated test's suite/dtype -- both builders share the (family, operator) key in
    `_BUILDERS` since the same operator name spans both the int and float suites."""
    if generated_test.suite == "float":
        return _build_pooling_float_case(project_root, generated_test, output_root=output_root)
    return _build_pooling_case(project_root, generated_test, output_root=output_root)


# ActivationFunctions unary ops (single input tensor -> same-shape output, no weights/bias
# blob, no named scalar-params struct in the generated header -- quant scalars are inlined
# as call arguments in the generated .c file, same style as BasicMathFunctions elementwise
# ops). Each entry maps operator -> (cmsis_function_by_dtype, positional arg count, and a
# function mapping the extracted args list to a scalar_parameters dict).
_ACTIVATION_CMSIS_FUNCTION = {
    ("Relu", "S8"): "arm_relu_s8",
    ("Relu", "S16"): "arm_relu_s16",
    ("Relu6", "S8"): "arm_relu_generic_s8",
    ("Relu6", "S16"): "arm_relu_generic_s16",
    ("Clamp", "S8"): "arm_clamp_s8",
    ("Clamp", "S16"): "arm_clamp_s16",
    ("LeakyRelu", "S8"): "arm_leaky_relu_s8",
    ("LeakyRelu", "S16"): "arm_leaky_relu_s16",
    ("Logistic", "S16"): "arm_logistic_s16",
    ("Tanh", "S16"): "arm_tanh_s16",
    ("HardSwishCompat", "S8"): "arm_hard_swish_compat_s8",
    ("HardSwishPrecise", "S8"): "arm_hard_swish_precise_s8",
    ("HardSwishPrecise", "S16"): "arm_hard_swish_precise_s16",
}
_ACTIVATION_ARG_COUNT = {
    "Relu": 7,
    "Relu6": 9,
    "Clamp": 5,
    "LeakyRelu": 9,
    "Logistic": 5,
    "Tanh": 5,
    "HardSwishCompat": 9,
    "HardSwishPrecise": 10,
}


def _activation_scalar_parameters(operator: str, args: list[str]) -> dict[str, int]:
    """Map the positionally-extracted call arguments to named scalar_parameters, per
    operator's CMSIS-NN signature (see _ACTIVATION_CMSIS_FUNCTION docstring above and
    arm_nnfunctions.h for each function's exact argument order). Only the scalar-parameter
    indices are read here -- the input/output pointer-argument slots (e.g. args[0], and
    args[1] for Logistic/Tanh) are never int()-converted since they're identifiers, not
    integer literals."""
    def as_int(index: int) -> int:
        return int(args[index])

    if operator == "Relu":
        return {
            "input_offset": as_int(1), "output_offset": as_int(2),
            "out_mult": as_int(3), "out_shift": as_int(4),
        }
    if operator == "Relu6":
        return {
            "input_offset": as_int(1), "output_offset": as_int(2), "out_mult": as_int(3), "out_shift": as_int(4),
            "activation_min": as_int(5), "activation_max": as_int(6),
        }
    if operator == "Clamp":
        return {"activation_min": as_int(1), "activation_max": as_int(2)}
    if operator == "LeakyRelu":
        return {
            "input_offset": as_int(1), "output_offset": as_int(2),
            "out_mult_alpha": as_int(3), "out_shift_alpha": as_int(4),
            "out_mult": as_int(5), "out_shift": as_int(6),
        }
    if operator in ("Logistic", "Tanh"):
        return {"input_mult": as_int(3), "input_left_shift": as_int(4)}
    if operator == "HardSwishCompat":
        return {
            "input_offset": as_int(1), "output_offset": as_int(2),
            "out_mult_fp": as_int(3), "out_mult_exp": as_int(4),
            "relu_mult_fp": as_int(5), "relu_mult_exp": as_int(6),
        }
    if operator == "HardSwishPrecise":
        return {
            "input_offset": as_int(1), "output_offset": as_int(2), "out_mult": as_int(3), "out_shift": as_int(4),
            "relu_q3": as_int(5), "relu_q6": as_int(6), "prescale": as_int(7),
        }
    raise UnsupportedGeneratedTestError(f"Unknown ActivationFunctions operator: {operator!r}")


def _build_activation_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge an ActivationFunctions unary generated test (Relu/Relu6/Clamp/LeakyRelu/
    Logistic/Tanh/HardSwishCompat/HardSwishPrecise). All of these take one input tensor and
    produce a same-shape output, with no weights/bias blob and no scratch buffer -- their
    scalar quant params are inlined as call arguments in the generated .c file (positionally
    extracted via `_extract_call_args`, same technique as BasicMathFunctions elementwise ops)
    since there's no named scalar-params struct in the header for these ops."""
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if (operator, activation_dtype) not in _ACTIVATION_CMSIS_FUNCTION:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches {sorted(_ACTIVATION_CMSIS_FUNCTION)}."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    if input_dims["n"] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size {input_dims['n']} > 1 is not yet supported by the "
            f"hardware bridge (firmware dispatches a single {operator} invocation per case)."
        )
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])

    input_flat = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype)
    expected_flat = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype)
    if input_flat.size != int(np.prod(input_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input array size ({input_flat.size}) doesn't match header "
            f"input_dims (input_shape={input_shape})."
        )
    input_data = input_flat.reshape(input_shape)
    if expected_flat.size != int(np.prod(output_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match header "
            f"output_dims product ({int(np.prod(output_shape))})"
        )
    expected_output = expected_flat.reshape(output_shape)

    cmsis_function = _ACTIVATION_CMSIS_FUNCTION[(operator, activation_dtype)]
    args = _extract_call_args(source_text, cmsis_function, expected_count=_ACTIVATION_ARG_COUNT[operator])
    scalar_parameters = _activation_scalar_parameters(operator, args)

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "ActivationFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (6, "expected_output", activation_dtype, tuple(int(v) for v in expected_output.shape), expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    # Policy: approximate/rounding activations get +-1 LSB tolerance; everything else
    # falls back to the descriptor-resolved comparison (exact_int by default). Matches
    # the +-1 bound applied to leaky_relu.c.j2/hard_swish_compat.c.j2 in
    # `generation/utils/template_context.py`'s `_TOLERANCE_OVERRIDES`.
    if operator in ("Mean", "LeakyRelu", "HardSwishCompat"):
        comparison = {"mode": "tolerant_int", "tolerance": 1}
    else:
        comparison = dict(descriptor.get("resolved_comparison", {"mode": "exact_int"}))
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="ActivationFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="ActivationFunctions", operator=operator, dtype=activation_dtype),
        scalar_parameters={
            **scalar_parameters,
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
        },
        tensor_dtypes={"input": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


# arm_prelu_s8/s16(&input_dims, input, &alpha_dims, alpha, input_offset, alpha_offset,
#    output_offset, output_mult_identity, output_shift_identity, output_mult_alpha,
#    output_shift_alpha, &output_dims, output) -- alpha is broadcastable against input per
# cmsis_nn_dims (same broadcast semantics as elementwise binary Add/Sub), unlike the pure
# unary activations bridged earlier which have no second tensor at all.
_PRELU_ARG_COUNT = 13


def _quant_scale_to_bits(scale: float) -> int:
    """Reinterpret a float32 scale as the raw int32 bit pattern the firmware decodes back
    via `quant_scale_from_bits()` (see run_quantize_once()/run_dequantize_once() in
    benchmark_server_session.c). Scalar params travel the wire as int32 only, so this
    bit-cast is used instead of a fixed-point encoding (like atol_q16/rtol_q16) to avoid any
    precision loss -- Dequantize's FLOAT comparison tolerance (atol=5e-5) is far tighter
    than a Q16 encoding (~1.5e-5 resolution) could reliably support once multiplied through
    a tensor's full dequantized range."""
    return int(struct.unpack("<i", struct.pack("<f", np.float32(scale)))[0])


_ACTIVATION_KIND = {"NONE": 0, "": 0, "RELU": 1, "RELU6": 2}

# arm_quantize_f32_{s8,s16}(input, output, size, zero_point, scale) -- float input, quantized
# output. The generator's own template applies the descriptor's ReLU/ReLU6 activation (if
# any) to the float input BEFORE calling this kernel, entirely in float space -- so that
# activation is folded into the input blob here on the host, and the firmware-side adapter
# only ever needs to invoke the kernel itself (see _RUN_QUANTIZE_ONCE in adapter_specs.py).
_QUANTIZE_ARG_COUNT = 5


def _build_quantize_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a QuantizationFunctions Quantize generated test (S8 or S16 output, float32
    input). Both the `default` (per-op ReLU/ReLU6 pre-activation) and `float` (no
    activation) descriptor suites map to the same kernel_fn/builder."""
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if operator != "Quantize" or activation_dtype not in ("S8", "S16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_quantize_f32_s8/s16."
        )
    activation = str(descriptor.get("activation", "NONE"))
    if activation not in _ACTIVATION_KIND:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: activation={activation!r} is not one of NONE/RELU/RELU6."
        )
    input_shape = tuple(int(v) for v in descriptor.get("input_shape", []))
    if not input_shape or input_shape[0] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size > 1 is not yet supported by the hardware bridge."
        )
    size = int(np.prod(input_shape))

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_flat = np.array(_extract_float_array(header_text, f"{prefix}_input"), dtype=np.float32)
    numpy_dtype = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}[activation_dtype]
    expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=numpy_dtype)
    if input_flat.size != size or expected_flat.size != size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: array sizes (input={input_flat.size}, "
            f"expected_output={expected_flat.size}) don't match input_shape product ({size})."
        )
    # TFLite applies activation in float space BEFORE quantization -- match the generator's
    # own template by pre-applying it here, so the firmware-side kernel call needs no
    # activation logic of its own (see _RUN_QUANTIZE_ONCE in adapter_specs.py).
    if activation == "RELU":
        input_flat = np.maximum(input_flat, np.float32(0.0))
    elif activation == "RELU6":
        input_flat = np.clip(input_flat, np.float32(0.0), np.float32(6.0))

    cmsis_function = "arm_quantize_f32_s16" if activation_dtype == "S16" else "arm_quantize_f32_s8"
    args = _extract_call_args(source_text, cmsis_function, expected_count=_QUANTIZE_ARG_COUNT)
    zero_point = int(args[3])
    scale = float(args[4].rstrip("fF"))

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "QuantizationFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", "FP32", (1, 1, 1, size), input_flat.reshape(1, 1, 1, size), False, False),
        (2, "expected_output", activation_dtype, (1, 1, 1, size), expected_flat.reshape(1, 1, 1, size), False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="QuantizationFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="QuantizationFunctions", operator=operator, dtype=activation_dtype),
        scalar_parameters={
            "output_offset": zero_point,
            "scale_bits": _quant_scale_to_bits(scale),
            "output_h": 1,
            "output_w": 1,
            "output_c": size,
        },
        tensor_dtypes={"input": "FP32", "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor["resolved_comparison"]),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


# arm_dequantize_{s8,s16}_f32(input, output, size, zero_point, scale) -- quantized input,
# float output. Unlike Quantize, the generator's own template applies the descriptor's
# ReLU/ReLU6 activation (if any) AFTER this kernel call, to the dequantized float output --
# so it must be replicated in firmware (see activation_kind in benchmark_server_session.h
# and _RUN_DEQUANTIZE_ONCE in adapter_specs.py) rather than folded into an input blob.
_DEQUANTIZE_ARG_COUNT = 5
_REQUANTIZE_ARG_COUNT = 7
_COMPARISON_ARG_COUNT = 14
_COMPARISON_FUNCTIONS = {
    ("equal", "S8"): "arm_equal_s8",
    ("equal", "S16"): "arm_equal_s16",
    ("not_equal", "S8"): "arm_not_equal_s8",
    ("not_equal", "S16"): "arm_not_equal_s16",
    ("greater", "S8"): "arm_greater_s8",
    ("greater", "S16"): "arm_greater_s16",
    ("greater_equal", "S8"): "arm_greater_equal_s8",
    ("greater_equal", "S16"): "arm_greater_equal_s16",
    ("less", "S8"): "arm_less_s8",
    ("less", "S16"): "arm_less_s16",
    ("less_equal", "S8"): "arm_less_equal_s8",
    ("less_equal", "S16"): "arm_less_equal_s16",
}
_COMPARISON_OPERATOR_NAMES = {
    "equal": "Equal",
    "not_equal": "NotEqual",
    "greater": "Greater",
    "greater_equal": "GreaterEqual",
    "less": "Less",
    "less_equal": "LessEqual",
}


def _build_dequantize_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a QuantizationFunctions Dequantize generated test (S8 or S16 input, float32
    output). Both the `default` (per-op ReLU/ReLU6 post-activation) and `float` (no
    activation) descriptor suites map to the same kernel_fn/builder."""
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if operator != "Dequantize" or activation_dtype not in ("S8", "S16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_dequantize_s8_f32/s16_f32."
        )
    activation = str(descriptor.get("activation", "NONE"))
    if activation not in _ACTIVATION_KIND:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: activation={activation!r} is not one of NONE/RELU/RELU6."
        )
    input_shape = tuple(int(v) for v in descriptor.get("input_shape", []))
    if not input_shape or input_shape[0] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size > 1 is not yet supported by the hardware bridge."
        )
    size = int(np.prod(input_shape))

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    numpy_dtype = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}[activation_dtype]
    input_flat = np.array(_extract_array(header_text, f"{prefix}_input"), dtype=numpy_dtype)
    expected_flat = np.array(_extract_float_array(header_text, f"{prefix}_expected_output"), dtype=np.float32)
    if input_flat.size != size or expected_flat.size != size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: array sizes (input={input_flat.size}, "
            f"expected_output={expected_flat.size}) don't match input_shape product ({size})."
        )

    cmsis_function = "arm_dequantize_s16_f32" if activation_dtype == "S16" else "arm_dequantize_s8_f32"
    args = _extract_call_args(source_text, cmsis_function, expected_count=_DEQUANTIZE_ARG_COUNT)
    zero_point = int(args[3])
    scale = float(args[4].rstrip("fF"))

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "QuantizationFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, (1, 1, 1, size), input_flat.reshape(1, 1, 1, size), False, False),
        (2, "expected_output", "FP32", (1, 1, 1, size), expected_flat.reshape(1, 1, 1, size), False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="QuantizationFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="QuantizationFunctions", operator=operator, dtype=activation_dtype),
        scalar_parameters={
            "input_offset": zero_point,
            "scale_bits": _quant_scale_to_bits(scale),
            "activation_kind": _ACTIVATION_KIND[activation],
            "output_h": 1,
            "output_w": 1,
            "output_c": size,
        },
        tensor_dtypes={"input": activation_dtype, "output": "FP32"},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": "FP32", "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor.get("resolved_comparison", {"mode": "float"})),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


def _build_requantize_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if operator != "Requantize" or activation_dtype not in ("S8", "S16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_requantize_s8_s8/s16_s16."
        )

    input_shape = tuple(int(v) for v in descriptor.get("input_shape", []))
    if not input_shape or input_shape[0] != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size > 1 is not yet supported by the hardware bridge."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_flat = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype)
    expected_flat = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype)
    size = int(np.prod(input_shape))
    if input_flat.size != size or expected_flat.size != size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: array sizes (input={input_flat.size}, expected_output={expected_flat.size}) "
            f"don't match input_shape product ({size})."
        )

    cmsis_function = "arm_requantize_s16_s16" if activation_dtype == "S16" else "arm_requantize_s8_s8"
    args = _extract_call_args(source_text, cmsis_function, expected_count=_REQUANTIZE_ARG_COUNT)

    input_data = input_flat.reshape(input_shape)
    expected_output = expected_flat.reshape(input_shape)
    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "expected_output", activation_dtype, input_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=activation_dtype),
        scalar_parameters={
            "out_mult": int(args[3]),
            "out_shift": int(args[4]),
            "input_offset": int(args[5]),
            "output_offset": int(args[6]),
        },
        tensor_dtypes={"input": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor.get("resolved_comparison", {"mode": "exact_int"})),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


def _build_comparison_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    operation = str(descriptor.get("operation", "")).lower()
    registry_operator = _COMPARISON_OPERATOR_NAMES.get(operation)
    cmsis_function = _COMPARISON_FUNCTIONS.get((operation, activation_dtype))
    if registry_operator is None or cmsis_function is None:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operation={operation!r} activation_dtype={activation_dtype!r} is not "
            "bridgeable by the ComparisonFunctions adapter."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_1_dims = _extract_dims(header_text, f"{prefix}_input_1_dims")
    input_2_dims = _extract_dims(header_text, f"{prefix}_input_2_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    input_1_shape = (input_1_dims["n"], input_1_dims["h"], input_1_dims["w"], input_1_dims["c"])
    input_2_shape = (input_2_dims["n"], input_2_dims["h"], input_2_dims["w"], input_2_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])

    numpy_dtype = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}[activation_dtype]
    input_1_flat = np.array(_extract_array(header_text, f"{prefix}_input_1"), dtype=numpy_dtype)
    input_2_flat = np.array(_extract_array(header_text, f"{prefix}_input_2"), dtype=numpy_dtype)
    expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=np.bool_)
    if input_1_flat.size != int(np.prod(input_1_shape)) or input_2_flat.size != int(np.prod(input_2_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated array sizes (input_1={input_1_flat.size}, input_2={input_2_flat.size}) "
            f"don't match header dims (input_1_shape={input_1_shape}, input_2_shape={input_2_shape})."
        )
    if expected_flat.size != int(np.prod(output_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match output dims ({output_shape})."
        )

    args = _extract_call_args(source_text, cmsis_function, expected_count=_COMPARISON_ARG_COUNT)
    scalar_parameters = {
        "output_n": output_dims["n"],
        "output_h": output_dims["h"],
        "output_w": output_dims["w"],
        "output_c": output_dims["c"],
        "input1_offset": int(args[7]),
        "input1_mult": int(args[8]),
        "input1_shift": int(args[9]),
        "input2_offset": int(args[10]),
        "input2_mult": int(args[11]),
        "input2_shift": int(args[12]),
        "left_shift": int(args[13]),
    }

    input_1_data = input_1_flat.reshape(input_1_shape)
    input_2_data = input_2_flat.reshape(input_2_shape)
    expected_output = expected_flat.reshape(output_shape)

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_1_shape, input_1_data, False, False),
        (2, "input_1", activation_dtype, input_2_shape, input_2_data, False, False),
        (3, "expected_output", "BOOL", output_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=registry_operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=registry_operator, dtype=activation_dtype),
        scalar_parameters=scalar_parameters,
        tensor_dtypes={"input": activation_dtype, "output": "BOOL"},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": "BOOL", "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison={"mode": "bool"},
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


def _build_prelu_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge an ActivationFunctions PReLU generated test (S8/S16 or FP32/FP16). Unlike the pure unary
    activations, PReLU takes a second (broadcastable) alpha tensor input -- structurally
    closer to BasicMathFunctions elementwise binary ops, just with PReLU's own scalar-param
    set (input_offset/alpha_offset/output_offset + separate identity/alpha multiplier-shift
    pairs, no activation clamp)."""
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    expected_status = str(descriptor.get("expected_status", "ARM_CMSIS_NN_SUCCESS"))
    expects_status = expected_status != "ARM_CMSIS_NN_SUCCESS"
    if operator != "PReLU" or activation_dtype not in ("S8", "S16", "FP32", "FP16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_prelu_s8/s16/f32/f16."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    alpha_dims = _extract_dims(header_text, f"{prefix}_alpha_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    alpha_shape = (alpha_dims["n"], alpha_dims["h"], alpha_dims["w"], alpha_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])

    numpy_dtype = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}[activation_dtype]
    extract_tensor = (lambda name: np.array(_extract_typed_array(header_text, name, activation_dtype), dtype=numpy_dtype)) if activation_dtype in ("FP32", "FP16") else (lambda name: np.array(_extract_array(header_text, name), dtype=numpy_dtype))
    input_flat = extract_tensor(f"{prefix}_input")
    alpha_flat = extract_tensor(f"{prefix}_alpha")
    if input_flat.size != int(np.prod(input_shape)) or alpha_flat.size < int(np.prod(alpha_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated array sizes (input={input_flat.size}, "
            f"alpha={alpha_flat.size}) don't match header dims (input_shape={input_shape}, "
            f"alpha_shape={alpha_shape})."
        )
    input_data = input_flat.reshape(input_shape)
    alpha_data = _reshape_generated_prefix(
        alpha_flat,
        alpha_shape,
        generated_test=generated_test,
        tensor_name="alpha",
        context=f"alpha_shape={alpha_shape}",
    )
    comparison: dict[str, int | str]
    if expects_status:
        expected_output = np.array([], dtype=numpy_dtype)
        expected_output_shape = (0,)
        comparison = _status_comparison(expected_status)
    else:
        expected_flat = extract_tensor(f"{prefix}_expected_output")
        if expected_flat.size < int(np.prod(output_shape)):
            raise UnsupportedGeneratedTestError(
                f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match header "
                f"output_dims product ({int(np.prod(output_shape))})"
            )
        expected_output = _reshape_generated_prefix(
            expected_flat,
            output_shape,
            generated_test=generated_test,
            tensor_name="expected_output",
            context=f"output_shape={output_shape}",
        )
        expected_output_shape = tuple(int(v) for v in expected_output.shape)
        comparison = dict(descriptor.get("resolved_comparison", {"mode": "float" if activation_dtype in ("FP32", "FP16") else "exact_int"}))

    if activation_dtype in ("FP32", "FP16"):
        cmsis_function = "arm_prelu_f16" if activation_dtype == "FP16" else "arm_prelu_f32"
        _extract_call_args(source_text, cmsis_function, expected_count=6)
        scalar_parameters = {
            **({"output_n": output_dims["n"]} if output_dims["n"] != 1 else {}),
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
        }
    else:
        cmsis_function = "arm_prelu_s16" if activation_dtype == "S16" else "arm_prelu_s8"
        args = _extract_call_args(source_text, cmsis_function, expected_count=_PRELU_ARG_COUNT)
        scalar_parameters = {
            "input_offset": int(args[4]),
            "alpha_offset": int(args[5]),
            "output_offset": int(args[6]),
            "out_mult": int(args[7]),
            "out_shift": int(args[8]),
            "out_mult_alpha": int(args[9]),
            "out_shift_alpha": int(args[10]),
            **({"output_n": output_dims["n"]} if output_dims["n"] != 1 else {}),
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
        }

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "ActivationFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "input_1", activation_dtype, alpha_shape, alpha_data, False, False),
        (3, "expected_output", activation_dtype, expected_output_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="ActivationFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="ActivationFunctions", operator=operator, dtype=activation_dtype),
        scalar_parameters=scalar_parameters,
        tensor_dtypes={"input": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


# arm_prelu_scalar_s8/s16(scalar_vect, non_scalar_vect, scalar_is_input, input_offset,
#    alpha_offset, output_offset, output_mult_identity, output_shift_identity,
#    output_mult_alpha, output_shift_alpha, output, block_size) -- a direct flat-vector API
# (no cmsis_nn_dims at all) used when one side is a true per-pixel scalar. Some generated
# tests invoke it once per pixel with a fixed block_size; the firmware mirrors that loop
# using the scalar_input blob length and a shared per-pixel block_size scalar.
_PRELU_SCALAR_ARG_COUNT = 12


def _build_prelu_scalar_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge an ActivationFunctions PReLUScalar generated test (S8 or S16). Unlike
    dims-based PReLU, this is a flat-vector API: one operand is a true scalar (1 element),
    the other a `block_size`-element vector -- there's no cmsis_nn_dims/broadcast machinery
    at all. `scalar_is_input` is always `true` in the generated harness, so only the
    single-pixel (num_pixels == 1) case is bridgeable with a 1:1 mapping to one firmware
    kernel call."""
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if operator != "PReLUScalar" or activation_dtype not in ("S8", "S16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_prelu_scalar_s8/s16."
        )
    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    numpy_dtype = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}[activation_dtype]
    scalar_flat = np.array(_extract_array(header_text, f"{prefix}_scalar_input"), dtype=numpy_dtype)
    alpha_flat = np.array(_extract_array(header_text, f"{prefix}_alpha"), dtype=numpy_dtype)
    expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=numpy_dtype)
    if scalar_flat.size < 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: scalar_input array is empty."
        )
    call_args = _extract_all_call_args(source_text, "arm_prelu_scalar_s16" if activation_dtype == "S16" else "arm_prelu_scalar_s8", expected_count=_PRELU_SCALAR_ARG_COUNT)
    if len(call_args) != scalar_flat.size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: scalar_input has {scalar_flat.size} elements but generated source contains "
            f"{len(call_args)} arm_prelu_scalar call(s)."
        )
    block_sizes = {int(args[11]) for args in call_args}
    if len(block_sizes) != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: arm_prelu_scalar block_size varies across generated calls ({sorted(block_sizes)})."
        )
    shared_scalar_params = {tuple(int(args[index]) for index in range(3, 10)) for args in call_args}
    if len(shared_scalar_params) != 1:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: arm_prelu_scalar quantization scalars differ across generated calls."
        )
    block_size = block_sizes.pop()
    num_pixels = scalar_flat.size
    if alpha_flat.size != num_pixels * block_size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: alpha size ({alpha_flat.size}) does not equal num_pixels * block_size "
            f"({num_pixels} * {block_size})."
        )
    if expected_flat.size != alpha_flat.size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match alpha "
            f"(size={alpha_flat.size})."
        )

    cmsis_function = "arm_prelu_scalar_s16" if activation_dtype == "S16" else "arm_prelu_scalar_s8"
    args = call_args[0]
    input_offset, alpha_offset, output_offset = (int(args[3]), int(args[4]), int(args[5]))
    out_mult, out_shift = (int(args[6]), int(args[7]))
    out_mult_alpha, out_shift_alpha = (int(args[8]), int(args[9]))

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "ActivationFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, (1, 1, 1, num_pixels), scalar_flat.reshape(1, 1, 1, num_pixels), False, False),
        (2, "input_1", activation_dtype, (1, 1, num_pixels, block_size), alpha_flat.reshape(1, 1, num_pixels, block_size), False, False),
        (3, "expected_output", activation_dtype, (1, 1, num_pixels, block_size), expected_flat.reshape(1, 1, num_pixels, block_size), False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="ActivationFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="ActivationFunctions", operator=operator, dtype=activation_dtype),
        scalar_parameters={
            "input_offset": input_offset,
            "alpha_offset": alpha_offset,
            "output_offset": output_offset,
            "out_mult": out_mult,
            "out_shift": out_shift,
            "out_mult_alpha": out_mult_alpha,
            "out_shift_alpha": out_shift_alpha,
            "block_size": block_size,
            "output_h": num_pixels,
            "output_w": 1,
            "output_c": block_size,
        },
        tensor_dtypes={"input": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor.get("resolved_comparison", {"mode": "exact_int"})),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


# arm_softmax_s8/arm_softmax_s16/arm_softmax_s8_s16 all take a fixed
# (input, num_rows, row_size, mult, shift[, diff_min | softmax_params], output) call shape --
# num_rows/row_size/mult/shift are inlined literal call arguments (like the elementwise/
# activation ops above), so `_extract_call_args()` reads them positionally per kernel_fn.
_SOFTMAX_ARG_COUNT = 7


def _build_softmax_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a SoftmaxFunctions Softmax generated test. Five CMSIS-NN kernels are used
    depending on the descriptor's (activation_dtype, hint.force_cmsis, hint.output_dtype)
    combination -- detected here directly from which kernel function the generator actually
    emitted in the generated `.c` file (the descriptor's `operator` field is always
    "Softmax" for all three, so the kernel variant can't be read off it alone):
      - `arm_softmax_s8`      (S8 in, S8 out)   -- kernel_id lookup dtype S8
      - `arm_softmax_s16`     (S16 in, S16 out, needs the fixed CMSIS-NN LUT tables
                               embedded once in firmware) -- kernel_id lookup dtype S16
      - `arm_softmax_s8_s16`  (S8 in, S16 out, the `force_cmsis`+`output_dtype: S16` hint
                               combination) -- registered under operator "SoftmaxS8S16"
      - `arm_softmax_f32`     (FP32 in, FP32 out)
      - `arm_softmax_f16`     (FP16 in, FP16 out)
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    if operator != "Softmax":
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} is not bridgeable -- hardware benchmark firmware "
            f"only dispatches arm_softmax_s8/s16/s8_s16/f32/f16."
        )

    source_path = _find_source_file(generated_test.directory)
    source_text = source_path.read_text(encoding="utf-8")
    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    if re.search(r"\barm_softmax_f16\s*\(", source_text):
        cmsis_function = "arm_softmax_f16"
        lookup_operator, lookup_dtype = "Softmax", "FP16"
        input_dtype = output_dtype = "FP16"
    elif re.search(r"\barm_softmax_f32\s*\(", source_text):
        cmsis_function = "arm_softmax_f32"
        lookup_operator, lookup_dtype = "Softmax", "FP32"
        input_dtype = output_dtype = "FP32"
    elif re.search(r"\barm_softmax_s8_s16\s*\(", source_text):
        cmsis_function = "arm_softmax_s8_s16"
        lookup_operator, lookup_dtype = "SoftmaxS8S16", "S8"
        input_dtype, output_dtype = "S8", "S16"
    elif re.search(r"\barm_softmax_s16\s*\(", source_text):
        cmsis_function = "arm_softmax_s16"
        lookup_operator, lookup_dtype = "Softmax", "S16"
        input_dtype = output_dtype = "S16"
    elif re.search(r"\barm_softmax_s8\s*\(", source_text):
        cmsis_function = "arm_softmax_s8"
        lookup_operator, lookup_dtype = "Softmax", "S8"
        input_dtype = output_dtype = "S8"
    else:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: no arm_softmax_s8/s16/s8_s16/f32/f16 call found in generated source."
        )

    expected_count = 4 if input_dtype in ("FP32", "FP16") else _SOFTMAX_ARG_COUNT
    args = _extract_call_args(source_text, cmsis_function, expected_count=expected_count)
    if input_dtype in ("FP32", "FP16"):
        num_rows, row_size = (int(args[1]), int(args[2]))
        mult = shift = diff_min = 0
    else:
        num_rows, row_size, mult, shift = (int(args[1]), int(args[2]), int(args[3]), int(args[4]))
        diff_min = 0 if cmsis_function == "arm_softmax_s16" else int(args[5])
    size = num_rows * row_size

    dtype_map = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}
    input_numpy_dtype = dtype_map[input_dtype]
    output_numpy_dtype = dtype_map[output_dtype]
    input_flat = np.array(_extract_typed_array(header_text, f"{prefix}_input", input_dtype), dtype=input_numpy_dtype)
    expected_flat = np.array(_extract_typed_array(header_text, f"{prefix}_expected_output", output_dtype), dtype=output_numpy_dtype)
    if input_flat.size != size or expected_flat.size != size:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: array sizes (input={input_flat.size}, "
            f"expected_output={expected_flat.size}) don't match num_rows*row_size ({size})."
        )

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "SoftmaxFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", input_dtype, (1, 1, 1, size), input_flat.reshape(1, 1, 1, size), False, False),
        (2, "expected_output", output_dtype, (1, 1, 1, size), expected_flat.reshape(1, 1, 1, size), False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=lookup_operator,
        family="SoftmaxFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="SoftmaxFunctions", operator=lookup_operator, dtype=lookup_dtype),
        scalar_parameters={
            "num_rows": num_rows,
            "row_size": row_size,
            "out_mult": mult,
            "out_shift": shift,
            "diff_min": diff_min,
        },
        tensor_dtypes={"input": input_dtype, "output": output_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": output_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor["resolved_comparison"]),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )

# arm_abs_{s8,s16}(input, input_offset, output, out_offset, out_mult, out_shift,
#    needs_rescale, out_activation_min, out_activation_max, block_size)
_ABS_ARG_COUNT = 10


def _reduced_dims_from_axis(input_dims: dict[str, int], axis: int) -> dict[str, int]:
    if axis < 0 or axis > 3:
        raise UnsupportedGeneratedTestError(f"Unsupported reduction axis {axis}; expected a value in [0, 3].")
    output_dims = dict(input_dims)
    output_dims[("n", "h", "w", "c")[axis]] = 1
    return output_dims


def _build_abs_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if operator != "Abs" or activation_dtype not in ("S8", "S16", "FP32", "FP16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_abs_s8/s16/f32/f16."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])

    input_flat = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype)
    expected_flat = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype)
    if input_flat.size != int(np.prod(input_shape)) or expected_flat.size != int(np.prod(output_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated array sizes (input={input_flat.size}, expected_output={expected_flat.size}) "
            f"don't match header dims (input_shape={input_shape}, output_shape={output_shape})."
        )
    input_data = input_flat.reshape(input_shape)
    expected_output = expected_flat.reshape(output_shape)

    cmsis_function = {"S8": "arm_abs_s8", "S16": "arm_abs_s16", "FP32": "arm_nn_abs_f32", "FP16": "arm_nn_abs_f16"}[activation_dtype]
    sidecar = _load_generation_sidecar(generated_test.directory)
    if sidecar is not None:
        scalars = sidecar["scalars"]
        if activation_dtype in {"FP32", "FP16"}:
            scalar_parameters = {"block_size": int(scalars["block_size"])}
        else:
            scalar_parameters = {
                "input_offset": int(scalars["input_offset"]),
                "output_offset": int(scalars["output_offset"]),
                "out_mult": int(scalars["out_mult"]),
                "out_shift": int(scalars["out_shift"]),
                "needs_rescale": int(scalars["needs_rescale"]),
                "activation_min": int(scalars["out_activation_min"]),
                "activation_max": int(scalars["out_activation_max"]),
            }
    else:
        source_path = _find_source_file(generated_test.directory)
        source_text = source_path.read_text(encoding="utf-8")
        expected_count = 3 if activation_dtype in {"FP32", "FP16"} else _ABS_ARG_COUNT
        args = _extract_call_args(source_text, cmsis_function, expected_count=expected_count)
        if activation_dtype in {"FP32", "FP16"}:
            scalar_parameters = {"block_size": int(args[2])}
        else:
            scalar_parameters = {
                "input_offset": int(args[1]),
                "output_offset": int(args[3]),
                "out_mult": int(args[4]),
                "out_shift": int(args[5]),
                "needs_rescale": int(args[6]),
                "activation_min": int(args[7]),
                "activation_max": int(args[8]),
            }

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "expected_output", activation_dtype, output_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=activation_dtype),
        scalar_parameters=scalar_parameters,
        tensor_dtypes={"input": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(
            descriptor.get("resolved_comparison", {"mode": "exact_int"} if activation_dtype not in ("FP32", "FP16") else default_comparison_for_dtype(activation_dtype))
        ),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


_ARG_REDUCTION_FUNCTIONS = {
    ("ArgMax", "S8"): "arm_argmax_s8",
    ("ArgMax", "S16"): "arm_argmax_s16",
    ("ArgMin", "S8"): "arm_argmin_s8",
    ("ArgMin", "S16"): "arm_argmin_s16",
}
_ARG_REDUCTION_ARG_COUNT = 4

_AXIS_REDUCTION_FUNCTIONS = {
    ("Mean", "S8"): "arm_mean_s8",
    ("Mean", "S16"): "arm_mean_s16",
    ("ReduceMax", "S8"): "arm_reduce_max_s8",
    ("ReduceMax", "S16"): "arm_reduce_max_s16",
    ("ReduceMin", "S8"): "arm_reduce_min_s8",
    ("ReduceMin", "S16"): "arm_reduce_min_s16",
}
_MEAN_ARG_COUNT = 9


def _build_basic_math_reduction_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if (operator, activation_dtype) not in _ARG_REDUCTION_FUNCTIONS and (operator, activation_dtype) not in _AXIS_REDUCTION_FUNCTIONS:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable by the BasicMathFunctions reduction adapter."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name
    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    input_numpy_dtype = np.int16 if activation_dtype == "S16" else np.int8
    input_flat = np.array(_extract_array(header_text, f"{prefix}_input"), dtype=input_numpy_dtype)
    if input_flat.size != int(np.prod(input_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input array size ({input_flat.size}) doesn't match header input_dims ({input_shape})."
        )
    input_data = input_flat.reshape(input_shape)

    scalar_parameters: dict[str, int]
    sidecar = _load_generation_sidecar(generated_test.directory)
    if (operator, activation_dtype) in _ARG_REDUCTION_FUNCTIONS:
        cmsis_function = _ARG_REDUCTION_FUNCTIONS[(operator, activation_dtype)]
        if sidecar is not None:
            axis = int(sidecar["scalars"]["axis"])
        else:
            source_path = _find_source_file(generated_test.directory)
            source_text = source_path.read_text(encoding="utf-8")
            args = _extract_call_args(source_text, cmsis_function, expected_count=_ARG_REDUCTION_ARG_COUNT)
            axis = int(args[2])
        output_dims = _reduced_dims_from_axis(input_dims, axis)
        output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])
        expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=np.int32)
        scalar_parameters = {
            "axis": axis,
            "output_n": output_dims["n"],
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
        }
        output_dtype = "S32"
    else:
        output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
        axis_dims = _extract_dims(header_text, f"{prefix}_axis_dims")
        output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])
        expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=input_numpy_dtype)
        scalar_parameters = {
            "output_n": output_dims["n"],
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
            "axis_n": axis_dims["n"],
            "axis_h": axis_dims["h"],
            "axis_w": axis_dims["w"],
            "axis_c": axis_dims["c"],
        }
        cmsis_function = _AXIS_REDUCTION_FUNCTIONS[(operator, activation_dtype)]
        if operator == "Mean":
            if sidecar is not None:
                scalars = sidecar["scalars"]
                scalar_parameters.update(
                    {
                        "input_offset": int(scalars["input_offset"]),
                        "output_offset": int(scalars["out_offset"]),
                        "out_mult": int(scalars["out_mult"]),
                        "out_shift": int(scalars["out_shift"]),
                    }
                )
            else:
                source_path = _find_source_file(generated_test.directory)
                source_text = source_path.read_text(encoding="utf-8")
                args = _extract_call_args(source_text, cmsis_function, expected_count=_MEAN_ARG_COUNT)
                scalar_parameters.update(
                    {
                        "input_offset": int(args[2]),
                        "output_offset": int(args[6]),
                        "out_mult": int(args[7]),
                        "out_shift": int(args[8]),
                    }
                )
        output_dtype = activation_dtype

    if expected_flat.size != int(np.prod(output_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match output dims ({output_shape})."
        )
    expected_output = expected_flat.reshape(output_shape)

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "expected_output", output_dtype, output_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    comparison = {"mode": "tolerant_int", "tolerance": 1} if operator == "Mean" else dict(
        descriptor.get("resolved_comparison", {"mode": "exact_int"})
    )
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=activation_dtype),
        scalar_parameters=scalar_parameters,
        tensor_dtypes={"input": activation_dtype, "output": output_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": output_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


_RSQRT_ARG_COUNTS = {"arm_rsqrt_s16_per_op": 8, "arm_rsqrt_s16_universal": 11}


def _build_basic_math_lut_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if operator == "Rsqrt" and activation_dtype != "S16":
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: Rsqrt is only bridgeable for activation_dtype='S16'."
        )
    if operator not in ("Sqrt", "Rsqrt") or activation_dtype not in ("S8", "S16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable by the BasicMathFunctions LUT adapter."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    input_shape = (input_dims["n"], input_dims["h"], input_dims["w"], input_dims["c"])
    numpy_dtype = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}[activation_dtype]
    input_flat = np.array(_extract_array(header_text, f"{prefix}_input"), dtype=numpy_dtype)
    if input_flat.size != int(np.prod(input_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input array size ({input_flat.size}) doesn't match header input_dims ({input_shape})."
        )
    input_data = input_flat.reshape(input_shape)

    if operator == "Sqrt":
        output_shape = input_shape
        expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=numpy_dtype)
        cmsis_function = f"arm_sqrt_{'s16' if activation_dtype == 'S16' else 's8'}"
        lut_dtype = activation_dtype
        lut_name = "sqrt_lut"
        scalar_parameters: dict[str, int] = {}
        registry_operator = operator
    else:
        output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
        output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])
        expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=np.int16)
        call_style = str(descriptor.get("hint", {}).get("call_style", "per_op")).lower()
        if call_style == "universal":
            cmsis_function = "arm_rsqrt_s16_universal"
            lut_dtype = "S32"
            scalar_keys = ("input_offset", "output_offset", "out_mult", "out_shift", "needs_rescale", "activation_min", "activation_max")
            arg_indexes = (1, 3, 4, 5, 6, 7, 8)
            registry_operator = "RsqrtUniversal"
        else:
            cmsis_function = "arm_rsqrt_s16_per_op"
            lut_dtype = "S16"
            scalar_keys = ("input_offset", "output_offset", "activation_min", "activation_max")
            arg_indexes = (1, 3, 4, 5)
            registry_operator = operator
        source_path = _find_source_file(generated_test.directory)
        source_text = source_path.read_text(encoding="utf-8")
        args = _extract_call_args(source_text, cmsis_function, expected_count=_RSQRT_ARG_COUNTS[cmsis_function])
        scalar_parameters = {key: int(args[index]) for key, index in zip(scalar_keys, arg_indexes)}
        lut_name = f"{prefix}_rsqrt_lut"

    if expected_flat.size != int(np.prod(output_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match output shape ({output_shape})."
        )
    expected_output = expected_flat.reshape(output_shape)

    lut_numpy_dtype = {"S8": np.int8, "S16": np.int16, "S32": np.int32}[lut_dtype]
    lut_flat = np.array(_extract_array(header_text, lut_name), dtype=lut_numpy_dtype)
    lut_shape = (int(lut_flat.size),)

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "weights", lut_dtype, lut_shape, lut_flat, False, False),
        (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=registry_operator, dtype=activation_dtype),
        scalar_parameters=scalar_parameters,
        tensor_dtypes={"input": activation_dtype, "weights": lut_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor.get("resolved_comparison", {"mode": "exact_int"})),
        scratch_bytes=0,
        capabilities=[cmsis_function],
    )


# arm_add_s8/arm_sub_s8 share an identical CMSIS-NN signature and argument order:
#   (input1, &input1_dims, input2, &input2_dims,
#    input1_offset, input1_mult, input1_shift,
#    input2_offset, input2_mult, input2_shift,
#    left_shift,
#    output, &output_dims,
#    out_offset, out_mult, out_shift,
#    out_activation_min, out_activation_max)
_ELEMENTWISE_BINARY_ARG_COUNT = 18
_ELEMENTWISE_BINARY_CMSIS_FUNCTION = {
    ("Add", "S8"): "arm_add_s8",
    ("Add", "S16"): "arm_add_s16",
    ("Add", "FP32"): "arm_elementwise_add_f32",
    ("Add", "FP16"): "arm_elementwise_add_f16",
    ("Sub", "S8"): "arm_sub_s8",
    ("Sub", "S16"): "arm_sub_s16",
    ("Sub", "FP32"): "arm_elementwise_sub_f32",
    ("Sub", "FP16"): "arm_elementwise_sub_f16",
}
_ELEMENTWISE_BINARY_SUPPORTED_DTYPES = ("S8", "S16", "FP32", "FP16")

# arm_mul_s8(input1_data, &input1_dims, input2_data, &input2_dims,
#    input1_offset, input2_offset,
#    output_data, &output_dims,
#    out_offset, out_mult, out_shift,
#    out_activation_min, out_activation_max)
# Unlike Add/Sub, Mul has no per-input mult/shift or left_shift arguments.
_MUL_ARG_COUNT = 13


def _extract_elementwise_binary_tensors(
    header_text: str,
    prefix: str,
    generated_test: GeneratedTestCase,
    operator: str,
    activation_dtype: str = "S8",
    *,
    allow_batch: bool = False,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], np.ndarray, np.ndarray, np.ndarray, dict]:
    """Shared dims/array extraction for BasicMathFunctions binary elementwise ops
    (Add/Sub/Mul all share the same input1/input2/output_dims + input1/input2/expected_output
    array naming convention in the generated header). Supports both S8 and S16 activations --
    CMSIS-NN's S16 elementwise kernels are argument-for-argument identical to their S8
    counterparts, just with int16_t data."""
    numpy_dtype = {"S8": np.int8, "S16": np.int16, "FP32": np.float32, "FP16": np.float16}[activation_dtype]
    input1_dims = _extract_dims(header_text, f"{prefix}_input1_dims")
    input2_dims = _extract_dims(header_text, f"{prefix}_input2_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    if not allow_batch and (input1_dims["n"] != 1 or input2_dims["n"] != 1):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: batch size > 1 is not yet supported by the hardware "
            f"hardware bridge (firmware dispatches a single {operator} invocation per case)."
        )
    input1_shape = (input1_dims["n"], input1_dims["h"], input1_dims["w"], input1_dims["c"])
    input2_shape = (input2_dims["n"], input2_dims["h"], input2_dims["w"], input2_dims["c"])
    output_shape = (output_dims["n"], output_dims["h"], output_dims["w"], output_dims["c"])

    extract_array = _extract_typed_array if activation_dtype in {"FP32", "FP16"} else _extract_array
    input1_flat = np.array(extract_array(header_text, f"{prefix}_input1", activation_dtype) if activation_dtype in {"FP32", "FP16"} else extract_array(header_text, f"{prefix}_input1"), dtype=numpy_dtype)
    input2_flat = np.array(extract_array(header_text, f"{prefix}_input2", activation_dtype) if activation_dtype in {"FP32", "FP16"} else extract_array(header_text, f"{prefix}_input2"), dtype=numpy_dtype)
    expected_flat = np.array(extract_array(header_text, f"{prefix}_expected_output", activation_dtype) if activation_dtype in {"FP32", "FP16"} else extract_array(header_text, f"{prefix}_expected_output"), dtype=numpy_dtype)
    if input1_flat.size != int(np.prod(input1_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input1 size ({input1_flat.size}) doesn't match header dims "
            f"(input1_shape={input1_shape})."
        )
    if input2_flat.size < int(np.prod(input2_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated input2 size ({input2_flat.size}) is smaller than header dims "
            f"(input2_shape={input2_shape})."
        )
    if expected_flat.size != int(np.prod(output_shape)):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: expected_output size ({expected_flat.size}) does not match "
            f"header output_dims product ({int(np.prod(output_shape))})"
        )
    input1_data = input1_flat.reshape(input1_shape)
    # Add/Sub/Mul float kernels (arm_elementwise_{add,sub,mul}_f32/f16) are flat block_size
    # calls with no broadcast awareness -- the generator pre-tiles input2 up to the full
    # output size even when input2_dims describes a smaller (scalar/channel/etc.) logical
    # shape. Maximum/Minimum, by contrast, use dims-based kernels that broadcast internally
    # and keep the compact (non-tiled) input2 array matching input2_shape. Truncating a
    # pre-tiled Add/Sub/Mul input2 down to input2_shape's product silently sends the wrong
    # (undersized) data to hardware while FVP -- which runs the original .c source with the
    # full pre-tiled array -- still passes. Detect which convention applies from the actual
    # array length rather than truncating unconditionally.
    if input2_flat.size == int(np.prod(output_shape)):
        input2_data = input2_flat.reshape(output_shape)
        input2_shape = output_shape
    else:
        input2_data = input2_flat[: int(np.prod(input2_shape))].reshape(input2_shape)
    expected_output = expected_flat.reshape(output_shape)
    return input1_shape, input2_shape, input1_data, input2_data, expected_output, output_dims


def _require_flat_operands(
    generated_test: GeneratedTestCase,
    input1_shape: tuple[int, ...],
    input2_shape: tuple[int, ...],
    output_dims: dict,
) -> None:
    """Refuse operands the flat kernels cannot take."""
    output_count = _shape_product(_dims_dict_to_shape(output_dims))
    if _shape_product(input1_shape) != output_count or _shape_product(input2_shape) != output_count:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: firmware has no float broadcast dispatch yet "
            f"(input shapes {input1_shape} and {input2_shape}, output {output_count} elements)."
        )


def _write_elementwise_binary_bundle(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    operator: str,
    cmsis_function: str,
    activation_dtype: str,
    output_dims: dict,
    input1_shape: tuple[int, int, int, int],
    input2_shape: tuple[int, int, int, int],
    input1_data: np.ndarray,
    input2_data: np.ndarray,
    expected_output: np.ndarray,
    scalar_parameters: dict[str, int],
    output_root: Path | None,
    include_output_n: bool = False,
) -> CaseBundle:
    """Shared CaseBundle assembly for BasicMathFunctions binary elementwise ops
    (Add/Sub/Mul/Maximum/Minimum), parameterized over activation_dtype (S8, S16, FP32, or FP16)."""
    descriptor = generated_test.descriptor
    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input1_shape, input1_data, False, False),
        (2, "input_1", activation_dtype, input2_shape, input2_data, False, False),
        (3, "expected_output", activation_dtype, tuple(int(v) for v in expected_output.shape), expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=operator, dtype=activation_dtype),
        scalar_parameters={
            **scalar_parameters,
            **({"output_n": output_dims["n"]} if include_output_n else {}),
            "output_h": output_dims["h"],
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
        },
        tensor_dtypes={"input": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(
            descriptor.get("resolved_comparison", {"mode": "exact_int"} if activation_dtype not in ("FP32", "FP16") else default_comparison_for_dtype(activation_dtype))
        ),
        scratch_bytes=0,
        capabilities=[f"{cmsis_function}"],
    )



def _build_elementwise_binary_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a BasicMathFunctions Add/Sub generated test (S8 or S16). Unlike Convolve's
    `cmsis_nn_conv_params` struct, these ops have no named scalar-params struct in the
    generated header -- their quant scalars are inlined as call arguments in the generated
    `.c` file, so they're extracted positionally via `_extract_call_args` instead of
    `_extract_scalar`/`_extract_nested_scalar`.
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if activation_dtype not in _ELEMENTWISE_BINARY_SUPPORTED_DTYPES:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: activation_dtype={activation_dtype!r} is not bridgeable -- "
            f"hardware benchmark firmware only dispatches {_ELEMENTWISE_BINARY_SUPPORTED_DTYPES} {operator} kernels."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input1_shape, input2_shape, input1_data, input2_data, expected_output, output_dims = (
        _extract_elementwise_binary_tensors(
            header_text, prefix, generated_test, operator, activation_dtype, allow_batch=True
        )
    )

    if activation_dtype in {"FP32", "FP16"}:
        _require_flat_operands(generated_test, input1_shape, input2_shape, output_dims)
    cmsis_function = _ELEMENTWISE_BINARY_CMSIS_FUNCTION[(operator, activation_dtype)]
    sidecar = _load_generation_sidecar(generated_test.directory)
    if sidecar is not None:
        scalars = sidecar["scalars"]
        if activation_dtype in {"FP32", "FP16"}:
            scalar_parameters = {
                "block_size": int(scalars["block_size"]),
                "float_activation_min_bits": int(np.asarray(np.float32(float(str(scalars["out_activation_min_literal"] if "out_activation_min_literal" in scalars else scalars["out_activation_min"]).rstrip("f"))), dtype=np.float32).view(np.int32).item()),
                "float_activation_max_bits": int(np.asarray(np.float32(float(str(scalars["out_activation_max_literal"] if "out_activation_max_literal" in scalars else scalars["out_activation_max"]).rstrip("f"))), dtype=np.float32).view(np.int32).item()),
            }
        else:
            scalar_parameters = {
                "input1_offset": int(scalars["input1_offset"]),
                "input1_mult": int(scalars["input1_mult"]),
                "input1_shift": int(scalars["input1_shift"]),
                "input2_offset": int(scalars["input2_offset"]),
                "input2_mult": int(scalars["input2_mult"]),
                "input2_shift": int(scalars["input2_shift"]),
                "left_shift": int(scalars["left_shift"]),
                "output_offset": int(scalars["out_offset"]),
                "out_mult": int(scalars["out_mult"]),
                "out_shift": int(scalars["out_shift"]),
                "activation_min": int(scalars["out_activation_min"]),
                "activation_max": int(scalars["out_activation_max"]),
            }
    else:
        source_path = _find_source_file(generated_test.directory)
        source_text = source_path.read_text(encoding="utf-8")
        expected_count = 6 if activation_dtype in {"FP32", "FP16"} else _ELEMENTWISE_BINARY_ARG_COUNT
        args = _extract_call_args(source_text, cmsis_function, expected_count=expected_count)
        if activation_dtype in {"FP32", "FP16"}:
            scalar_parameters = {
                "block_size": int(args[5]),
                "float_activation_min_bits": int(np.asarray(np.float32(args[3]), dtype=np.float32).view(np.int32).item()),
                "float_activation_max_bits": int(np.asarray(np.float32(args[4]), dtype=np.float32).view(np.int32).item()),
            }
        else:
            input1_offset, input1_mult, input1_shift = (int(args[4]), int(args[5]), int(args[6]))
            input2_offset, input2_mult, input2_shift = (int(args[7]), int(args[8]), int(args[9]))
            left_shift = int(args[10])
            out_offset, out_mult, out_shift = (int(args[13]), int(args[14]), int(args[15]))
            activation_min, activation_max = (int(args[16]), int(args[17]))

            scalar_parameters = {
                "input1_offset": input1_offset,
                "input1_mult": input1_mult,
                "input1_shift": input1_shift,
                "input2_offset": input2_offset,
                "input2_mult": input2_mult,
                "input2_shift": input2_shift,
                "left_shift": left_shift,
                "output_offset": out_offset,
                "out_mult": out_mult,
                "out_shift": out_shift,
                "activation_min": activation_min,
                "activation_max": activation_max,
            }
    return _write_elementwise_binary_bundle(
        project_root,
        generated_test,
        operator=operator,
        cmsis_function=cmsis_function,
        activation_dtype=activation_dtype,
        output_dims=output_dims,
        input1_shape=input1_shape,
        input2_shape=input2_shape,
        input1_data=input1_data,
        input2_data=input2_data,
        expected_output=expected_output,
        scalar_parameters=scalar_parameters,
        output_root=output_root,
        include_output_n=(output_dims["n"] != 1),
    )


def _build_mul_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a BasicMathFunctions Mul generated test (S8 or S16). `arm_mul_s8`/`arm_mul_s16`
    have a different (shorter) signature than Add/Sub -- no per-input mult/shift, no
    left_shift -- so it gets its own positional-argument mapping while sharing the
    tensor-extraction and bundle-assembly helpers.
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if activation_dtype not in _ELEMENTWISE_BINARY_SUPPORTED_DTYPES:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: activation_dtype={activation_dtype!r} is not bridgeable -- "
            f"hardware benchmark firmware only dispatches {_ELEMENTWISE_BINARY_SUPPORTED_DTYPES} {operator} kernels."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input1_shape, input2_shape, input1_data, input2_data, expected_output, output_dims = (
        _extract_elementwise_binary_tensors(
            header_text, prefix, generated_test, operator, activation_dtype, allow_batch=True
        )
    )

    if activation_dtype in {"FP32", "FP16"}:
        _require_flat_operands(generated_test, input1_shape, input2_shape, output_dims)
    cmsis_function = {"S8": "arm_mul_s8", "S16": "arm_mul_s16", "FP32": "arm_elementwise_mul_f32", "FP16": "arm_elementwise_mul_f16"}[activation_dtype]
    sidecar = _load_generation_sidecar(generated_test.directory)
    if sidecar is not None:
        scalars = sidecar["scalars"]
        if activation_dtype in {"FP32", "FP16"}:
            scalar_parameters = {
                "block_size": int(scalars["block_size"]),
                "float_activation_min_bits": int(np.asarray(np.float32(float(str(scalars["out_activation_min_literal"] if "out_activation_min_literal" in scalars else scalars["out_activation_min"]).rstrip("f"))), dtype=np.float32).view(np.int32).item()),
                "float_activation_max_bits": int(np.asarray(np.float32(float(str(scalars["out_activation_max_literal"] if "out_activation_max_literal" in scalars else scalars["out_activation_max"]).rstrip("f"))), dtype=np.float32).view(np.int32).item()),
            }
        else:
            scalar_parameters = {
                "input1_offset": int(scalars["input1_offset"]),
                "input2_offset": int(scalars["input2_offset"]),
                "output_offset": int(scalars["out_offset"]),
                "out_mult": int(scalars["out_mult"]),
                "out_shift": int(scalars["out_shift"]),
                "activation_min": int(scalars["out_activation_min"]),
                "activation_max": int(scalars["out_activation_max"]),
            }
    else:
        source_path = _find_source_file(generated_test.directory)
        source_text = source_path.read_text(encoding="utf-8")
        expected_count = 6 if activation_dtype in {"FP32", "FP16"} else _MUL_ARG_COUNT
        args = _extract_call_args(source_text, cmsis_function, expected_count=expected_count)
        if activation_dtype in {"FP32", "FP16"}:
            scalar_parameters = {
                "block_size": int(args[5]),
                "float_activation_min_bits": int(np.asarray(np.float32(args[3]), dtype=np.float32).view(np.int32).item()),
                "float_activation_max_bits": int(np.asarray(np.float32(args[4]), dtype=np.float32).view(np.int32).item()),
            }
        else:
            input1_offset, input2_offset = (int(args[4]), int(args[5]))
            out_offset, out_mult, out_shift = (int(args[8]), int(args[9]), int(args[10]))
            activation_min, activation_max = (int(args[11]), int(args[12]))

            scalar_parameters = {
                "input1_offset": input1_offset,
                "input2_offset": input2_offset,
                "output_offset": out_offset,
                "out_mult": out_mult,
                "out_shift": out_shift,
                "activation_min": activation_min,
                "activation_max": activation_max,
            }
    return _write_elementwise_binary_bundle(
        project_root,
        generated_test,
        operator=operator,
        cmsis_function=cmsis_function,
        activation_dtype=activation_dtype,
        output_dims=output_dims,
        input1_shape=input1_shape,
        input2_shape=input2_shape,
        input1_data=input1_data,
        input2_data=input2_data,
        expected_output=expected_output,
        scalar_parameters=scalar_parameters,
        output_root=output_root,
        include_output_n=(output_dims["n"] != 1),
    )


def _build_min_max_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a BasicMathFunctions Maximum/Minimum generated test (S8 or S16). Unlike
    Add/Sub/Mul, these ops have NO quantization scalar parameters at all --
    `arm_maximum_s8/s16`/`arm_minimum_s8/s16` take only a scratch `cmsis_nn_context` (always
    `{NULL, 0}` in the generated tests; no buffer-sizing helper exists for these ops) plus the
    two input tensors and dims. No `_extract_call_args` positional extraction is needed since
    there are no scalars to read.
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    if activation_dtype not in _ELEMENTWISE_BINARY_SUPPORTED_DTYPES:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: activation_dtype={activation_dtype!r} is not bridgeable -- "
            f"hardware benchmark firmware only dispatches {_ELEMENTWISE_BINARY_SUPPORTED_DTYPES} {operator} kernels."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input1_shape, input2_shape, input1_data, input2_data, expected_output, output_dims = (
        _extract_elementwise_binary_tensors(
            header_text, prefix, generated_test, operator, activation_dtype, allow_batch=True
        )
    )

    dtype_suffix = {"S8": "s8", "S16": "s16", "FP32": "f32", "FP16": "f16"}[activation_dtype]
    cmsis_function = f"arm_maximum_{dtype_suffix}" if operator == "Maximum" else f"arm_minimum_{dtype_suffix}"
    return _write_elementwise_binary_bundle(
        project_root,
        generated_test,
        operator=operator,
        cmsis_function=cmsis_function,
        activation_dtype=activation_dtype,
        output_dims=output_dims,
        input1_shape=input1_shape,
        input2_shape=input2_shape,
        input1_data=input1_data,
        input2_data=input2_data,
        expected_output=expected_output,
        scalar_parameters={},
        output_root=output_root,
        include_output_n=(output_dims["n"] != 1),
    )


_ELEMENTWISE_SQUARED_DIFFERENCE_ARG_COUNT = 16


def _build_squared_difference_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", ""))
    # Int only: the firmware has no adapter for the flat float kernel
    # (arm_elementwise_squared_difference_f16, ns-cmsis-nn#490), and its
    # generated harness carries no activation bounds or quantization scalars,
    # so an FP16/FP32 case must skip here rather than reach the extraction below.
    if operator != "SquaredDifference" or activation_dtype not in ("S8", "S16"):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} activation_dtype={activation_dtype!r} is not "
            f"bridgeable -- hardware benchmark firmware only dispatches arm_squared_difference_s8/s16."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input1_shape, input2_shape, input1_data, input2_data, expected_output, output_dims = _extract_elementwise_binary_tensors(
        header_text,
        prefix,
        generated_test,
        operator,
        activation_dtype,
        allow_batch=True,
    )

    cmsis_function = f"arm_squared_difference_{'s16' if activation_dtype == 'S16' else 's8'}"
    sidecar = _load_generation_sidecar(generated_test.directory)
    if sidecar is not None:
        scalars = sidecar["scalars"]
        if activation_dtype in {"FP32", "FP16"}:
            scalar_parameters = {
                "block_size": int(scalars["block_size"]),
                "float_activation_min_bits": int(np.asarray(np.float32(float(str(scalars["out_activation_min_literal"] if "out_activation_min_literal" in scalars else scalars["out_activation_min"]).rstrip("f"))), dtype=np.float32).view(np.int32).item()),
                "float_activation_max_bits": int(np.asarray(np.float32(float(str(scalars["out_activation_max_literal"] if "out_activation_max_literal" in scalars else scalars["out_activation_max"]).rstrip("f"))), dtype=np.float32).view(np.int32).item()),
            }
        else:
            scalar_parameters = {
                "input1_offset": int(scalars["input1_offset"]),
                "input1_mult": int(scalars["input1_mult"]),
                "input1_shift": int(scalars["input1_shift"]),
                "input2_offset": int(scalars["input2_offset"]),
                "input2_mult": int(scalars["input2_mult"]),
                "input2_shift": int(scalars["input2_shift"]),
                "left_shift": int(scalars["left_shift"]),
                "output_offset": int(scalars["out_offset"]),
                "out_mult": int(scalars["out_mult"]),
                "out_shift": int(scalars["out_shift"]),
                "activation_min": int(scalars["out_activation_min"]),
                "activation_max": int(scalars["out_activation_max"]),
            }
    else:
        source_path = _find_source_file(generated_test.directory)
        source_text = source_path.read_text(encoding="utf-8")
        try:
            args = _extract_call_args(source_text, cmsis_function, expected_count=_ELEMENTWISE_BINARY_ARG_COUNT)
            scalar_parameters = {
                "input1_offset": int(args[4]),
                "input1_mult": int(args[5]),
                "input1_shift": int(args[6]),
                "input2_offset": int(args[7]),
                "input2_mult": int(args[8]),
                "input2_shift": int(args[9]),
                "left_shift": int(args[10]),
                "output_offset": int(args[13]),
                "out_mult": int(args[14]),
                "out_shift": int(args[15]),
                "activation_min": int(args[16]),
                "activation_max": int(args[17]),
            }
        except UnsupportedGeneratedTestError:
            elementwise_cmsis_function = f"arm_elementwise_squared_difference_{'s16' if activation_dtype == 'S16' else 's8'}"
            args = _extract_call_args(source_text, elementwise_cmsis_function, expected_count=_ELEMENTWISE_SQUARED_DIFFERENCE_ARG_COUNT)
            scalar_parameters = {
                "input1_offset": int(args[2]),
                "input1_mult": int(args[3]),
                "input1_shift": int(args[4]),
                "input2_offset": int(args[5]),
                "input2_mult": int(args[6]),
                "input2_shift": int(args[7]),
                "left_shift": int(args[8]),
                "output_offset": int(args[10]),
                "out_mult": int(args[11]),
                "out_shift": int(args[12]),
                "activation_min": int(args[13]),
                "activation_max": int(args[14]),
            }

    return _write_elementwise_binary_bundle(
        project_root,
        generated_test,
        operator=operator,
        cmsis_function=cmsis_function,
        activation_dtype=activation_dtype,
        output_dims=output_dims,
        input1_shape=input1_shape,
        input2_shape=input2_shape,
        input1_data=input1_data,
        input2_data=input2_data,
        expected_output=expected_output,
        scalar_parameters=scalar_parameters,
        output_root=output_root,
        include_output_n=True,
    )


def _build_fully_connected_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a FullyConnectedFunctions FullyConnected generated test. S8/S16 activations
    with S8 weights use the existing per-channel wrapper kernels; S8 activation with packed
    S4 weights uses arm_fully_connected_s4, which takes one per-tensor multiplier/shift
    pair and no scratch buffer."""
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    weight_dtype = str(descriptor.get("weight_dtype", descriptor.get("resolved_tensor_dtypes", {}).get("weights", "")))
    activation_dtype = str(descriptor.get("activation_dtype", ""))

    if operator != "FullyConnected" or (
        (activation_dtype in ("S8", "S16") and not ((weight_dtype == "S4" and activation_dtype == "S8") or weight_dtype == "S8"))
        or (activation_dtype in ("FP32", "FP16") and weight_dtype != activation_dtype)
        or activation_dtype not in ("S8", "S16", "FP32", "FP16")
    ):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} weight_dtype={weight_dtype!r} "
            f"activation_dtype={activation_dtype!r} is not bridgeable -- hardware benchmark firmware only "
            f"dispatches arm_fully_connected_s4, arm_fully_connected_wrapper_s8, "
            f"arm_fully_connected_wrapper_s16, arm_fully_connected_f32, and arm_fully_connected_f16."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_dims = _extract_dims(header_text, f"{prefix}_input_dims")
    filter_dims = _extract_dims(header_text, f"{prefix}_filter_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    batch = input_dims["n"]
    input_features = filter_dims["n"]
    output_units = filter_dims["c"]
    input_shape = (batch, input_features)
    filter_shape = (output_units, input_features)
    output_shape = (output_dims["n"], output_dims["c"])

    is_float = activation_dtype in ("FP32", "FP16")
    if activation_dtype == "S16":
        activation_numpy_dtype = np.int16
        bias_numpy_dtype = np.int64
        bias_wire_dtype = "S64"
    elif activation_dtype == "S8":
        activation_numpy_dtype = np.int8
        bias_numpy_dtype = np.int32
        bias_wire_dtype = "S32"
    elif activation_dtype == "FP32":
        activation_numpy_dtype = np.float32
        bias_numpy_dtype = np.float32
        bias_wire_dtype = "FP32"
    else:
        activation_numpy_dtype = np.float16
        bias_numpy_dtype = np.float16
        bias_wire_dtype = "FP16"

    if is_float:
        weights_flat = np.array(_extract_float_array(header_text, f"{prefix}_weights"), dtype=activation_numpy_dtype)
        input_flat = np.array(_extract_float_array(header_text, f"{prefix}_input"), dtype=activation_numpy_dtype)
        expected_flat = np.array(_extract_float_array(header_text, f"{prefix}_expected_output"), dtype=activation_numpy_dtype)
    else:
        weights_flat = np.array(_extract_array(header_text, f"{prefix}_weights"), dtype=np.int8)
        input_flat = np.array(_extract_array(header_text, f"{prefix}_input"), dtype=activation_numpy_dtype)
        expected_flat = np.array(_extract_array(header_text, f"{prefix}_expected_output"), dtype=activation_numpy_dtype)

    has_bias = not _extract_null_pointer_decl(header_text, f"{prefix}_biases")
    if has_bias:
        biases_list = _extract_float_array(header_text, f"{prefix}_biases") if is_float else _extract_array(header_text, f"{prefix}_biases")
    else:
        biases_list = []
    biases = np.array(biases_list if has_bias else [0] * output_units, dtype=bias_numpy_dtype)

    multiplier = None
    shift = None
    if not is_float:
        multiplier_scalar = _extract_bare_scalar(header_text, f"{prefix}_multiplier_val")
        if multiplier_scalar is not None:
            shift_scalar = _extract_bare_scalar(header_text, f"{prefix}_shift_val")
            multiplier = np.full((output_units,), multiplier_scalar, dtype=np.int32)
            shift = np.full((output_units,), shift_scalar, dtype=np.int32)
        else:
            multiplier = np.array(_extract_array(header_text, f"{prefix}_multiplier"), dtype=np.int32)
            shift = np.array(_extract_array(header_text, f"{prefix}_shift"), dtype=np.int32)

    input_required = int(np.prod(input_shape))
    filter_required = int(np.prod(filter_shape))
    output_required = int(np.prod(output_shape))
    # The generated test harness's own struct dims always declare input_dims.n=1 (even for
    # descriptors named "batchN") and its `test_case_run()` only ever validates the first
    # `FULLY_CONNECTED_..._OUTPUT_SIZE` (= output_required) elements against
    # `_expected_output` -- the full `_input`/`_expected_output` header arrays retain the
    # complete original (possibly multi-row) tensor for documentation/traceability,
    # but only their leading slice is ever fed to/compared against the real single-invocation
    # kernel call. Slice to match that same ground-truth single-invocation behavior rather
    # than rejecting these descriptors outright.
    expected_weight_bytes = (filter_required + 1) // 2 if weight_dtype == "S4" else filter_required
    if weights_flat.size != expected_weight_bytes or input_flat.size < input_required or expected_flat.size < output_required:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: generated array sizes (input={input_flat.size}, "
            f"weights={weights_flat.size}, expected_output={expected_flat.size}) are smaller than the "
            f"header dims require (input_shape={input_shape}, filter_shape={filter_shape}, "
            f"output_shape={output_shape}, expected_weight_bytes={expected_weight_bytes})."
        )
    input_data = _reshape_generated_prefix(input_flat, input_shape, generated_test=generated_test, tensor_name="input", context=f"input_shape={input_shape}")
    expected_output = _reshape_generated_prefix(expected_flat, output_shape, generated_test=generated_test, tensor_name="expected_output", context=f"output_shape={output_shape}")

    if is_float:
        activation_min = float(_extract_nested_float_scalar(header_text, f"{prefix}_fc_params", "activation", "min"))
        activation_max = float(_extract_nested_float_scalar(header_text, f"{prefix}_fc_params", "activation", "max"))
        input_offset = 0
        filter_offset = 0
        output_offset = 0
    else:
        input_offset = _extract_scalar(header_text, f"{prefix}_fc_params", "input_offset")
        filter_offset = _extract_scalar(header_text, f"{prefix}_fc_params", "filter_offset")
        output_offset = _extract_scalar(header_text, f"{prefix}_fc_params", "output_offset")
        activation_min = _extract_nested_scalar(header_text, f"{prefix}_fc_params", "activation", "min")
        activation_max = _extract_nested_scalar(header_text, f"{prefix}_fc_params", "activation", "max")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "FullyConnectedFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_shape, input_data, False, False),
        (2, "weights", weight_dtype, filter_shape, weights_flat, False, False),
    ]
    next_blob_id = 3
    if has_bias:
        arrays.append((next_blob_id, "bias", bias_wire_dtype, (output_units,), biases, False, False))
        next_blob_id += 1
    if not is_float and multiplier is not None and shift is not None:
        arrays.append((next_blob_id, "multiplier", "S32", multiplier.shape, multiplier, False, False))
        arrays.append((next_blob_id + 1, "shift", "S32", shift.shape, shift, False, False))
        next_blob_id += 2
    arrays.append((next_blob_id, "expected_output", activation_dtype, output_shape, expected_output, False, True))
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    is_packed = descriptor.get("entry") == "arm_fully_connected_per_channel_packed_s8"
    source_max = None
    if is_float or is_packed:
        source_text = _find_source_file(generated_test.directory).read_text(encoding="utf-8")
        source_max = int(_extract_define_int(source_text, f"{prefix.upper()}_BUFFER_SIZE_MAX"))
    if weight_dtype == "S4":
        scratch_bytes = 0
    elif is_float:
        scratch_bytes = source_max
    elif is_packed:
        # Kernel sums, then the packed stream.
        scratch_bytes = _align_up(output_units * 4, 16) + source_max
    else:
        scratch_bytes = output_units * 4
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="FullyConnectedFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_case_kernel_id(
            project_root,
            generated_test,
            family="FullyConnectedFunctions",
            operator="FullyConnected",
            dtype=activation_dtype,
            weight_dtype=weight_dtype,
        ),
        scalar_parameters={
            **(
                {
                    "input_offset": input_offset,
                    "filter_offset": filter_offset,
                    "output_offset": output_offset,
                    "activation_min": activation_min,
                    "activation_max": activation_max,
                }
                if not is_float
                else {
                    "float_activation_min_bits": _quant_scale_to_bits(activation_min),
                    "float_activation_max_bits": _quant_scale_to_bits(activation_max),
                }
            ),
        },
        tensor_dtypes={"input": activation_dtype, "weights": weight_dtype, **({"bias": bias_wire_dtype} if has_bias else {}), "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor["resolved_comparison"]),
        scratch_bytes=scratch_bytes,
        capabilities=[
            "fully_connected_s4"
            if weight_dtype == "S4"
            else (
                "fully_connected_s8"
                if activation_dtype == "S8"
                else ("fully_connected_s16" if activation_dtype == "S16" else ("arm_fully_connected_f32" if activation_dtype == "FP32" else "arm_fully_connected_f16"))
            )
        ],
    )


def _build_batch_matmul_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    """Bridge a BatchMatMul generated test with matching operand/output dtypes.

    Quantized S8/S16 use per-tensor quantization and pre-arranged operands, without
    transmitting adj_x/adj_y. Their firmware output sizing covers one matrix only,
    so reject n/h greater than one in either operand or output before creating a bundle.
    Float F32/F16 retain their full dimensions and transmitted transpose flags.
    """
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    weight_dtype = str(descriptor.get("weight_dtype", descriptor.get("resolved_tensor_dtypes", {}).get("weights", "")))
    activation_dtype = str(descriptor.get("activation_dtype", ""))

    if operator != "BatchMatMul" or (
        (activation_dtype in ("S8", "S16") and weight_dtype != "S8")
        or (activation_dtype in ("FP32", "FP16") and weight_dtype != activation_dtype)
        or activation_dtype not in ("S8", "S16", "FP32", "FP16")
    ):
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: operator={operator!r} weight_dtype={weight_dtype!r} "
            f"activation_dtype={activation_dtype!r} is not bridgeable -- hardware benchmark firmware only "
            f"dispatches arm_batch_matmul_s8/s16 and arm_batch_matmul_f32/f16."
        )

    header_path = _find_header_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    prefix = generated_test.name

    input_lhs_dims = _extract_dims(header_text, f"{prefix}_input_lhs_dims")
    input_rhs_dims = _extract_dims(header_text, f"{prefix}_input_rhs_dims")
    output_dims = _extract_dims(header_text, f"{prefix}_output_dims")
    if activation_dtype in ("S8", "S16"):
        for role, dims in (("input_lhs", input_lhs_dims), ("input_rhs", input_rhs_dims), ("output", output_dims)):
            if dims["n"] > 1 or dims["h"] > 1:
                raise UnsupportedGeneratedTestError(
                    f"{generated_test.name}: quantized BatchMatMul {role} batch dimensions "
                    f"n={dims['n']}, h={dims['h']} are not yet supported by the hardware bridge."
                )
    input_lhs_shape = tuple(input_lhs_dims[k] for k in ("n", "h", "w", "c"))
    input_rhs_shape = tuple(input_rhs_dims[k] for k in ("n", "h", "w", "c"))
    output_shape = tuple(output_dims[k] for k in ("n", "h", "w", "c"))

    if activation_dtype == "S16":
        activation_numpy_dtype = np.int16
    elif activation_dtype == "S8":
        activation_numpy_dtype = np.int8
    else:
        activation_numpy_dtype = np.float16 if activation_dtype == "FP16" else np.float32

    input_lhs = _reshape_generated_prefix(
        np.array(_extract_typed_array(header_text, f"{prefix}_input_lhs", activation_dtype), dtype=activation_numpy_dtype),
        input_lhs_shape,
        generated_test=generated_test,
        tensor_name="input_lhs",
        context=f"input_lhs_shape={input_lhs_shape}",
    )
    input_rhs = _reshape_generated_prefix(
        np.array(_extract_typed_array(header_text, f"{prefix}_input_rhs", activation_dtype), dtype=activation_numpy_dtype),
        input_rhs_shape,
        generated_test=generated_test,
        tensor_name="input_rhs",
        context=f"input_rhs_shape={input_rhs_shape}",
    )
    expected_output = _reshape_generated_prefix(
        np.array(_extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype), dtype=activation_numpy_dtype),
        output_shape,
        generated_test=generated_test,
        tensor_name="expected_output",
        context=f"output_shape={output_shape}",
    )

    adj_x = _extract_bool_scalar(header_text, f"{prefix}_bmm_params", "adj_x")
    adj_y = _extract_bool_scalar(header_text, f"{prefix}_bmm_params", "adj_y")
    if activation_dtype in ("FP32", "FP16"):
        # Float kernels' activation.min/max are real floats (e.g. -1.0e+30f), not the
        # int32 quantized clamps every S8/S16 adapter's activation.min/max uses --
        # _extract_nested_scalar's integer regex silently truncates "-1.0e+30f" to -1,
        # producing a bogus [-1, 1] clamp instead of the intended no-op [-1e30, 1e30].
        activation_min = _extract_nested_float_scalar(header_text, f"{prefix}_bmm_params", "activation", "min")
        activation_max = _extract_nested_float_scalar(header_text, f"{prefix}_bmm_params", "activation", "max")
    else:
        activation_min = _extract_nested_scalar(header_text, f"{prefix}_bmm_params", "activation", "min")
        activation_max = _extract_nested_scalar(header_text, f"{prefix}_bmm_params", "activation", "max")
    multiplier = shift = None
    input_offset = filter_offset = output_offset = 0
    if activation_dtype in ("S8", "S16"):
        input_offset = _extract_scalar(header_text, f"{prefix}_bmm_params", "input_offset")
        filter_offset = _extract_scalar(header_text, f"{prefix}_bmm_params", "filter_offset")
        output_offset = _extract_scalar(header_text, f"{prefix}_bmm_params", "output_offset")
        multiplier = _extract_scalar(header_text, f"{prefix}_quant_params", "multiplier")
        shift = _extract_scalar(header_text, f"{prefix}_quant_params", "shift")

    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, "FullyConnectedFunctions", case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    arrays = [
        (1, "input_0", activation_dtype, input_lhs_shape, input_lhs, False, False),
        (2, "input_1", activation_dtype, input_rhs_shape, input_rhs, False, False),
        (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
    ]
    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=operator,
        family="FullyConnectedFunctions",
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family="FullyConnectedFunctions", operator="BatchMatMul", dtype=activation_dtype, weight_dtype=(activation_dtype if activation_dtype in ("FP32", "FP16") else None)),
        scalar_parameters={
            **({
                "input_offset": input_offset,
                "filter_offset": filter_offset,
                "output_offset": output_offset,
                "activation_min": activation_min,
                "activation_max": activation_max,
                "out_mult": multiplier,
                "out_shift": shift,
            } if activation_dtype in ("S8", "S16") else {
                "float_activation_min_bits": _quant_scale_to_bits(activation_min),
                "float_activation_max_bits": _quant_scale_to_bits(activation_max),
                "adj_x": int(bool(adj_x)),
                "adj_y": int(bool(adj_y)),
            }),
            **({"output_n": output_dims["n"]} if output_dims["n"] != 1 else {}),
            **({"output_h": output_dims["h"]} if output_dims["h"] != 1 else {}),
            "output_w": output_dims["w"],
            "output_c": output_dims["c"],
        },
        tensor_dtypes={"input_lhs": activation_dtype, "input_rhs": activation_dtype, "output": activation_dtype},
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": activation_dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=dict(descriptor["resolved_comparison"]),
        scratch_bytes=input_rhs_dims["w"] * 4
                if activation_dtype == "S8"
                else (
                    int(_extract_define_int(_find_source_file(generated_test.directory).read_text(encoding="utf-8"), f"{prefix.upper()}_BUFFER_SIZE_MAX"))
                    if activation_dtype in ("FP32", "FP16")
                    else 0
                ),
        capabilities=[
            "batch_matmul_s8"
            if activation_dtype == "S8"
            else (
                "batch_matmul_s16"
                if activation_dtype == "S16"
                else ("batch_matmul_f32" if activation_dtype == "FP32" else "batch_matmul_f16")
            )
        ],
    )


def _build_data_movement_bundle(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    lookup_dtype: str,
    cmsis_function: str,
    arrays: list[tuple[int, str, str, tuple[int, ...], np.ndarray, bool, bool]],
    tensor_dtypes: dict[str, str],
    comparison: dict[str, int | float | str],
    scalar_parameters: dict[str, int],
    scratch_bytes: int = 0,
    output_root: Path | None = None,
    weight_dtype: str | None = None,
) -> CaseBundle:
    case_id = f"{generated_test.name}_hw_generated"
    bundle_root = output_root if output_root is not None else project_root
    case_root = _case_root(bundle_root, generated_test.family, case_id, suite=generated_test.suite, target=generated_test.target)
    blobs_dir = case_root / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    blobs = _write_generated_blobs(blobs_dir, arrays)

    descriptor_path = generated_test.directory / "descriptor.yaml"
    descriptor_text = descriptor_path.read_text(encoding="utf-8")
    manifest_header = _generated_manifest_header(
        project_root, generated_test, case_id, descriptor_path, descriptor_text
    )
    return _finish_generated_bundle(
        case_root, blobs, manifest_header,
        operator=str(generated_test.descriptor.get("operator", "")),
        family=generated_test.family,
        target_cpu=generated_test.cpu,
        kernel_id=_kernel_id(project_root, family=generated_test.family, operator=str(generated_test.descriptor.get("operator", "")), dtype=lookup_dtype, weight_dtype=weight_dtype),
        scalar_parameters=scalar_parameters,
        tensor_dtypes=tensor_dtypes,
        blob_roles=[_manifest_blob_entry(blob) for blob in blobs],
        expected_output={"dtype": blobs[-1].dtype, "byte_length": blobs[-1].byte_length, "blob_id": blobs[-1].blob_id},
        comparison=comparison,
        scratch_bytes=int(scratch_bytes),
        capabilities=[cmsis_function],
    )


def _build_data_movement_case(
    project_root: Path,
    generated_test: GeneratedTestCase,
    *,
    output_root: Path | None = None,
) -> CaseBundle:
    descriptor = generated_test.descriptor
    operator = str(descriptor.get("operator", ""))
    activation_dtype = str(descriptor.get("activation_dtype", descriptor.get("resolved_tensor_dtypes", {}).get("input", "S8")))
    if activation_dtype not in {"S8", "S16", "S32", "FP32", "FP16"}:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: activation_dtype={activation_dtype!r} is not bridgeable -- phase 3e only dispatches "
            "the int and FP32/FP16 generated-test variants."
        )
    if activation_dtype in {"FP32", "FP16"} and operator == "Split" and activation_dtype != "FP16":
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: firmware has no arm_split_f32 dispatch yet; only FP16 Split is bridgeable."
        )

    header_path = _find_header_file(generated_test.directory)
    source_path = _find_source_file(generated_test.directory)
    header_text = header_path.read_text(encoding="utf-8")
    source_text = source_path.read_text(encoding="utf-8")
    prefix = generated_test.name
    expected_status = str(descriptor.get("expected_status", "ARM_CMSIS_NN_SUCCESS"))
    expects_status = expected_status != "ARM_CMSIS_NN_SUCCESS"
    try:
        comparison = _comparison_from_generated_source(source_text)
    except UnsupportedGeneratedTestError as exc:
        source_expected_status = _extract_expected_status_from_source(source_text)
        if expects_status or (source_expected_status is not None and source_expected_status != "ARM_CMSIS_NN_SUCCESS"):
            if source_expected_status is not None and source_expected_status != expected_status:
                raise UnsupportedGeneratedTestError(
                    f"{generated_test.name}: descriptor/source expected_status mismatch "
                    f"({expected_status} vs {source_expected_status})."
                ) from exc
            comparison = _status_comparison(expected_status)
        else:
            raise
    else:
        if expects_status:
            comparison = _status_comparison(expected_status)
    source_expected_status = _extract_expected_status_from_source(source_text)
    if source_expected_status is not None and source_expected_status != expected_status:
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: descriptor/source expected_status mismatch "
            f"({expected_status} vs {source_expected_status})."
        )
    cmsis_function = _extract_first_cmsis_function_name(source_text)
    arrays: list[tuple[int, str, str, tuple[int, ...], np.ndarray, bool, bool]] = []
    tensor_dtypes: dict[str, str] = {}
    scalar_parameters: dict[str, int] = {}
    meta: list[int] | None = None
    scratch_bytes = 0

    def add_output_scalars(shape: tuple[int, ...]) -> None:
        n, h, w, c = _shape_to_padded_nhwc(shape)
        scalar_parameters.update({"output_n": n, "output_h": h, "output_w": w, "output_c": c})

    def add_meta(values: list[int]) -> None:
        nonlocal meta
        meta = [int(v) for v in values]

    def status_placeholder_output(dtype: str) -> np.ndarray:
        return np.array([], dtype={"S8": np.int8, "S16": np.int16, "S32": np.int32, "S64": np.int64, "BOOL": np.bool_}[dtype])

    if operator in {"Reshape", "Squeeze"}:
        if operator == "Reshape" and activation_dtype in {"FP32", "FP16"}:
            input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"))
            output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"))
            input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
            expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
            arrays.extend([
                (1, "input_0", activation_dtype, input_shape, input_data, False, False),
                (2, "expected_output", activation_dtype, output_shape, expected_output, False, True),
            ])
            tensor_dtypes = {"input": activation_dtype, "output": activation_dtype}
            add_output_scalars(output_shape)
            return _build_data_movement_bundle(
                project_root,
                generated_test,
                lookup_dtype=activation_dtype,
                cmsis_function=cmsis_function,
                arrays=arrays,
                tensor_dtypes=tensor_dtypes,
                comparison=comparison,
                scalar_parameters=scalar_parameters,
                scratch_bytes=0,
                output_root=output_root,
            )
        input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"))
        output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"))
        input_data = _extract_typed_array(header_text, f"{prefix}_input", "S8").reshape(input_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", "S8").reshape(output_shape)
        arrays.extend([
            (1, "input_0", "S8", input_shape, input_data, False, False),
            (2, "expected_output", "S8", output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": "S8", "output": "S8"}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(
            project_root,
            generated_test,
            lookup_dtype="S8",
            cmsis_function="arm_reshape_s8",
            arrays=arrays,
            tensor_dtypes=tensor_dtypes,
            comparison=comparison,
            scalar_parameters=scalar_parameters,
            scratch_bytes=0,
            output_root=output_root,
        )

    if operator == "Transpose":
        params_struct = f"{prefix}_transpose_params"
        rank = _extract_scalar(header_text, params_struct, "num_dims")
        input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"), rank=rank)
        output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"), rank=rank)
        # float Transpose headers name the raw permutation array `_perm`, not `_permutations`
        # like the int variants -- the params struct itself is still `.num_dims`/`.perm`.
        permutations = _extract_array(header_text, f"{prefix}_perm" if activation_dtype in {"FP32", "FP16"} else f"{prefix}_permutations")
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = (
            status_placeholder_output(activation_dtype)
            if expects_status
            else _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        )
        add_meta([rank, *permutations])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, (0,) if expects_status else output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "Pad":
        input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"))
        output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"))
        pre_pad = _extract_dims(header_text, f"{prefix}_pre_pad")
        post_pad = _extract_dims(header_text, f"{prefix}_post_pad")
        call_args = _extract_call_args(source_text, cmsis_function, expected_count=6)
        if activation_dtype in {"FP32", "FP16"}:
            # pad_value is a real float literal (e.g. "0.25f") for the float entrypoints,
            # unlike the int8/int16 versions where it's a plain integer -- bit-cast it
            # through int32 the same way scalar float params travel the wire elsewhere.
            pad_value = _quant_scale_to_bits(float(call_args[2].rstrip("fF")))
        else:
            pad_value = int(call_args[2])
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([pad_value, pre_pad["n"], pre_pad["h"], pre_pad["w"], pre_pad["c"], post_pad["n"], post_pad["h"], post_pad["w"], post_pad["c"]])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "MirrorPad":
        input_shape = tuple(_extract_array(header_text, f"{prefix}_input_shape"))
        output_shape = tuple(_extract_array(header_text, f"{prefix}_output_shape"))
        pad_before = _extract_array(header_text, f"{prefix}_pad_before")
        rank = _extract_scalar(header_text, f"{prefix}_params", "rank")
        mode = _extract_scalar(header_text, f"{prefix}_params", "mode")
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([rank, mode, *pad_before])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "Concatenation":
        if activation_dtype in {"FP32", "FP16"} and not cmsis_function.endswith(("_w", "_x", "_y", "_z")):
            # Firmware dispatches per-axis float entry points only.
            raise UnsupportedGeneratedTestError(
                f"{generated_test.name}: firmware has no {cmsis_function} dispatch yet (float any-rank concatenation)."
            )
        output_shape = tuple(_extract_array(header_text, f"{prefix}_output_shape"))
        input_x = _extract_array(header_text, f"{prefix}_input_x")
        input_y = _extract_array(header_text, f"{prefix}_input_y")
        input_z = _extract_array(header_text, f"{prefix}_input_z")
        input_w = _extract_array(header_text, f"{prefix}_input_w")
        input_shapes = [(int(input_w[i]), int(input_y[i]), int(input_x[i]), int(input_z[i])) for i in range(len(input_x))]
        if len(input_shapes) > 3:
            raise UnsupportedGeneratedTestError(f"{generated_test.name}: only up to 3 Concatenation inputs are bridgeable today.")
        input_arrays = [
            _extract_typed_array(header_text, f"{prefix}_input{i+1}", activation_dtype).reshape(input_shapes[i])
            for i in range(len(input_shapes))
        ]
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        style_code = 0
        axis = 0
        if cmsis_function.endswith("_x"):
            style_code = 1
            axis = 2
        elif cmsis_function.endswith("_y"):
            style_code = 2
            axis = 1
        elif cmsis_function.endswith("_z"):
            style_code = 3
            axis = 3
        elif cmsis_function.endswith("_w"):
            style_code = 4
            axis = 0
        else:
            axis = int(_extract_call_args(source_text, cmsis_function, expected_count=7)[3])
        add_meta([style_code, len(output_shape), axis, len(input_shapes)])
        for i, (shape, arr) in enumerate(zip(input_shapes, input_arrays), start=1):
            arrays.append((i, f"input_{i-1}", activation_dtype, shape, arr, False, False))
        meta_blob_id = len(input_shapes) + 1
        expected_blob_id = len(input_shapes) + 2
        arrays.extend([
            (meta_blob_id, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (expected_blob_id, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {**{f"input_{i}": activation_dtype for i in range(len(input_shapes))}, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "Split":
        input_shape = tuple(_extract_array(header_text, f"{prefix}_input_shape"))
        split_dims = _extract_array(header_text, f"{prefix}_split_dims")
        call_args = _extract_call_args(source_text, cmsis_function, expected_count=7)
        axis = int(call_args[3])
        if not expects_status and not (len(input_shape) <= 4 and len(split_dims) <= 4 and min(split_dims) > 0):
            # Mirror the SPLIT adapters' limits.
            raise UnsupportedGeneratedTestError(
                f"{generated_test.name}: SPLIT firmware takes rank <= 4, <= 4 nonempty splits "
                f"(got rank {len(input_shape)}, splits {list(split_dims)})."
            )
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_parts: list[np.ndarray] = []
        output_index = 0
        while True:
            next_part = _extract_array_if_present(header_text, f"{prefix}_out_{output_index}_expected_output", activation_dtype)
            if next_part is None:
                break
            expected_parts.append(next_part.reshape((-1,)))
            output_index += 1
        if not expected_parts:
            raise UnsupportedGeneratedTestError(f"{generated_test.name}: no split expected outputs were found in the generated header.")
        expected_output = np.concatenate(expected_parts, axis=0)
        add_meta([len(input_shape), axis, len(split_dims), *split_dims])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, (expected_output.size,), expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator in {"BatchToSpaceND", "SpaceToBatchND"}:
        input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"))
        output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"))
        tile_name = f"{prefix}_block_shape"
        block_h = _extract_scalar(header_text, tile_name, "h")
        block_w = _extract_scalar(header_text, tile_name, "w")
        dims_name = f"{prefix}_{'crop_dims' if operator == 'BatchToSpaceND' else 'pad_dims'}"
        extra_dims = _extract_dims(header_text, dims_name)
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        meta_values = [block_h, block_w, extra_dims["n"], extra_dims["h"], extra_dims["w"], extra_dims["c"]]
        if operator == "SpaceToBatchND":
            call_args = _extract_call_args(source_text, cmsis_function, expected_count=7)
            meta_values.append(int(call_args[6]))
        add_meta(meta_values)
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        if operator == "SpaceToBatchND" and len(meta_values) >= 7:
            scalar_parameters["output_offset"] = meta_values[6]
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator in {"SpaceToDepth", "DepthToSpace"}:
        input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"))
        output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"))
        block_size = _extract_bare_scalar(header_text, f"{prefix}_block_size")
        if block_size is None:
            raise UnsupportedGeneratedTestError(f"{generated_test.name}: missing `{prefix}_block_size` scalar in generated header.")
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([block_size])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (1,), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "ResizeNearestNeighbor":
        input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"))
        output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"))
        params_struct = f"{prefix}_params"
        align_corners = _extract_scalar(source_text, params_struct, "align_corners")
        half_pixel_centers = _extract_scalar(source_text, params_struct, "half_pixel_centers")
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([align_corners, half_pixel_centers])
        scratch_bytes = int((output_shape[1] + output_shape[2]) * 4)
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (2,), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, scratch_bytes=scratch_bytes, output_root=output_root)

    if operator == "Tile":
        input_shape = tuple(_extract_array(header_text, f"{prefix}_input_shape"))
        multiples = _extract_array(header_text, f"{prefix}_multiples")
        rank = _extract_scalar(header_text, f"{prefix}_params", "rank")
        output_shape = tuple(int(a) * int(b) for a, b in zip(input_shape, multiples))
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([rank, *multiples])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "Gather":
        params_struct = f"{prefix}_params"
        input_rank = _extract_scalar(source_text, params_struct, "input_rank")
        coords_rank = _extract_scalar(source_text, params_struct, "coords_rank")
        axis = _extract_scalar(source_text, params_struct, "axis")
        batch_dims = _extract_scalar(source_text, params_struct, "batch_dims")
        input_shape = tuple(_extract_array(header_text, f"{prefix}_input_shape"))
        indices_shape = tuple(_extract_array(header_text, f"{prefix}_indices_shape"))
        output_shape = tuple(_extract_array(header_text, f"{prefix}_output_shape"))
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        indices_data = _extract_typed_array(header_text, f"{prefix}_indices", "S32").reshape(indices_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([axis, batch_dims, input_rank, coords_rank])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "input_1", "S32", indices_shape, indices_data, False, False),
            (3, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (4, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "indices": "S32", "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "GatherND":
        params_struct = f"{prefix}_params"
        params_rank = _extract_scalar(source_text, params_struct, "params_rank")
        indices_rank = _extract_scalar(source_text, params_struct, "indices_rank")
        batch_dims = _extract_scalar(source_text, params_struct, "batch_dims")
        params_shape = tuple(_extract_array(header_text, f"{prefix}_params_shape"))
        indices_shape = tuple(_extract_array(header_text, f"{prefix}_indices_shape"))
        output_shape = tuple(_extract_array(header_text, f"{prefix}_output_shape"))
        params_data = _extract_typed_array(header_text, f"{prefix}_params_data", activation_dtype).reshape(params_shape)
        indices_data = _extract_typed_array(header_text, f"{prefix}_indices", "S32").reshape(indices_shape)
        expected_output = (
            status_placeholder_output(activation_dtype)
            if expects_status
            else _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        )
        add_meta([params_rank, indices_rank, batch_dims])
        arrays.extend([
            (1, "input_0", activation_dtype, params_shape, params_data, False, False),
            (2, "input_1", "S32", indices_shape, indices_data, False, False),
            (3, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (4, "expected_output", activation_dtype, (0,) if expects_status else output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"params": activation_dtype, "indices": "S32", "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "Where":
        rank = _extract_scalar(header_text, f"{prefix}_params", "rank")
        condition_shape = tuple(_extract_array(header_text, f"{prefix}_shape"))
        condition_data = _extract_typed_array(header_text, f"{prefix}_condition", activation_dtype).reshape(condition_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", "S64").reshape((-1,))
        add_meta([rank])
        arrays.extend([
            (1, "input_0", activation_dtype, condition_shape, condition_data, False, False),
            (2, "meta_0", "S32", (1,), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", "S64", (expected_output.size,), expected_output, False, True),
        ])
        tensor_dtypes = {"condition": activation_dtype, "meta": "S32", "output": "S64"}
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "SelectV2":
        rank = _extract_scalar(header_text, f"{prefix}_params", "rank")
        output_shape = tuple(_extract_array(header_text, f"{prefix}_output_shape"))
        cond_strides = _extract_array(header_text, f"{prefix}_cond_strides")
        x_strides = _extract_array(header_text, f"{prefix}_x_strides")
        y_strides = _extract_array(header_text, f"{prefix}_y_strides")
        cond_shape = tuple(1 if cond_strides[i] == 0 else output_shape[i] for i in range(rank))
        x_shape = tuple(1 if x_strides[i] == 0 else output_shape[i] for i in range(rank))
        y_shape = tuple(1 if y_strides[i] == 0 else output_shape[i] for i in range(rank))
        condition = _extract_typed_array(header_text, f"{prefix}_condition", "BOOL").reshape(cond_shape)
        x_data = _extract_typed_array(header_text, f"{prefix}_x", activation_dtype).reshape(x_shape)
        y_data = _extract_typed_array(header_text, f"{prefix}_y", activation_dtype).reshape(y_shape)
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([rank])
        arrays.extend([
            (1, "input_0", "BOOL", cond_shape, condition, False, False),
            (2, "input_1", activation_dtype, x_shape, x_data, False, False),
            (3, "input_2", activation_dtype, y_shape, y_data, False, False),
            (4, "meta_0", "S32", (1,), np.array(meta, dtype=np.int32), False, False),
            (5, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"condition": "BOOL", "x": activation_dtype, "y": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "ReverseSequence":
        rank = _extract_scalar(header_text, f"{prefix}_params", "rank")
        seq_dim = _extract_scalar(header_text, f"{prefix}_params", "seq_dim")
        batch_dim = _extract_scalar(header_text, f"{prefix}_params", "batch_dim")
        input_shape = tuple(_extract_array(header_text, f"{prefix}_shape"))
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        seq_lengths = _extract_typed_array(header_text, f"{prefix}_seq_lengths", "S32")
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(input_shape)
        add_meta([rank, seq_dim, batch_dim])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "input_1", "S32", (seq_lengths.size,), seq_lengths, False, False),
            (3, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (4, "expected_output", activation_dtype, input_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "seq_lengths": "S32", "meta": "S32", "output": activation_dtype}
        add_output_scalars(input_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "ScatterNd":
        params_struct = f"{prefix}_params"
        num_updates = _extract_scalar(header_text, params_struct, "num_updates")
        index_depth = _extract_scalar(header_text, params_struct, "index_depth")
        slice_size = _extract_scalar(header_text, params_struct, "slice_size")
        output_size = _extract_scalar(header_text, params_struct, "output_size")
        output_strides = _extract_array(header_text, f"{prefix}_output_strides")
        indices_data = _extract_typed_array(header_text, f"{prefix}_indices", "S32").reshape((num_updates, index_depth))
        updates_data = _extract_typed_array(header_text, f"{prefix}_updates", activation_dtype).reshape((num_updates, slice_size))
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape((output_size,))
        add_meta([num_updates, index_depth, slice_size, output_size, *output_strides])
        arrays.extend([
            (1, "input_0", "S32", (num_updates, index_depth), indices_data, False, False),
            (2, "input_1", activation_dtype, (num_updates, slice_size), updates_data, False, False),
            (3, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (4, "expected_output", activation_dtype, (output_size,), expected_output, False, True),
        ])
        tensor_dtypes = {"indices": "S32", "updates": activation_dtype, "meta": "S32", "output": activation_dtype}
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "BroadcastTo":
        rank = _extract_scalar(header_text, f"{prefix}_params", "rank")
        input_shape = tuple(_extract_array(header_text, f"{prefix}_input_shape"))
        output_shape = tuple(_extract_array(header_text, f"{prefix}_output_shape"))
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        expected_output = (
            status_placeholder_output(activation_dtype)
            if expects_status
            else _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        )
        arg_error_case = str(descriptor.get("hint", {}).get("extras", {}).get("arg_error_case", ""))
        if arg_error_case == "input":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_INPUT0_BIT
        elif arg_error_case == "params":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_PARAMS_BIT
        elif arg_error_case == "output":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_OUTPUT_BIT
        add_meta([rank])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (1,), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, (0,) if expects_status else output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "DynamicUpdateSlice":
        rank = _extract_scalar(header_text, f"{prefix}_params", "rank")
        operand_shape = tuple(_extract_array(header_text, f"{prefix}_operand_shape"))
        update_shape = tuple(_extract_array(header_text, f"{prefix}_update_shape"))
        start_indices = _extract_typed_array(header_text, f"{prefix}_start_indices", "S32")
        operand = _extract_typed_array(header_text, f"{prefix}_operand", activation_dtype).reshape(operand_shape)
        update = _extract_typed_array(header_text, f"{prefix}_update", activation_dtype).reshape(update_shape)
        expected_output = (
            status_placeholder_output(activation_dtype)
            if expects_status
            else _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(operand_shape)
        )
        arg_error_case = str(descriptor.get("hint", {}).get("extras", {}).get("arg_error_case", ""))
        if arg_error_case == "operand":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_INPUT0_BIT
        elif arg_error_case == "update":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_INPUT1_BIT
        elif arg_error_case == "start_indices":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_INPUT2_BIT
        elif arg_error_case == "params":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_PARAMS_BIT
        elif arg_error_case == "output":
            scalar_parameters["null_arg_mask"] = _NULL_ARG_OUTPUT_BIT
        add_meta([rank])
        arrays.extend([
            (1, "input_0", activation_dtype, operand_shape, operand, False, False),
            (2, "input_1", activation_dtype, update_shape, update, False, False),
            (3, "input_2", "S32", (start_indices.size,), start_indices, False, False),
            (4, "meta_0", "S32", (1,), np.array(meta, dtype=np.int32), False, False),
            (5, "expected_output", activation_dtype, (0,) if expects_status else operand_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"operand": activation_dtype, "update": activation_dtype, "start_indices": "S32", "meta": "S32", "output": activation_dtype}
        add_output_scalars(operand_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    if operator == "StridedSlice":
        input_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_input_dims"))
        output_shape = _dims_dict_to_shape(_extract_dims(header_text, f"{prefix}_output_dims"))
        begin_dims = _extract_dims(header_text, f"{prefix}_begin_dims")
        stride_dims = _extract_dims(header_text, f"{prefix}_stride_dims")
        input_data = _extract_typed_array(header_text, f"{prefix}_input", activation_dtype).reshape(input_shape)
        if _shape_product(output_shape) > 0 and re.search(rf"\b{re.escape(prefix)}_expected_output\b\s*\[\]\s*=\s*\{{\s*\}}", header_text, re.DOTALL):
            raise UnsupportedGeneratedTestError(
                f"{generated_test.name}: generated header declares a non-empty output shape {output_shape} but an empty "
                "expected_output array, so the standalone artifact is internally inconsistent and cannot be bridged safely."
            )
        expected_output = _extract_typed_array(header_text, f"{prefix}_expected_output", activation_dtype).reshape(output_shape)
        add_meta([begin_dims["n"], begin_dims["h"], begin_dims["w"], begin_dims["c"], stride_dims["n"], stride_dims["h"], stride_dims["w"], stride_dims["c"]])
        arrays.extend([
            (1, "input_0", activation_dtype, input_shape, input_data, False, False),
            (2, "meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
            (3, "expected_output", activation_dtype, output_shape, expected_output, False, True),
        ])
        tensor_dtypes = {"input": activation_dtype, "meta": "S32", "output": activation_dtype}
        add_output_scalars(output_shape)
        return _build_data_movement_bundle(project_root, generated_test, lookup_dtype=activation_dtype, cmsis_function=cmsis_function, arrays=arrays, tensor_dtypes=tensor_dtypes, comparison=comparison, scalar_parameters=scalar_parameters, output_root=output_root)

    raise UnsupportedGeneratedTestError(f"{generated_test.name}: unsupported phase 3e operator {operator!r}.")


def _require_s8_activation(generated_test: GeneratedTestCase, kernels: str) -> None:
    dtype = str(generated_test.descriptor.get("activation_dtype", ""))
    if dtype != "S8":
        raise UnsupportedGeneratedTestError(
            f"{generated_test.name}: activation_dtype={dtype!r} has no hardware adapter; firmware runs {kernels} only."
        )


_SVDF_META = ("INPUT_MULTIPLIER", "INPUT_SHIFT", "OUTPUT_MULTIPLIER", "OUTPUT_SHIFT", "INPUT_ACTIVATION_MIN", "INPUT_ACTIVATION_MAX")


def _build_svdf_case(project_root: Path, generated_test: GeneratedTestCase, *, output_root: Path | None = None) -> CaseBundle:
    """Bridge an S8 SVDF case with an S8 or S16 state.

    The kernel rewrites the state blob in place, so only the first call (the
    correctness run) matches the golden; timed calls reuse the shifted state,
    which leaves the kernel's work unchanged.
    """
    _require_s8_activation(generated_test, "arm_svdf_s8 and arm_svdf_state_s16_s8")
    header = _find_header_file(generated_test.directory).read_text(encoding="utf-8")
    prefix = generated_test.name
    macro = prefix.upper() + "_"
    state_s16 = re.search(rf"\bint16_t\s+{re.escape(prefix)}_state_init\b", header) is not None
    state_dtype = "S16" if state_s16 else "S8"
    dims = {key: _extract_dims(header, f"{prefix}_{key}_dims") for key in ("input", "state", "weights_feature", "weights_time", "output")}
    # Header says n=1; the array holds every filter.
    dims["weights_time"]["n"] = dims["weights_feature"]["n"]

    def tensor(name: str, dtype: str, dims_key: str) -> tuple[tuple[int, ...], np.ndarray]:
        shape = _dims_dict_to_shape(dims[dims_key])
        flat = _extract_typed_array(header, f"{prefix}_{name}", dtype)
        if flat.size != _shape_product(shape):
            raise UnsupportedGeneratedTestError(f"{generated_test.name}: {name} has {flat.size} values, dims {shape}.")
        return shape, flat.reshape(shape)

    input_shape, input_data = tensor("input_data", "S8", "input")
    state_shape, state_data = tensor("state_init", state_dtype, "state")
    feature_shape, feature_data = tensor("weights_feature", "S8", "weights_feature")
    time_shape, time_data = tensor("weights_time", state_dtype, "weights_time")
    output_shape, expected = tensor("output_ref", "S8", "output")
    bias = _extract_array_if_present(header, f"{prefix}_bias", "S32")
    meta = [_extract_define_int(header, macro + "RANK")] + [_extract_define_int(header, macro + key) for key in _SVDF_META]
    arrays = [
        ("input_0", "S8", input_shape, input_data, False, False),
        ("input_1", state_dtype, state_shape, state_data, True, False),
        ("input_2", state_dtype, time_shape, time_data, False, False),
        ("weights", "S8", feature_shape, feature_data, False, False),
        *([("bias", "S32", (bias.size,), bias, False, False)] if bias is not None else []),
        ("meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
        ("expected_output", "S8", output_shape, expected, False, True),
    ]
    # Input and output ctx, then kernel sums.
    ctx_bytes = _align_up(dims["input"]["n"] * dims["weights_feature"]["n"] * 4, 16)
    return _build_data_movement_bundle(
        project_root, generated_test,
        lookup_dtype="S8",
        weight_dtype=state_dtype if state_s16 else None,
        cmsis_function="arm_svdf_state_s16_s8" if state_s16 else "arm_svdf_s8",
        arrays=[(blob_id, *entry) for blob_id, entry in enumerate(arrays, start=1)],
        tensor_dtypes={entry[0]: entry[1] for entry in arrays},
        comparison=dict(generated_test.descriptor["resolved_comparison"]),
        output_root=output_root,
        scalar_parameters={
            "input_offset": _extract_define_int(header, macro + "INPUT_OFFSET"),
            "output_offset": _extract_define_int(header, macro + "OUTPUT_OFFSET"),
            "activation_min": _extract_define_int(header, macro + "OUTPUT_ACTIVATION_MIN"),
            "activation_max": _extract_define_int(header, macro + "OUTPUT_ACTIVATION_MAX"),
        },
        scratch_bytes=2 * ctx_bytes + dims["weights_feature"]["n"] * 4,
    )


_LSTM_GATES = ("INPUT", "FORGET", "CELL", "OUTPUT")
_LSTM_PARAMS = (
    "TIME_MAJOR", "BATCH_SIZE", "TIME_STEPS", "INPUT_SIZE", "HIDDEN_SIZE", "INPUT_ZERO_POINT",
    "FORGET_TO_CELL_MULTIPLIER", "FORGET_TO_CELL_SHIFT", "INPUT_TO_CELL_MULTIPLIER", "INPUT_TO_CELL_SHIFT",
    "CELL_CLIP", "CELL_SCALE_POWER", "OUTPUT_MULTIPLIER", "OUTPUT_SHIFT", "OUTPUT_ZERO_POINT",
)


def _build_lstm_case(project_root: Path, generated_test: GeneratedTestCase, *, output_root: Path | None = None) -> CaseBundle:
    """Bridge an S8 unidirectional LSTM case.

    meta_0 carries `_LSTM_PARAMS`, then each gate's input and hidden
    multiplier/shift in `_LSTM_GATES` order. The weights blob packs the four
    input matrices, then the four hidden ones; the bias blob packs four biases.
    """
    _require_s8_activation(generated_test, "arm_lstm_unidirectional_s8")
    header = _find_header_file(generated_test.directory).read_text(encoding="utf-8")
    # Drawn cases use their name.
    dataset = str(generated_test.descriptor.get("dataset") or generated_test.descriptor.get("name", ""))
    macro = dataset.upper() + "_"

    def array(name: str, dtype: str) -> np.ndarray:
        return _extract_typed_array(header, f"{dataset.lower()}_{name}", dtype)

    meta = [_extract_define_int(header, macro + key) for key in _LSTM_PARAMS]
    for gate in _LSTM_GATES:
        for source in ("INPUT", "HIDDEN"):
            meta += [_extract_define_int(header, f"{macro}{gate}_GATE_{source}_{kind}") for kind in ("MULTIPLIER", "SHIFT")]
    batch, steps, input_size, hidden = meta[1:5]
    weights = np.concatenate(
        [array(f"{gate.lower()}_gate_input_weights", "S8") for gate in _LSTM_GATES]
        + [array(f"{gate.lower()}_gate_hidden_weights", "S8") for gate in _LSTM_GATES]
    )
    bias = np.concatenate([array(f"{gate.lower()}_gate_bias", "S32") for gate in _LSTM_GATES])
    input_data = array("input_tensor", "S8")
    expected = array("output", "S8")
    # Stateful cases carry a start state.
    hidden_state = _extract_array_if_present(header, f"{dataset.lower()}_hidden_state", "S8")
    cell_state = _extract_array_if_present(header, f"{dataset.lower()}_cell_state", "S16")
    sizes = {"input": batch * steps * input_size, "weights": 4 * hidden * (input_size + hidden), "bias": 4 * hidden, "output": batch * steps * hidden}
    actual = {"input": input_data.size, "weights": weights.size, "bias": bias.size, "output": expected.size}
    if hidden_state is not None or cell_state is not None:
        sizes.update(hidden=batch * hidden, cell=batch * hidden)
        actual.update(hidden=getattr(hidden_state, "size", 0), cell=getattr(cell_state, "size", 0))
    if sizes != actual:
        raise UnsupportedGeneratedTestError(f"{generated_test.name}: LSTM tensor sizes {actual} do not match header params {sizes}.")
    arrays = [
        ("input_0", "S8", (input_data.size,), input_data, False, False),
        ("weights", "S8", (weights.size,), weights, False, False),
        ("bias", "S32", (bias.size,), bias, False, False),
        ("meta_0", "S32", (len(meta),), np.array(meta, dtype=np.int32), False, False),
    ]
    if hidden_state is not None:
        arrays += [("input_1", "S8", (hidden_state.size,), hidden_state, False, False),
                   ("input_2", "S16", (cell_state.size,), cell_state, False, False)]
    arrays.append(("expected_output", "S8", (expected.size,), expected, False, True))
    # Kernel sums, temp1, temp2, cell state.
    state_bytes = _align_up(batch * hidden * 2, 16)
    hidden_bytes = _align_up(batch * hidden, 16) if hidden_state is not None else 0
    return _build_data_movement_bundle(
        project_root, generated_test,
        lookup_dtype="S8",
        cmsis_function="arm_lstm_unidirectional_s8",
        arrays=[(blob_id, *entry) for blob_id, entry in enumerate(arrays, start=1)],
        tensor_dtypes={entry[0]: entry[1] for entry in arrays},
        comparison=dict(generated_test.descriptor["resolved_comparison"]),
        output_root=output_root,
        scalar_parameters={},
        scratch_bytes=_align_up(8 * hidden * 4, 16) + 3 * state_bytes + hidden_bytes,
    )


# Dispatch table: (family, operator) -> builder. Add new bridged ops here (and a matching
# registry row + adapter spec; see the header of assets/kernel_registry.yaml) to extend
# hardware coverage.
_BUILDERS: dict[tuple[str, str], Callable[..., CaseBundle]] = {
    ("ConvolutionFunctions", "Convolve"): _build_convolve_case,
    ("ConvolutionFunctions", "DepthwiseConv"): _build_depthwise_conv_case,
    ("ConvolutionFunctions", "TransposeConv"): _build_transpose_conv_case,
    ("BasicMathFunctions", "Abs"): _build_abs_case,
    ("BasicMathFunctions", "ArgMax"): _build_basic_math_reduction_case,
    ("BasicMathFunctions", "ArgMin"): _build_basic_math_reduction_case,
    ("BasicMathFunctions", "Mean"): _build_basic_math_reduction_case,
    ("BasicMathFunctions", "ReduceMax"): _build_basic_math_reduction_case,
    ("BasicMathFunctions", "ReduceMin"): _build_basic_math_reduction_case,
    ("BasicMathFunctions", "Rsqrt"): _build_basic_math_lut_case,
    ("BasicMathFunctions", "Sqrt"): _build_basic_math_lut_case,
    ("BasicMathFunctions", "SquaredDifference"): _build_squared_difference_case,
    ("BasicMathFunctions", "Add"): _build_elementwise_binary_case,
    ("BasicMathFunctions", "Sub"): _build_elementwise_binary_case,
    ("BasicMathFunctions", "Mul"): _build_mul_case,
    ("BasicMathFunctions", "Maximum"): _build_min_max_case,
    ("BasicMathFunctions", "Minimum"): _build_min_max_case,
    ("BasicMathFunctions", "ReduceSum"): _build_reduce_sum_case,
    ("PoolingFunctions", "AvgPool"): _build_pooling_case_dispatch,
    ("PoolingFunctions", "MaxPool"): _build_pooling_case_dispatch,
    ("ActivationFunctions", "Relu"): _build_activation_case,
    ("ActivationFunctions", "Relu6"): _build_activation_case,
    ("ActivationFunctions", "Clamp"): _build_activation_case,
    ("ActivationFunctions", "LeakyRelu"): _build_activation_case,
    ("ActivationFunctions", "Logistic"): _build_activation_case,
    ("ActivationFunctions", "Tanh"): _build_activation_case,
    ("ActivationFunctions", "HardSwishCompat"): _build_activation_case,
    ("ActivationFunctions", "HardSwishPrecise"): _build_activation_case,
    ("ActivationFunctions", "PReLU"): _build_prelu_case,
    ("ActivationFunctions", "NNActivationFloat"): _build_nn_activation_float_case,
    ("ActivationFunctions", "PReLUScalar"): _build_prelu_scalar_case,
    ("QuantizationFunctions", "Quantize"): _build_quantize_case,
    ("QuantizationFunctions", "Dequantize"): _build_dequantize_case,
    ("NNSupportFunctions", "Requantize"): _build_requantize_case,
    ("NNSupportFunctions", "BatchNorm"): _build_batch_norm_case,
    ("ComparisonFunctions", "Comparison"): _build_comparison_case,
    ("SoftmaxFunctions", "Softmax"): _build_softmax_case,
    ("FullyConnectedFunctions", "FullyConnected"): _build_fully_connected_case,
    ("FullyConnectedFunctions", "BatchMatMul"): _build_batch_matmul_case,
    ("ReshapeFunctions", "Reshape"): _build_data_movement_case,
    ("TesterExtensions", "Squeeze"): _build_data_movement_case,
    ("TransposeFunctions", "Transpose"): _build_data_movement_case,
    ("PadFunctions", "Pad"): _build_data_movement_case,
    ("PadFunctions", "MirrorPad"): _build_data_movement_case,
    ("ConcatenationFunctions", "Concatenation"): _build_data_movement_case,
    ("ConcatenationFunctions", "Split"): _build_data_movement_case,
    ("ReshapeFunctions", "BatchToSpaceND"): _build_data_movement_case,
    ("ReshapeFunctions", "SpaceToBatchND"): _build_data_movement_case,
    ("ReshapeFunctions", "SpaceToDepth"): _build_data_movement_case,
    ("ReshapeFunctions", "DepthToSpace"): _build_data_movement_case,
    ("ReshapeFunctions", "ResizeNearestNeighbor"): _build_data_movement_case,
    ("TileFunctions", "Tile"): _build_data_movement_case,
    ("GatherFunctions", "Gather"): _build_data_movement_case,
    ("GatherFunctions", "GatherND"): _build_data_movement_case,
    ("SelectFunctions", "Where"): _build_data_movement_case,
    ("SelectFunctions", "SelectV2"): _build_data_movement_case,
    ("ReverseSequenceFunctions", "ReverseSequence"): _build_data_movement_case,
    ("ScatterFunctions", "ScatterNd"): _build_data_movement_case,
    ("BroadcastFunctions", "BroadcastTo"): _build_data_movement_case,
    ("DynamicUpdateSliceFunctions", "DynamicUpdateSlice"): _build_data_movement_case,
    ("StridedSliceFunctions", "StridedSlice"): _build_data_movement_case,
    ("SVDFunctions", "SVDF"): _build_svdf_case,
    ("LSTMFunctions", "LSTMUnidirectional"): _build_lstm_case,
}


def bridged_families() -> list[str]:
    """Distinct operator families with at least one bridged (family, operator) builder
    registered in `_BUILDERS`, in stable sorted order. Used by callers (e.g.
    `session_runner.build_generated_test_case_bundles`) that want to bridge every family
    with real firmware dispatch support instead of a single hardcoded family."""
    return sorted({family for family, _operator in _BUILDERS})
