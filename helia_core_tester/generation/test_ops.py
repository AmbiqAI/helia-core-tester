"""
Test-case generation for Helia-Core Tester.
Thin driver that discovers YAML descriptors and renders each case, its golden from the C reference.
"""

import hashlib
import os
import re
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import yaml

from helia_core_tester.core.discovery import find_descriptors_dir, find_generated_tests_dir, find_repo_root
from helia_core_tester.core.cpu_targets import missing_required_capabilities, normalize_cpu
from helia_core_tester.core.harness import current_harness, write_header as write_library_header
from helia_core_tester.generation.golden_check import DegenerateGoldenError, check_case_golden
from helia_core_tester.generation.kernel_dispatch import DEPTHWISE_CONV_S8_PLANAR_RULE
from helia_core_tester.generation.io.dtypes import descriptor_matches_dtype_filter, resolve_comparison, resolve_tensor_dtypes
from helia_core_tester.generation.io.descriptors import descriptor_matches_op, load_all_descriptors, unmatched_ops
from helia_core_tester.core.path_layout import generation_report_dir
from helia_core_tester.generation.ops import get_op_map, get_operator_spec
from helia_core_tester.generation.reuse import (
    case_reusable,
    case_stamp,
    generator_version_hash,
    prune_unlisted_cases,
    reset_case_dir,
    write_stamp,
)
from helia_core_tester.contract import render as contract_render
from helia_core_tester.generation.entry import EntryError, apply_entry_manifest
from helia_core_tester.generation.kernel_gate import gate_kernel_symbols
from helia_core_tester.generation.utils.temp_sizer_probe import kernel_source_exists


RUN_SEED_ENV = "HCT_SEED"
REQUIRE_CONTRACT_ENV = "HELIA_CORE_TESTER_REQUIRE_CONTRACT"


def default_seed_for_case(name: str, run_seed: int = 0) -> int:
    """The case's own seed: the run seed mixed with the case name, independent of PYTHONHASHSEED.

    Two cases of one run never share a draw, and the same run seed reproduces every case. Run seed
    0 is the historical per-name seed, so pinned fixtures and `HCT_SEED=0` keep their draws."""
    if int(run_seed) == 0:
        return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")
    payload = f"{int(run_seed)}\0{name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


# Draws a fresh seed can make degenerate (a flat golden) are redrawn this many times in all.
DEGENERATE_DRAW_ATTEMPTS = 3


def redraw_seed(case_seed: int, attempt: int) -> int:
    """The seed of a case's draw `attempt`: the case seed itself first, then seeds derived from it,
    so `--seed N --name X` reproduces whichever draw a run kept."""
    if attempt < 0 or attempt >= DEGENERATE_DRAW_ATTEMPTS:
        raise ValueError(f"redraw attempt must be in [0, {DEGENERATE_DRAW_ATTEMPTS}), got {attempt}")
    if attempt == 0:
        return int(case_seed)
    payload = f"{int(case_seed)}\0redraw\0{attempt}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def resolve_run_seed(filters: Dict[str, Any]) -> tuple[int, bool]:
    """The run seed and whether the caller chose it.

    `--seed N` pins it (reuse stamps match again); otherwise HCT_SEED, else a fresh draw, so every
    run redraws every case's data. A fresh seed is printed and recorded so a failure reproduces
    with `--seed N`. `--fresh-seed` marks a seed the pipeline drew itself as not chosen."""
    if filters.get("seed") is not None:
        return int(filters["seed"]), not bool(filters.get("fresh_seed"))
    env = os.environ.get(RUN_SEED_ENV)
    if env is not None and env.strip():
        return int(env.strip(), 0), True
    return int.from_bytes(os.urandom(4), "little"), False


def _descriptor_family(desc: Dict[str, Any]) -> str:
    return str(desc.get("_family") or get_operator_spec(str(desc["operator"])).artifact_family_dir)


def _descriptor_parity_kind(desc: Dict[str, Any]) -> str:
    return str(desc.get("_parity_kind") or get_operator_spec(str(desc["operator"])).parity_kind)


def _descriptor_test_dir(root_dir: Path, desc: Dict[str, Any]) -> Path:
    return root_dir / _descriptor_family(desc) / str(desc["name"])


def _descriptor_suite(desc: Dict[str, Any]) -> str:
    return str(desc.get("_descriptor_suite") or desc.get("suite") or "default")


def _suite_mode(filters: Dict[str, Any]) -> str:
    return str(filters.get("suite") or "int").strip().lower()


def _float_precision_mode(filters: Dict[str, Any]) -> str:
    return str(filters.get("float_precision") or "both").strip().lower()


def _shape_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
    """Random-shape count and seed, if set."""
    if not filters.get("random_shapes"):
        return {}
    if filters.get("hidden_dir"):
        from helia_core_tester.generation.random_shapes import hidden_secret, seed_commitment

        # Never the seed itself.
        return {"random_shapes": filters["random_shapes"], "seed_commitment": seed_commitment(hidden_secret())}
    return {"random_shapes": filters["random_shapes"], "shape_seed": filters.get("shape_seed") or 0}


def _split_filter(value: Any) -> List[str]:
    """Comma-separated filter values; any one matches."""
    return [part.strip() for part in str(value or "").split(",") if part.strip()]


def should_run_test(desc: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    """
    Determine if test should run based on filters.
    
    Args:
        desc: Test descriptor
        filters: Filter dictionary from command line
        
    Returns:
        True if test should run
    """
    if filters.get('name') and desc['name'] not in _split_filter(filters['name']):
        return False

    if filters.get('op') and not any(descriptor_matches_op(desc, op) for op in _split_filter(filters['op'])):
        return False

    dtypes = _split_filter(filters.get('dtype'))
    if dtypes and not any(descriptor_matches_dtype_filter(desc, dtype) for dtype in dtypes):
        return False

    descriptor_suite = _descriptor_suite(desc).strip().lower()
    suite_mode = _suite_mode(filters)
    is_float_descriptor = descriptor_suite == "float"
    if suite_mode == "int" and is_float_descriptor:
        return False
    if suite_mode == "float" and not is_float_descriptor:
        return False

    if suite_mode == "float":
        float_precision = _float_precision_mode(filters)
        resolved_tensor_dtypes = desc.get("resolved_tensor_dtypes") or resolve_tensor_dtypes(desc)
        has_f16 = any(dtype == "FP16" for dtype in resolved_tensor_dtypes.values())
        has_f32 = any(dtype in ("FP32", "FP64") for dtype in resolved_tensor_dtypes.values())
        if float_precision == "f16" and not has_f16:
            return False
        # A case that touches FP16 anywhere (arm_dequantize_f16_f32 widens an
        # FP16 input to an FP32 output) needs the library built with
        # ARM_NN_ENABLE_F16, which the f32-only leg switches off, so it belongs
        # to the f16 leg. "both" still takes it.
        if float_precision == "f32" and (not has_f32 or has_f16):
            return False
        
    # Filter by weight dtype
    resolved_tensor_dtypes = desc.get("resolved_tensor_dtypes") or resolve_tensor_dtypes(desc)
    if filters.get('wtype') and resolved_tensor_dtypes.get('weights') != str(filters['wtype']).upper():
        return False
            
    return True


def _required_capabilities(desc: Dict[str, Any]) -> list[str]:
    required: list[str] = []
    raw = desc.get("required_capabilities")
    if raw is not None:
        if isinstance(raw, str):
            required.append(raw)
        else:
            required.extend(str(capability) for capability in raw if str(capability).strip())

    resolved = _resolved_tensor_dtypes(desc)
    if any(dtype == "FP32" for dtype in resolved.values()):
        required.append("fp32_execution")
    if any(dtype == "FP16" for dtype in resolved.values()):
        required.append("fp16_execution")

    normalized: list[str] = []
    seen = set()
    for capability in required:
        capability_name = str(capability).strip()
        if capability_name and capability_name not in seen:
            normalized.append(capability_name)
            seen.add(capability_name)
    return normalized


def _library_removed_capabilities(cpu: str) -> frozenset[str]:
    """The capabilities of `cpu` the profile of the library generation runs against removes."""
    from helia_core_tester.core.harness import current_library

    build = getattr(current_library(), "build", None)
    return frozenset() if build is None else build.removed_capabilities_for(cpu)


def _required_kernel_symbols(desc: Dict[str, Any]) -> list[str]:
    """Public ns-cmsis-nn kernel symbols a descriptor's generated test calls.

    Descriptors listing ``required_kernel_symbols`` are generated only when
    the target ns-cmsis-nn checkout's signature export has every symbol and
    the implementation manifest's records for them hold on the target (see
    kernel_gate). This lets one
    tester pin serve several in-flight ns-cmsis-nn kernel branches: each
    branch declares only its own kernels and the rest skip cleanly instead
    of failing the build with references to missing symbols.
    """
    raw = desc.get("required_kernel_symbols")
    if raw is None:
        raw = []
    if isinstance(raw, str):
        raw = [raw]
    # A named entry, and the planar rule when the case checks it, must be declared too:
    # the case is skipped on an ns-cmsis-nn checkout that does not have them yet.
    raw = list(raw)
    if desc.get("entry"):
        raw.append(desc["entry"])
    sizers = desc.get("entry_sizer")
    if sizers:
        # One query, or the entry's own beside the family's (scratch takes the larger answer).
        raw.extend([sizers] if isinstance(sizers, str) else list(sizers))
    if desc.get("planar_supported") is not None:
        raw.append(DEPTHWISE_CONV_S8_PLANAR_RULE)
    ordered: list[str] = []
    seen = set()
    for symbol in raw:
        name = str(symbol).strip()
        if name and name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered


def _resolved_tensor_dtypes(desc: Dict[str, Any]) -> Dict[str, str]:
    return dict(desc.get("resolved_tensor_dtypes") or resolve_tensor_dtypes(desc))


def _resolved_comparison(desc: Dict[str, Any]) -> Dict[str, Any]:
    return dict(desc.get("resolved_comparison") or resolve_comparison(desc, _resolved_tensor_dtypes(desc)))


def _entry_manifest_failure(desc: Dict[str, Any], error: Exception) -> Dict[str, Any]:
    return {
        "name": desc.get("name"),
        "operator": desc.get("operator"),
        "family": _descriptor_family(desc),
        "parity_kind": _descriptor_parity_kind(desc),
        "stage": "entry_manifest",
        "exception": str(error),
    }


def _skip_manifest_entry(
    desc: Dict[str, Any],
    *,
    cpu: str,
    missing_capabilities: list[str],
    status: str = "skipped_capability",
    missing_kernel_symbols: Optional[list[str]] = None,
) -> Dict[str, Any]:
    entry = {
        "name": desc.get("name"),
        "operator": desc.get("operator"),
        "family": _descriptor_family(desc),
        "parity_kind": _descriptor_parity_kind(desc),
        "activation_dtype": desc.get("activation_dtype"),
        "weight_dtype": desc.get("weight_dtype"),
        "resolved_tensor_dtypes": _resolved_tensor_dtypes(desc),
        "resolved_comparison": _resolved_comparison(desc),
        "descriptor_relpath": desc.get("_source_relpath"),
        "suite": _descriptor_suite(desc),
        "cpu": cpu,
        "status": status,
        "missing_capabilities": missing_capabilities,
        "required_capabilities": _required_capabilities(desc),
        "required_kernel_symbols": _required_kernel_symbols(desc),
    }
    if missing_kernel_symbols is not None:
        entry["missing_kernel_symbols"] = missing_kernel_symbols
    return entry


def _manifest_entry(
    desc: Dict[str, Any],
    *,
    test_dir: Path,
    generated_tests_dir: Path,
    cpu: str,
    reused: bool,
) -> Dict[str, Any]:
    return {
        "name": desc.get("name"),
        "operator": desc.get("operator"),
        "family": _descriptor_family(desc),
        "parity_kind": _descriptor_parity_kind(desc),
        "activation_dtype": desc.get("activation_dtype"),
        "weight_dtype": desc.get("weight_dtype"),
        "resolved_tensor_dtypes": _resolved_tensor_dtypes(desc),
        "resolved_comparison": _resolved_comparison(desc),
        "descriptor_relpath": desc.get("_source_relpath"),
        "suite": _descriptor_suite(desc),
        "path": str(test_dir),
        "relative_test_dir": str(test_dir.relative_to(generated_tests_dir)),
        "c_sources": sorted(p.name for p in test_dir.glob("*.c")),
        # Provenance of the reference golden; None for a status-only or self-checking case.
        "reference": (
            str(test_dir / f"{desc['name']}.reference.json")
            if (test_dir / f"{desc['name']}.reference.json").is_file()
            else None
        ),
        "cpu": cpu,
        "reused": reused,
        "run_seed": desc.get("run_seed"),
        "case_seed": desc.get("case_seed"),
    }


def _reused_manifest_entry(
    test_dir: Path,
    *,
    generated_tests_dir: Path,
    cpu: str,
) -> Optional[Dict[str, Any]]:
    """Rebuild a reused case's manifest entry from what is on disk.

    Reading the sidecar back rather than reusing the in-memory descriptor keeps
    the entry a statement about the tree build and run will actually consume,
    and fails the reuse closed if the sidecar is unreadable.
    """
    try:
        sidecar = yaml.safe_load((test_dir / "descriptor.yaml").read_text())
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(sidecar, dict) or not sidecar.get("name") or not sidecar.get("operator"):
        return None
    return _manifest_entry(
        sidecar,
        test_dir=test_dir,
        generated_tests_dir=generated_tests_dir,
        cpu=cpu,
        reused=True,
    )


def _write_reference_record(op, test_dir: Path, name: str, *, run_seed: int, case_seed: int) -> None:
    """Write `<name>.reference.json`; a case with a golden but no recorded call is an error."""
    if op.reference is None:
        # A pack case's golden is the pack's own or recorded from the library: no C reference call.
        if op.status_only() or op.self_checking() or getattr(op, "pack_case", False):
            return
        raise RuntimeError(f"{name}: {type(op).__name__} recorded no ReferenceCall; every golden comes "
                           "from the C reference (only a status-only or self-checking case has none)")
    from helia_core_tester.generation.reference.bindings import loaded_library_key

    op.reference.to_json(test_dir / f"{name}.reference.json",
                         seeds={"run_seed": int(run_seed), "case_seed": int(case_seed)},
                         library_key=loaded_library_key())


def _write_descriptor(path: Path, desc: Dict[str, Any]) -> None:
    with open(path, 'w') as f:
        yaml.dump(desc, f, default_flow_style=False, sort_keys=False, allow_unicode=True)


def generate_test(
    desc: Dict[str, Any],
    out_dir: str,
    seed: Optional[int] = None,
    cpu: str = "cortex-m55",
    generation_failures: Optional[List[Dict[str, Any]]] = None,
    run_seed: int = 0,
    kernel_numerics: str = "shipped",
    golden: str = "hct_ref",
) -> None:
    """
    Generate one descriptor's test case.
    
    Args:
        desc: YAML descriptor
        out_dir: Output directory for generated files
        seed: The case's seed; None derives it from `run_seed` and the case name
        run_seed: The run's seed, recorded with the case so the draw reproduces
    """
    name = desc['name']
    operator = desc['operator']
    print(f"Generating test: {name} ({operator})")

    # Get operation class: a pack case is built by the pack generator its descriptor resolves to.
    if desc.get("_pack"):
        from helia_core_tester.generation.pack_case import PackCaseGenerator

        op_class = PackCaseGenerator
    else:
        op_map = get_op_map()
        if operator not in op_map:
            raise ValueError(f"Unsupported operator: {operator}")
        op_class = op_map[operator]

    if kernel_numerics not in ("shipped", "bounded"):
        raise ValueError(f"kernel_numerics must be 'shipped' or 'bounded', got {kernel_numerics!r}")
    if golden not in ("hct_ref", "record"):
        raise ValueError(f"golden must be 'hct_ref' or 'record', got {golden!r}")
    if golden == "record" and kernel_numerics != "bounded":
        raise ValueError("recorded goldens are generated with kernel_numerics 'bounded'")
    if seed is None:
        seed = default_seed_for_case(name, run_seed)
    try:
        desc = apply_entry_manifest(desc)
    except EntryError as e:
        if generation_failures is not None:
            generation_failures.append(_entry_manifest_failure(desc, e))
        print(f"ERROR: {e}")
        raise
    op = op_class(desc, seed, target_cpu=cpu)
    op.run_seed = int(run_seed)
    op.kernel_numerics = kernel_numerics
    op.golden = golden

    try:
        op.validate_descriptor()
    except Exception as e:
        if generation_failures is not None:
            import traceback
            generation_failures.append({
                "name": name,
                "operator": operator,
                "family": _descriptor_family(desc),
                "parity_kind": _descriptor_parity_kind(desc),
                "stage": "validate_descriptor",
                "exception": repr(e),
                "traceback": traceback.format_exc(),
            })
        print(f"ERROR: Descriptor validation failed for {name} ({operator}): {e}")
        raise

    # Create output directory
    test_dir = _descriptor_test_dir(Path(out_dir), desc)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Save the complete descriptor as YAML in the test directory, with the seeds that drew it.
    _write_descriptor(test_dir / "descriptor.yaml", {**desc, "run_seed": int(run_seed), "case_seed": int(seed)})

    try:
        op.generate_c_files(test_dir)
        op.assert_input_mode_consumed()
        # A golden still to be recorded is a placeholder; generate --golden record freezes the real one.
        if not getattr(op, "golden_pending", False):
            check_case_golden(test_dir, desc)
        _write_reference_record(op, test_dir, name, run_seed=run_seed, case_seed=seed)
    except Exception as e:
        import traceback
        # A degenerate draw may be redrawn by the caller, which reports the one it gives up on.
        if not isinstance(e, DegenerateGoldenError):
            print(f"ERROR: Failed to generate C/H files for {name}: {e}")
            print(f"ERROR: Reproduce with --seed {int(run_seed)} --name {name}")
            print(f"ERROR: Traceback:")
            traceback.print_exc()
        if generation_failures is not None:
            generation_failures.append({
                "name": name,
                "operator": operator,
                "family": _descriptor_family(desc),
                "parity_kind": _descriptor_parity_kind(desc),
                "stage": "c_files",
                "exception": repr(e),
                "traceback": traceback.format_exc(),
                "run_seed": int(run_seed),
                "case_seed": int(seed),
            })
        # Do not silently continue: an unexpected failure to generate C/H files
        # must fail this descriptor's generation (and therefore the overall
        # generation run) rather than being counted as successfully generated.
        raise


def test_generation(test_filters):
    """
    Generate the test cases of every selected descriptor.
    """
    # One seed per run: every case's draw derives from it, and it is recorded everywhere.
    run_seed, seed_chosen = resolve_run_seed(test_filters)
    test_filters = {**test_filters, "run_seed": run_seed, "seed_chosen": seed_chosen}
    if seed_chosen:
        print(f"Run seed: {run_seed} (chosen; unchanged cases are reused)")
    else:
        print(f"Run seed: {run_seed} (fresh: every case is redrawn; pass --seed {run_seed} to reproduce or reuse)")
    # Load all descriptors using discovery
    random_shapes = test_filters.get("random_shapes")
    hidden_dir = test_filters.get("hidden_dir")
    if random_shapes:
        from helia_core_tester.generation.random_shapes import GENERATORS, select_ops

        # Draw only this run's suite.
        shape_ops = tuple(key for key in select_ops(test_filters.get("op"), test_filters.get("dtype"))
                          if GENERATORS[key].suite == _suite_mode(test_filters))
    if random_shapes and hidden_dir:
        from helia_core_tester.core.path_layout import generated_tests_dir
        from helia_core_tester.generation.random_shapes import op_suites, prepare_hidden

        cpu = normalize_cpu(test_filters.get("cpu") or "cortex-m55")
        # Drop suites an older draw left.
        for stale in {"int", "float"} - op_suites(test_filters.get("op"), test_filters.get("dtype")):
            shutil.rmtree(generated_tests_dir(Path(hidden_dir), cpu, stale), ignore_errors=True)
        descriptors_dir = prepare_hidden(Path(hidden_dir), random_shapes, cpu, shape_ops)
    elif random_shapes:
        from helia_core_tester.generation.random_shapes import prepare_shapes

        descriptors_dir = prepare_shapes(
            find_repo_root(), random_shapes, int(test_filters.get("shape_seed") or 0),
            normalize_cpu(test_filters.get("cpu") or "cortex-m55"), shape_ops,
        )
    else:
        descriptors_dir = None
    if descriptors_dir is None:
        from helia_core_tester.pack.descriptors import load_case_descriptors

        descriptors, pack = load_case_descriptors(load_all_descriptors)
    else:
        descriptors, pack = load_all_descriptors(str(descriptors_dir)), None
    # Draws checked names; suites split them.
    unknown_ops = [] if random_shapes else unmatched_ops(descriptors, _split_filter(test_filters.get("op")))
    assert not unknown_ops, f"No descriptor matches --op: {', '.join(unknown_ops)}"

    # Apply filters
    filtered_descriptors = []
    for desc in descriptors:
        if should_run_test(desc, test_filters):
            filtered_descriptors.append(desc)

    # Apply limit
    if test_filters.get('limit'):
        filtered_descriptors = filtered_descriptors[:test_filters['limit']]

    start_time = datetime.now(timezone.utc)
    target_cpu = normalize_cpu(test_filters.get('cpu') or "cortex-m55")
    kernel_numerics = test_filters.get("kernel_numerics") or "shipped"
    golden = test_filters.get("golden") or "hct_ref"
    suite_mode = _suite_mode(test_filters)
        
    generated_override = test_filters.get("generated_tests_dir")
    top_generated = (
        Path(generated_override).resolve()
        if generated_override
        else find_generated_tests_dir(cpu=target_cpu, suite=suite_mode, create=True)
    )
    top_generated.mkdir(parents=True, exist_ok=True)
    print(f"Generated tests output dir: {top_generated}")
    repo_root = find_repo_root()
    # Hidden reports stay outside the tree.
    report_dir = generation_report_dir(Path(hidden_dir) if hidden_dir else repo_root, target_cpu, suite=suite_mode)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Place models in generated tests root
    generated_count = 0
    reused_count = 0
    force_generate = bool(test_filters.get("force_generate"))
    float_precision_mode = _float_precision_mode(test_filters)
    version_hash = generator_version_hash()
    if pack is not None:
        from helia_core_tester.pack.loader import files_digest

        # The pack's modules decide its cases as hct's generators decide the built-in ones.
        version_hash = hashlib.sha256(f"{version_hash}\0{files_digest(pack)}".encode("utf-8")).hexdigest()
    manifest_entries: List[Dict[str, Any]] = []
    skipped_entries: List[Dict[str, Any]] = []
    generation_failures: List[Dict[str, Any]] = []
    contracts = contract_render.load_current_contracts()
    symbol_source_cache: Dict[str, bool] = {}
    removed_capabilities = _library_removed_capabilities(target_cpu) if pack is not None else frozenset()
    for desc in filtered_descriptors:
        if desc.get("conformance") and not contracts.present:
            # Conformance checks the library against the checkout's planner; a checkout without the
            # contract has neither. A leg that requires the contract fails instead of skipping.
            reason = (f"the ns-cmsis-nn checkout ({contracts.root or 'unresolved'}) has no kernel contract, so it "
                      "has no planner to conform to (needs ns_cmsis_nn_contracts, AmbiqAI/ns-cmsis-nn#889)")
            if os.environ.get(REQUIRE_CONTRACT_ENV):
                print(f"ERROR: {desc['name']}: {reason}")
                generation_failures.append({**_entry_manifest_failure(desc, ValueError(reason)),
                                            "stage": "conformance"})
                continue
            entry = _skip_manifest_entry(desc, cpu=target_cpu, missing_capabilities=[], status="skipped_conformance")
            entry["reason"] = reason
            skipped_entries.append(entry)
            print(f"Skipping {desc['name']}: {reason}")
            continue
        try:
            desc = apply_entry_manifest(desc, contracts)
        except EntryError as error:
            print(f"ERROR: {error}")
            generation_failures.append(_entry_manifest_failure(desc, error))
            continue
        missing_capabilities = missing_required_capabilities(target_cpu, _required_capabilities(desc),
                                                             removed_capabilities)
        if missing_capabilities:
            entry = _skip_manifest_entry(desc, cpu=target_cpu, missing_capabilities=missing_capabilities)
            removed = sorted(removed_capabilities & set(missing_capabilities))
            if removed:
                entry["removed_by_library"] = removed
            skipped_entries.append(entry)
            print(
                f"Skipping {desc['name']} on {target_cpu}: missing capabilities "
                f"{', '.join(missing_capabilities)}"
                + (f" (the library profile removes {', '.join(removed)})" if removed else "")
            )
            continue
        gate = gate_kernel_symbols(contracts, _required_kernel_symbols(desc), target_cpu,
                                   expected_status=str(desc.get("expected_status", current_harness().status.success)))
        missing_symbols = list(gate.missing_symbols)
        # Backstop (hct#92 review): a symbol the signature export lacks while its
        # kernel source ships in the checkout means the export is stale or the
        # symbol is declared outside the exported headers. Silently skipping would
        # delete every dependent case with exit 0 and green CI, so fail generation
        # loudly instead. Genuinely absent kernels (no source file) keep the skip.
        contradicted_symbols: List[str] = []
        for symbol in missing_symbols:
            if symbol not in symbol_source_cache:
                symbol_source_cache[symbol] = kernel_source_exists(symbol, contracts.root)
            if symbol_source_cache[symbol]:
                contradicted_symbols.append(symbol)
        if contradicted_symbols or gate.contradictions:
            message = f"Kernel contract contradiction for {desc['name']}: "
            if contradicted_symbols:
                message += (
                    f"{', '.join(contradicted_symbols)} not in the signature export ({contracts.path}), "
                    f"but the checkout ships Source/**/<symbol>.c; the export is stale or the symbol is "
                    f"declared outside the exported headers. Refusing to silently skip."
                )
            if gate.contradictions:
                message += ("; " if contradicted_symbols else "") + "; ".join(gate.contradictions)
            print(f"ERROR: {message}")
            generation_failures.append({
                "name": desc.get("name"),
                "operator": desc.get("operator"),
                "family": _descriptor_family(desc),
                "parity_kind": _descriptor_parity_kind(desc),
                "stage": "kernel_symbol_probe",
                "exception": message,
            })
            continue
        if missing_symbols:
            skipped_entries.append(
                _skip_manifest_entry(
                    desc,
                    cpu=target_cpu,
                    missing_capabilities=[],
                    status="skipped_kernel_symbol",
                    missing_kernel_symbols=missing_symbols,
                )
            )
            print(
                f"Skipping {desc['name']}: ns-cmsis-nn checkout does not declare "
                f"{', '.join(missing_symbols)}"
            )
            continue
        if gate.unmet:
            entry = _skip_manifest_entry(desc, cpu=target_cpu, missing_capabilities=[])
            entry["unmet_kernel_requirements"] = [unmet.as_dict() for unmet in gate.unmet]
            skipped_entries.append(entry)
            print(
                f"Skipping {desc['name']} on {target_cpu}: "
                + "; ".join(f"{u.symbol} ({u.implementation}) requires {', '.join(u.unmet)}" for u in gate.unmet)
            )
            continue
        case_name = str(desc["name"])
        test_dir = _descriptor_test_dir(Path(top_generated), desc)
        case_seed = default_seed_for_case(case_name, run_seed)
        stamp = case_stamp(
            desc,
            case_name=case_name,
            cpu=target_cpu,
            suite=suite_mode,
            seed=case_seed,
            version_hash=version_hash,
            kernel_numerics=kernel_numerics,
            golden=golden,
        )
        # A fresh seed never matches a stamp: skip the hashing, the run redraws every case.
        if not force_generate and seed_chosen and case_reusable(test_dir, stamp):
            reused_entry = _reused_manifest_entry(
                test_dir, generated_tests_dir=Path(top_generated), cpu=target_cpu
            )
            if reused_entry is not None:
                manifest_entries.append(reused_entry)
                reused_count += 1
                continue
        try:
            for attempt in range(DEGENERATE_DRAW_ATTEMPTS):
                drawn_seed = redraw_seed(case_seed, attempt)
                # The directory, stamp included, goes away before any file is
                # touched and the stamp comes back only once the case is whole, so
                # an interrupted run can never leave a stamp standing over
                # half-written output nor a file from the previous shape of this
                # case beside the new ones.
                reset_case_dir(test_dir)
                try:
                    generate_test(
                        desc,
                        str(top_generated),
                        seed=drawn_seed,
                        cpu=target_cpu,
                        kernel_numerics=kernel_numerics,
                        **({"golden": golden} if golden != "hct_ref" else {}),
                        generation_failures=generation_failures,
                        run_seed=run_seed,
                    )
                    break
                except DegenerateGoldenError as e:
                    if random_shapes:
                        raise
                    if attempt + 1 == DEGENERATE_DRAW_ATTEMPTS:
                        print(f"ERROR: Failed to generate C/H files for {case_name}: {e} "
                              f"(after {DEGENERATE_DRAW_ATTEMPTS} draws)")
                        print(f"ERROR: Reproduce with --seed {int(run_seed)} --name {case_name}")
                        raise
                    generation_failures[:] = [f for f in generation_failures if f.get("name") != case_name]
                    print(f"Redrawing {case_name} (attempt {attempt + 2} of {DEGENERATE_DRAW_ATTEMPTS}): {e}")
            manifest_entries.append(
                _manifest_entry(
                    {**desc, "run_seed": run_seed, "case_seed": drawn_seed},
                    test_dir=test_dir,
                    generated_tests_dir=Path(top_generated),
                    cpu=target_cpu,
                    reused=False,
                )
            )
            write_stamp(test_dir, stamp)
            generated_count += 1
        except Exception as e:
            if random_shapes and isinstance(e, DegenerateGoldenError):
                # A flat random draw is dropped.
                generation_failures[:] = [f for f in generation_failures if f.get("name") != case_name]
                reset_case_dir(test_dir)
                skipped_entries.append(
                    _skip_manifest_entry(desc, cpu=target_cpu, missing_capabilities=[], status="skipped_degenerate")
                )
                print(f"Dropping {case_name}: {e}")
                continue
            print(f"Failed to generate {desc['name']}: {e}")
            # Continue with other models
            continue
            
    generation_failures = sorted(
        generation_failures,
        key=lambda item: (
            str(item.get("name", "")),
            str(item.get("operator", "")),
            str(item.get("stage", "")),
            str(item.get("exception", "")),
        ),
    )
    skipped_entries = sorted(
        skipped_entries,
        key=lambda item: (
            str(item.get("name", "")),
            str(item.get("operator", "")),
        ),
    )

    produced_count = generated_count + reused_count
    produced_dirs = {str(entry["relative_test_dir"]) for entry in manifest_entries}
    if test_filters.get("keep_unselected"):
        # Drop selected cases this run skipped.
        stale = [
            test_dir for test_dir in (_descriptor_test_dir(Path(top_generated), d) for d in filtered_descriptors)
            if test_dir.is_dir() and str(test_dir.relative_to(top_generated)) not in produced_dirs
        ]
        if random_shapes:
            from helia_core_tester.generation.random_shapes import random_case_pattern

            # Drop earlier random draws.
            drawn = random_case_pattern()
            stale += [
                d for d in Path(top_generated).glob("*/rs*")
                if drawn.fullmatch(d.name) and str(d.relative_to(top_generated)) not in produced_dirs
            ]
        for test_dir in stale:
            reset_case_dir(test_dir)
        pruned_count = len(stale)
    else:
        pruned_count = prune_unlisted_cases(top_generated, produced_dirs)
    if pruned_count:
        print(f"Pruned {pruned_count} case director(ies) outside the active filter")

    print(
        f"Successfully produced {produced_count} test case(s): "
        f"{generated_count} generated, {reused_count} reused"
    )
    generation_failures_path = report_dir / "generation_failures.json"
    generation_failures_path.write_text(json.dumps(generation_failures, indent=2))
    if generation_failures:
        failed_names = ", ".join(f["name"] for f in generation_failures)
        print(f"Generation failures ({len(generation_failures)}): {failed_names}")
    else:
        print("Generation failures (0)")
    capability_skips_path = report_dir / "capability_skips.json"
    capability_skips_path.write_text(json.dumps(skipped_entries, indent=2))
    if skipped_entries:
        skipped_names = ", ".join(f["name"] for f in skipped_entries)
        print(f"Capability skips ({len(skipped_entries)}): {skipped_names}")
    else:
        print("Capability skips (0)")

    manifest_path: Optional[Path] = None
    # Pruning alone is reason enough to rewrite: a filter that matched nothing
    # empties the tree, and an empty manifest is the correct record of that. A
    # stale manifest left next to a pruned tree would send build and run after
    # cases that no longer exist.
    if produced_count > 0 or skipped_entries or pruned_count:
        manifest_path = _write_manifest_and_cmake(
            manifest_entries,
            skipped_entries,
            test_filters,
            generated_tests_dir=top_generated,
            cpu=target_cpu,
        )

    manifest_pointer_path = report_dir / "manifest_pointer.json"
    manifest_pointer = {
        "cpu": target_cpu,
        "generated_tests_dir": str(top_generated),
        "manifest_path": str(manifest_path) if manifest_path else None,
        "run_seed": run_seed,
        "seed_chosen": seed_chosen,
    }
    # The seed on its own, for scripts that only need to replay the run.
    (report_dir / "run_seed.json").write_text(json.dumps({"run_seed": run_seed, "seed_chosen": seed_chosen}, indent=2))
    if manifest_path:
        try:
            manifest_pointer["manifest_relative_path"] = str(manifest_path.relative_to(repo_root))
        except ValueError:
            manifest_pointer["manifest_relative_path"] = str(manifest_path)
    manifest_pointer_path.write_text(json.dumps(manifest_pointer, indent=2))

    end_time = datetime.now(timezone.utc)
    status = "success"
    if generation_failures:
        status = "partial_failure" if produced_count > 0 or skipped_entries else "failed_no_generated_tests"
    elif produced_count == 0 and skipped_entries:
        status = "skipped_only"
    elif produced_count == 0:
        status = "failed_no_generated_tests"

    summary = {
        "status": status,
        "cpu": target_cpu,
        "families": sorted({entry["family"] for entry in [*manifest_entries, *skipped_entries]}),
        "parity_kind_counts": {
            parity_kind: sum(
                1
                for entry in [*manifest_entries, *skipped_entries]
                if entry["parity_kind"] == parity_kind
            )
            for parity_kind in sorted({entry["parity_kind"] for entry in [*manifest_entries, *skipped_entries]})
        },
        "timestamps": {
            "started_utc": start_time.isoformat(),
            "ended_utc": end_time.isoformat(),
            "duration_seconds": round((end_time - start_time).total_seconds(), 3),
        },
        "filters": {
            "op": test_filters.get("op"),
            "dtype": test_filters.get("dtype"),
            "wtype": test_filters.get("wtype"),
            "name": test_filters.get("name"),
            "limit": test_filters.get("limit"),
            "seed": run_seed,
            "seed_chosen": seed_chosen,
            "suite": suite_mode,
            "float_precision": float_precision_mode,
            "force_generate": force_generate,
            **_shape_filters(test_filters),
        },
        "counts": {
            "descriptors_total": len(descriptors),
            "descriptors_after_filters": len(filtered_descriptors),
            "generated": generated_count,
            "reused": reused_count,
            "cases_total": produced_count,
            "pruned": pruned_count,
            "skipped_capability": sum(
                1 for entry in skipped_entries if entry.get("status") == "skipped_capability"
            ),
            "skipped_kernel_symbol": sum(
                1 for entry in skipped_entries if entry.get("status") == "skipped_kernel_symbol"
            ),
            "skipped_conformance": sum(
                1 for entry in skipped_entries if entry.get("status") == "skipped_conformance"
            ),
            "skipped_degenerate": sum(
                1 for entry in skipped_entries if entry.get("status") == "skipped_degenerate"
            ),
            "generation_failures": len(generation_failures),
        },
        "outputs": {
            "generated_tests_dir": str(top_generated),
            "generation_failures": str(generation_failures_path),
            "capability_skips": str(capability_skips_path),
            "manifest_pointer": str(manifest_pointer_path),
        },
    }
    (report_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    # A selection that matches nothing is a different fault from a selection
    # whose cases all failed to generate, and only the caller can tell which one
    # they meant, so say which happened.
    assert produced_count > 0 or skipped_entries or filtered_descriptors, (
        f"Filter matched no descriptors out of {len(descriptors)} loaded "
        f"(op={test_filters.get('op')!r}, dtype={test_filters.get('dtype')!r}, "
        f"wtype={test_filters.get('wtype')!r}, name={test_filters.get('name')!r}, "
        f"limit={test_filters.get('limit')!r}, suite={suite_mode!r})"
    )
    assert produced_count > 0 or skipped_entries, "No test cases were generated"
    assert not generation_failures, (
        f"Generation failures occurred for {len(generation_failures)} descriptor(s): "
        f"{', '.join(str(f.get('name')) for f in generation_failures)}"
    )


def _write_manifest_and_cmake(
    entries: List[Dict[str, Any]],
    skipped_entries: List[Dict[str, Any]],
    test_filters: Dict[str, Any],
    generated_tests_dir: Path,
    cpu: str
) -> Path:
    repo_root = find_repo_root()

    manifest = {
        "generated_count": len(entries),
        "regenerated_count": sum(1 for entry in entries if not entry.get("reused")),
        "reused_count": sum(1 for entry in entries if entry.get("reused")),
        "skipped_count": len(skipped_entries),
        "families": sorted({str(entry["family"]) for entry in [*entries, *skipped_entries]}),
        "parity_kinds": sorted({str(entry["parity_kind"]) for entry in [*entries, *skipped_entries]}),
        "filters": {
            "op": test_filters.get("op"),
            "dtype": test_filters.get("dtype"),
            "wtype": test_filters.get("wtype"),
            "name": test_filters.get("name"),
            "limit": test_filters.get("limit"),
            "seed": test_filters.get("seed"),
            "cpu": cpu,
            "suite": _suite_mode(test_filters),
            "float_precision": _float_precision_mode(test_filters),
            **_shape_filters(test_filters),
        },
        "run_seed": test_filters.get("run_seed"),
        "seed_chosen": test_filters.get("seed_chosen"),
        "tests": entries,
        "skipped": skipped_entries,
    }
    manifest_path = generated_tests_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    try:
        rel_root = generated_tests_dir.relative_to(repo_root)
    except ValueError:
        rel_root = generated_tests_dir
    runnable_entries = [entry for entry in entries if entry.get("c_sources")]
    test_dirs = sorted(
        {
            str(Path(rel_root) / Path(str(entry["relative_test_dir"])))
            for entry in runnable_entries
        }
    )
    cmake_lines = ["set(GENERATED_TEST_DIRS"]
    for d in test_dirs:
        cmake_lines.append(f"  \"{d}\"")
    cmake_lines.append(")")
    cmake_path = generated_tests_dir / "tests.cmake"
    cmake_path.write_text("\n".join(cmake_lines) + "\n")
    write_library_header(generated_tests_dir, current_harness())
    return manifest_path


def test_generated_files_exist(test_filters):
    """
    Verify that every generated case has its headers.
    This should run AFTER test_generation().
    """
    # Don't generate, just validate what test_generation() created
    generated_override = test_filters.get("generated_tests_dir")
    target_cpu = normalize_cpu(test_filters.get('cpu') or "cortex-m55")
    suite_mode = _suite_mode(test_filters)
    generated_tests_dir = (
        Path(generated_override).resolve()
        if generated_override
        else find_generated_tests_dir(cpu=target_cpu, suite=suite_mode, create=False)
    )
    if not generated_tests_dir.exists():
        pytest.skip("No generated tests found")
        
    # Check that we have some generated tests
    test_dirs = sorted(descriptor_file.parent for descriptor_file in generated_tests_dir.rglob("descriptor.yaml"))
    if not test_dirs:
        manifest_path = generated_tests_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("skipped_count", 0) > 0 and manifest.get("generated_count", 0) == 0:
                pytest.skip("Only capability-skipped descriptors are present")
        assert len(test_dirs) > 0, "No test directories found"
    
    for test_dir in test_dirs:
        includes_dir = test_dir / "includes"
        headers = list(includes_dir.glob("*.h")) if includes_dir.exists() else []
        assert headers, f"{test_dir.name}: no generated headers"
