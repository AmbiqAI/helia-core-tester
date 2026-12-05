"""A bounded float16 case of a kernel whose scalar fallback sums in float32 (Convolve, DepthwiseConv,
FullyConnected, non-adjoint BatchMatMul) takes the float32 accumulation bound where that fallback compiles, chosen
in the generated C; the Helium route keeps the float16 bound. A bound that accumulates in float32 must fail an
all-zero output, or generation refuses the case."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.core.discovery import find_descriptors_dir
from helia_core_tester.generation.io.descriptors import load_all_descriptors
from helia_core_tester.generation.kernel_dispatch import autovectorize_declines_if
from helia_core_tester.generation.ops import get_op_map
from helia_core_tester.generation.ops._shared import conv_reference
from helia_core_tester.generation.ops._shared import kernel_faithful as kf

SEED = 500
_CALL = re.compile(r"HELIA_VALIDATE_OUTPUTS\(\s*FLOAT,(?:[^;]*?,)+?\s*([-0-9.e+]+)f,\s*([-0-9.e+]+)f,\s*\d+,\s*failures")
_SCALAR_IF = f"#if {autovectorize_declines_if('float16_t')}"
_DESCS = {d["name"]: d for d in load_all_descriptors(str(find_descriptors_dir()))}


def _generate(name: str, numerics: str, tmp_path: Path, overrides: dict | None = None):
    desc = {**copy.deepcopy(_DESCS[name]), **(overrides or {})}
    op = get_op_map()[desc["operator"]](desc, SEED, target_cpu="cortex-m55")
    op.kernel_numerics = numerics
    out = tmp_path / f"{name}_{numerics}"
    out.mkdir()
    op.generate_c_files(out)
    return op, "\n".join(p.read_text() for p in out.glob("*.c"))


def _f16(operator: str, predicate=lambda d: True) -> str:
    for name, desc in _DESCS.items():
        if (desc["operator"] == operator and str(desc.get("activation_dtype", "")).upper() == "FP16"
                and "comparison" not in desc and predicate(desc)):
            return name
    raise AssertionError(f"no float16 {operator} descriptor without a stated comparison")


def _branches(source: str):
    """(scalar, helium) tolerance pairs of a routed call site."""
    start = source.index(_SCALAR_IF)
    scalar_part, rest = source[start:].split("#else", 1)
    helium_part = rest.split("#endif", 1)[0]
    (scalar,), (helium,) = _CALL.findall(scalar_part), _CALL.findall(helium_part)
    return tuple(map(float, scalar)), tuple(map(float, helium))


@pytest.mark.parametrize("name", [
    "fully_connected_float_k1024_n5_f16",
    "convolve_float_direct_fold_c20_k5_oc5_f16",
    _f16("DepthwiseConv"),
])
def test_bounded_case_takes_the_float32_bound_on_the_scalar_fallback(name, tmp_path: Path) -> None:
    op, source = _generate(name, "bounded", tmp_path)
    (s_atol, s_rtol), (h_atol, h_rtol) = _branches(source)
    golden = op.reference.output()
    # The fallback's tolerance tells zeros from the golden; the Helium route's float16 one is far wider.
    assert kf.zero_output_pass_fraction(golden, s_atol, s_rtol) < kf.ZERO_OUTPUT_PASS_LIMIT
    assert s_atol < h_atol and s_rtol == h_rtol
    # The float32 accumulation bound, over the float16 defaults.
    d_atol, d_rtol = kf.PYTORCH_TOLERANCE[np.dtype(np.float16)]
    assert s_rtol == pytest.approx(d_rtol + float(np.finfo(np.float16).eps), rel=1e-6)
    assert s_atol > d_atol


def test_fully_connected_k1024_fallback_bound_is_the_float32_sum_bound(tmp_path: Path) -> None:
    op, source = _generate("fully_connected_float_k1024_n5_f16", "bounded", tmp_path)
    (s_atol, _), (h_atol, _) = _branches(source)
    magnitude = conv_reference.operand_magnitude(op.reference)
    k = 1024 + int(bool(_DESCS["fully_connected_float_k1024_n5_f16"].get("use_bias", True)))
    f32_atol, _ = kf.float32_accumulation_bound(magnitude, k, np.float16)
    f16_atol, _ = kf.linear_bound(magnitude, k, np.float16)
    default_atol = kf.PYTORCH_TOLERANCE[np.dtype(np.float16)][0]
    assert s_atol == pytest.approx(default_atol + f32_atol, rel=1e-6)
    assert h_atol == pytest.approx(default_atol + f16_atol, rel=1e-6)


def test_shipped_helium_case_has_one_comparison(tmp_path: Path) -> None:
    _, source = _generate("fully_connected_float_k1024_n5_f16", "shipped", tmp_path)
    assert len(_CALL.findall(source)) == 1


def test_float16_accumulating_fallbacks_keep_one_comparison(tmp_path: Path) -> None:
    # arm_transpose_conv_f16 accumulates in float16 on every build.
    _, source = _generate(_f16("TransposeConv"), "bounded", tmp_path)
    assert len(_CALL.findall(source)) == 1


@pytest.mark.parametrize("adj_x, adj_y, routed", [(False, True, True), (False, False, False), (True, True, False),
                                                   (True, False, False)])
def test_batch_matmul_routes_only_the_float32_nt_t_fallback(adj_x, adj_y, routed, tmp_path: Path) -> None:
    name = _f16("BatchMatMul")
    m, k, n = 3, 37, 5
    lhs = [1, k, m] if adj_x else [1, m, k]
    rhs = [1, n, k] if adj_y else [1, k, n]
    _, source = _generate(name, "bounded", tmp_path, {"adj_x": adj_x, "adj_y": adj_y, "input_1_shape": lhs,
                                                      "input_2_shape": rhs})
    assert len(_CALL.findall(source)) == (2 if routed else 1)


def test_stated_comparison_is_not_routed(tmp_path: Path) -> None:
    name = "fully_connected_float_k1024_n5_f16"
    _, source = _generate(name, "bounded", tmp_path, {"comparison": {"atol": 1e-5, "rtol": 1e-3}})
    assert _CALL.findall(source) == [("1e-05", "0.001")]


# ------------------------------------------------------------------- the zero-output guard

def test_zero_output_pass_fraction_counts_nonzero_finite_lanes() -> None:
    g = np.array([0.0, 1.0, -2.0, 4.0, np.nan, np.inf], np.float64)
    assert kf.zero_output_pass_fraction(g, 1.0, 0.0) == pytest.approx(1 / 3)
    assert kf.zero_output_pass_fraction(g, 0.0, 0.0) == 0.0
    assert kf.zero_output_pass_fraction(np.zeros(4), 10.0, 0.5) == 0.0
    assert kf.zero_output_pass_fraction(np.array([np.nan]), 10.0, 0.0) == 0.0
    # rtol >= 1 passes every lane whatever the atol.
    assert kf.zero_output_pass_fraction(g, 0.0, 1.0) == 1.0


def test_check_discriminating_refuses_a_loose_tolerance() -> None:
    g = np.array([0.5, -0.25, 1.0, 2.0])
    kf.check_discriminating("case", g, 0.2, 0.0)              # 0 of 4 lanes
    kf.check_discriminating("case", g, 0.3, 0.0)              # 1 of 4: below the limit
    with pytest.raises(kf.LooseToleranceError, match="50%"):
        kf.check_discriminating("case", g, 0.5, 0.0)          # exactly at the limit
    with pytest.raises(kf.LooseToleranceError):
        kf.check_discriminating("case", g, 0.0, 1.0)
    for atol, rtol in ((np.inf, 0.0), (np.nan, 0.0), (-1.0, 0.0), (0.0, -1e-3)):
        with pytest.raises(kf.LooseToleranceError, match="finite and non-negative"):
            kf.check_discriminating("case", g, atol, rtol)


def test_generation_refuses_a_fallback_bound_that_passes_zeros(tmp_path: Path, monkeypatch) -> None:
    loose = lambda magnitude, k, dtype: (1e3, 0.0)  # noqa: E731
    monkeypatch.setattr(kf, "float32_accumulation_bound", loose)
    with pytest.raises(kf.LooseToleranceError, match="float32 scalar fallback"):
        _generate("fully_connected_float_k1024_n5_f16", "bounded", tmp_path)


def test_generation_refuses_a_float32_bound_that_passes_zeros(tmp_path: Path, monkeypatch) -> None:
    name = next(n for n, d in _DESCS.items() if d["operator"] == "FullyConnected"
                and str(d.get("activation_dtype", "")).upper() == "FP32" and "comparison" not in d)
    monkeypatch.setattr(kf, "linear_bound", lambda magnitude, k, dtype: (1e3, 0.0))
    with pytest.raises(kf.LooseToleranceError):
        _generate(name, "bounded", tmp_path)


def test_a_custom_validation_block_cannot_drop_the_scalar_route(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace

    from helia_core_tester.generation import conformance
    from helia_core_tester.generation.harness import HarnessError

    real = conformance.apply
    monkeypatch.setattr(conformance, "apply",
                        lambda pool, *a, **k: replace(real(pool, *a, **k), validation="    /* custom */"))
    with pytest.raises(HarnessError, match="scalar-route tolerance"):
        _generate("fully_connected_float_k1024_n5_f16", "bounded", tmp_path)


# ------------------------------------------------------------------- the hardware bridge

@pytest.mark.parametrize("cpu, branch", [("cortex-m55", "helium"), ("cortex-m55-dsp", "scalar")])
def test_bridge_takes_the_branch_the_board_firmware_compiles(cpu, branch, tmp_path: Path) -> None:
    from helia_core_tester.hardware import generated_test_bridge as bridge

    _, source = _generate("fully_connected_float_k1024_n5_f16", "bounded", tmp_path)
    scalar, helium = _branches(source)
    want = {"scalar": scalar, "helium": helium}[branch]
    case = next(tmp_path.iterdir())
    resolved = {"mode": "float", "atol": 1.0, "rtol": 1.0}
    got = bridge._emitted_float_comparison(case, resolved, cpu)
    assert (got["atol"], got["rtol"]) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("cpu, match", [(None, "needs the board CPU"), ("cortex-m99", "Unsupported CPU")])
def test_bridge_refuses_a_routed_validation_it_cannot_resolve(cpu, match, tmp_path: Path) -> None:
    from helia_core_tester.hardware import generated_test_bridge as bridge

    _generate("fully_connected_float_k1024_n5_f16", "bounded", tmp_path)
    with pytest.raises(ValueError, match=match):
        bridge._emitted_float_comparison(next(tmp_path.iterdir()), {"mode": "float", "atol": 1.0, "rtol": 1.0}, cpu)


def test_bridge_leaves_an_unrouted_source_alone() -> None:
    from helia_core_tester.hardware import generated_test_bridge as bridge

    source = "#if !defined(ARM_MATH_MVEI)\n    a();\n#else\n    b();\n#endif\n"
    assert bridge._board_float_route(source, None) == source


@pytest.mark.parametrize("cpu, kept", [("cortex-m55", "0.5f"), ("cortex-m55-dsp", "0.25f")])
def test_bridge_reduces_a_routed_mask_to_one_definition_and_call(cpu, kept) -> None:
    from helia_core_tester.hardware import generated_test_bridge as bridge

    def masked(atol: str) -> str:
        return ("    static const uint8_t c_expected_mask[] = {\n0, 1\n    };\n"
                f"    HELIA_VALIDATE_FLOATS_MASKED(\n        c_output,\n        c_expected_output,\n"
                f"        c_expected_mask,\n        2,\n        {atol},\n        0.001f,\n        20,\n        failures\n    );\n")
    source = (f"    HELIA_VALIDATE_STATUS(\"c\", status);\n\n{_SCALAR_IF}\n{masked('0.25f')}#else\n"
              f"{masked('0.5f')}#endif\n    HELIA_VALIDATE_RETURN_FAILURES(failures);\n")
    out = bridge._board_float_route(source, cpu)
    assert out.count("HELIA_VALIDATE_FLOATS_MASKED(") == 1 and out.count("c_expected_mask[] =") == 1
    assert kept in out and "#if" not in out and "#else" not in out and "#endif" not in out
    assert out.endswith("    HELIA_VALIDATE_RETURN_FAILURES(failures);\n")
