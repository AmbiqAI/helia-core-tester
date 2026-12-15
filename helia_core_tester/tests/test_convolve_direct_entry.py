"""Convolve cases that call a named ns-cmsis-nn entry (`entry:`) instead of the wrapper."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from helia_core_tester.generation.io.descriptors import load_all_descriptors
from helia_core_tester.generation.kernel_dispatch import (
    DIRECT_ENTRIES,
    resolve_direct_entry,
)
from helia_core_tester.generation.utils.temp_sizer_probe import missing_header_symbols
from helia_core_tester.generation.test_ops import (
    _required_kernel_symbols,
    generate_test,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONVOLVE_ENTRIES = [name for name, spec in DIRECT_ENTRIES.items() if spec.family == "convolve_s8"]
_CONVOLVE_1X1_ENTRIES = [name for name, spec in DIRECT_ENTRIES.items() if spec.family == "convolve_1x1_s8"]


def _descriptor(name: str) -> dict:
    return next(
        d
        for d in load_all_descriptors(str(_PROJECT_ROOT / "assets" / "descriptors"))
        if d["name"] == name
    )


def _source(name: str, tmp_path: Path, **overrides) -> str:
    generate_test({**_descriptor(name), **overrides}, str(tmp_path))
    case_dir = next(p.parent for p in tmp_path.rglob(f"{name}.tflite"))
    return "".join(p.read_text() for p in case_dir.glob("*.c"))


def test_convolve_entries_resolve_to_the_arm_convolve_s8_family() -> None:
    assert _CONVOLVE_ENTRIES
    for entry in _CONVOLVE_ENTRIES:
        assert resolve_direct_entry("Convolve", entry, "S8", "S8") == {
            "kernel_fn": entry,
            "kernel_get_buffer_size_fn": "arm_convolve_s8_get_buffer_size",
            "entry_family": "convolve_s8",
        }


@pytest.mark.parametrize(
    ("operator", "entry", "act", "message"),
    [
        ("Convolve", "arm_depthwise_conv_s8_opt_3x3", "S8", "Unknown Convolve entry"),
        ("Convolve", "arm_convolve_s8_small_cin", "S16", "s8 convolve entry"),
    ],
)
def test_entries_of_another_operator_or_dtype_are_rejected(
    operator, entry, act, message
) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_direct_entry(operator, entry, act, "S8")


def test_entry_gates_the_case_on_the_checkout() -> None:
    assert _required_kernel_symbols(
        _descriptor("convolve_entry_small_cin3_8x8_k3x3_co16_s8")
    ) == ["arm_convolve_s8_small_cin"]


def test_entry_case_calls_the_entry_with_arm_convolve_s8_arguments(
    tmp_path: Path,
) -> None:
    source = _source("convolve_entry_small_cin3_8x8_k3x3_co16_s8", tmp_path)

    call = re.search(
        r"return (\w+)\(\s*&\w+_ctx,\s*&\w+_weight_sum_ctx,(.*?)\);", source, re.S
    )
    assert call and call.group(1) == "arm_convolve_s8_small_cin"
    assert "NULL,  // upscale_dims" in call.group(2)
    assert re.search(
        r"arm_convolve_s8_get_buffer_size\(\s*&\w+_input_dims,\s*&\w+_filter_dims\s*\)",
        source,
    )
    assert "arm_convolve_weight_sum(" in source
    assert "arm_convolve_wrapper_s8(" not in source


def test_1x1_entries_resolve_to_the_arm_convolve_1x1_s8_fast_family() -> None:
    assert _CONVOLVE_1X1_ENTRIES
    for entry in _CONVOLVE_1X1_ENTRIES:
        assert resolve_direct_entry("Convolve", entry, "S8", "S8") == {
            "kernel_fn": entry,
            "kernel_get_buffer_size_fn": "arm_convolve_1x1_s8_fast_get_buffer_size",
            "entry_family": "convolve_1x1_s8",
        }


def test_1x1_entry_case_calls_the_entry_with_arm_convolve_1x1_s8_fast_arguments(tmp_path: Path) -> None:
    name = "convolve_entry_1x1_short_k_c8_2x4_co16_s8"
    assert _required_kernel_symbols(_descriptor(name)) == ["arm_convolve_1x1_s8_short_k"]
    source = _source(name, tmp_path)

    call = re.search(r"return (\w+)\(\s*&\w+_ctx,\s*&\w+_weight_sum_ctx,(.*?)\);", source, re.S)
    assert call and call.group(1) == "arm_convolve_1x1_s8_short_k"
    # arm_convolve_1x1_s8_fast's arguments: no upscale_dims between the bias and the output dims.
    assert re.search(r"_biases,\s*&\w+_output_dims,", call.group(2))
    assert "upscale_dims" not in source
    assert re.search(r"arm_convolve_1x1_s8_fast_get_buffer_size\(&\w+_input_dims\)", source)
    assert "arm_convolve_weight_sum(" in source
    assert "arm_convolve_wrapper_s8(" not in source


def test_declined_case_checks_the_status_and_an_untouched_output(tmp_path: Path) -> None:
    source = _source("convolve_entry_3x3_c16_declines_stride2_8x8_s8", tmp_path)

    assert "HELIA_GUARD_CHECK_UNTOUCHED(" in source
    assert re.search(
        r"HELIA_VALIDATE_EXPECTED_STATUS\([^;]*ARM_CMSIS_NN_NO_IMPL_ERROR", source
    )
    assert "HELIA_VALIDATE_OUTPUTS(" not in source


@pytest.mark.parametrize(
    "name", ["convolve_small_cin3_8x8_k3x3_co16_s8", "convolve_float_default_f16"]
)
def test_cases_without_an_entry_render_no_entry_code(name: str, tmp_path: Path) -> None:
    source = _source(name, tmp_path)

    assert "upscale_dims" not in source
    assert "HELIA_CMSIS_NN_INT_AUTOVECTORIZE" not in source
    assert "HELIA_GUARD_CHECK_UNTOUCHED(" not in source
    assert "arm_convolve_s8_get_buffer_size(" not in source


def test_entry_with_a_kernel_variant_hint_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not supported with a kernel_variant hint"):
        _source(
            "convolve_entry_small_cin3_8x8_k3x3_co16_s8",
            tmp_path,
            hint={"kernel_variant": "wrapper"},
        )


def test_in_gate_entry_case_expects_a_decline_on_an_autovectorize_build(
    tmp_path: Path,
) -> None:
    source = _source("convolve_entry_small_cin3_8x8_k3x3_co16_s8", tmp_path)

    declined, full = re.search(
        r"#if defined\(HELIA_CMSIS_NN_INT_AUTOVECTORIZE\)(.*?)#else(.*?)#endif",
        source[source.index("_test_case_run(void)") :],
        re.S,
    ).groups()
    assert "true /* the entry declines on this build: poison */" in declined
    declined, full = re.findall(
        r"#if defined\(HELIA_CMSIS_NN_INT_AUTOVECTORIZE\)(.*?)#else(.*?)#endif",
        source,
        re.S,
    )[-1]
    assert (
        "ARM_CMSIS_NN_NO_IMPL_ERROR" in declined
        and "HELIA_GUARD_CHECK_UNTOUCHED(" in declined
    )
    assert "HELIA_VALIDATE_OUTPUTS(" in full and "HELIA_VALIDATE_STATUS(" in full


@pytest.mark.parametrize(
    ("name", "mutation"),
    [
        ("convolve_fault_channel_group_mismatch_f16", "input_dims.c = 9"),
        ("convolve_fault_output_group_mismatch_f16", "output_dims.c = 7;\n    filter_dims.n = output_dims.c;"),
        ("convolve_fault_negative_batch_f16", "output_dims.n = input_dims.n"),
        ("convolve_fault_batch_mismatch_f16", "output_dims.n = 2"),
        ("convolve_fault_packed_grouped_f16", "ARM_NN_WEIGHT_FORMAT_NT_N_PACKED"),
        ("convolve_fault_zero_output_batch_f16", "output_dims.n = 0"),
        ("convolve_fault_oversized_kernel_area_f16", "filter_dims.w = 2"),
        ("convolve_fault_oversized_patch_f16", "filter_dims.h = INT32_MAX / filter_dims.c + 1"),
    ],
)
def test_grouped_f16_contract_faults_render_the_requested_mutation(
    name: str, mutation: str, tmp_path: Path
) -> None:
    source = _source(name, tmp_path)

    assert mutation in source
    assert "arm_convolve_f16(" in source
    expected = _descriptor(name)["expected_status"]
    assert re.search(r"HELIA_VALIDATE_EXPECTED_STATUS\(\s*\"[^\"]+\",\s*status,\s*" + expected, source)
    assert "HELIA_GUARD_CHECK_UNTOUCHED(" in source
    assert "HELIA_VALIDATE_OUTPUTS(" not in source


@pytest.mark.parametrize("dtype", ["S8", "S16", "S4"])
@pytest.mark.parametrize("fault", ["packed_grouped", "output_group_mismatch", "negative_batch", "batch_mismatch",
                                   "zero_output_batch", "oversized_kernel_area", "oversized_patch"])
def test_float_grouped_faults_reject_integer_kernels(dtype, fault):
    from helia_core_tester.generation.ops.ConvolutionFunctions.convolve import OpConvolve
    op = OpConvolve({"operator": "Convolve", "name": "invalid_grouped_fault", "activation_dtype": dtype,
                     "fault": fault}, seed=1, target_cpu="cortex-m55")
    with pytest.raises(ValueError, match="no such grouped-float guard"):
        op._check_fault_reachable(fault, {"kernel_fn": "arm_convolve_wrapper_" + dtype.lower(),
                                         "float_kernel": False})


def test_grouped_fp16_descriptors_require_grouped_core_support():
    grouped = [d for d in load_all_descriptors(str(_PROJECT_ROOT / "assets" / "descriptors"))
               if d["operator"] == "Convolve" and d.get("activation_dtype") == "FP16" and d.get("groups", 1) > 1]
    assert grouped
    for desc in grouped:
        assert "arm_convolve_f16_group_ch_mult_1" in _required_kernel_symbols(desc), desc["name"]
    small_kernel = _descriptor("convolve_float_group_small_kernel_f16")
    assert "arm_convolve_f16_fast_small_kernel" in _required_kernel_symbols(small_kernel)


@pytest.mark.parametrize("fault", ["packed_grouped", "output_group_mismatch"])
def test_group_only_fault_declines_ungrouped_input(fault, tmp_path):
    with pytest.raises(ValueError, match="needs at least two groups"):
        _source(f"convolve_fault_{fault}_f16", tmp_path, groups=1)


def test_grouped_fp32_requires_enabled_public_feature(tmp_path):
    flag = "ARM_NN_HAS_GROUPED_CONV_F32"
    grouped = [d for d in load_all_descriptors(str(_PROJECT_ROOT / "assets" / "descriptors"))
               if d["operator"] == "Convolve" and d.get("activation_dtype") == "FP32" and d.get("groups", 1) > 1]
    assert grouped
    assert all(flag in _required_kernel_symbols(d) for d in grouped)
    header = tmp_path / "Include" / "arm_nnfunctions.h"
    header.parent.mkdir()
    for contents in (f"/* #define {flag} 1 */", f"#define {flag} 0", f"#define {flag}_EXTRA 1"):
        header.write_text(contents)
        assert missing_header_symbols([flag], tmp_path) == [flag]
    header.write_text(f"#define {flag} 1 /* supported */\n")
    assert missing_header_symbols([flag], tmp_path) == []


def test_grouped_fp32_wrapper_scratch_and_empty_contracts(tmp_path):
    name = "convolve_grouped_wrapper_dilated_f32"
    source = _source(name, tmp_path)
    assert f"{name}_ctx.size = sizeof({name}_buffer);" in source
    assert 'HELIA_VALIDATE_SIZER_FITS("arm_convolve_wrapper_f32_get_buffer_size", required_buffer_size, 0)' in source
    assert f"HELIA_GUARD_ARM({name}_buffer, true" in source
    assert "HELIA_GUARD_STAMP_SLACK(" not in source
    assert f'HELIA_GUARD_CHECK_UNTOUCHED({name}_buffer, "Convolve scratch", failures)' in source
    empty = _source("convolve_grouped_fault_empty_output_width_f32", tmp_path)
    assert "output_dims.w = 0;" in empty
    assert "ARM_CMSIS_NN_SUCCESS" in empty and "HELIA_GUARD_CHECK_UNTOUCHED(" in empty


def test_grouped_fp32_direct_passes_null_bias_pair(tmp_path):
    name = "convolve_grouped_direct_channel_tail_f32"
    source = _source(name, tmp_path)
    call = re.search(r"return arm_convolve_direct_nhwc_ohwi_f32\((.*?)\);", source, re.S)
    assert call
    assert re.search(rf"{name}_weights,\s*NULL,\s*NULL,\s*&{name}_output_dims,", call.group(1))


def test_dsp_1x1_entry_resolves_to_its_own_family() -> None:
    assert resolve_direct_entry("Convolve", "arm_convolve_1x1_s8_dsp", "S8", "S8") == {
        "kernel_fn": "arm_convolve_1x1_s8_dsp",
        "kernel_get_buffer_size_fn": "arm_convolve_1x1_s8_dsp_get_buffer_size",
        "entry_family": "convolve_1x1_s8_dsp",
    }


def test_dsp_1x1_entry_case_calls_the_entry_without_weight_sums(tmp_path: Path) -> None:
    name = "convolve_entry_1x1_dsp_c13_1x1_co7_s8"
    assert _required_kernel_symbols(_descriptor(name)) == ["arm_convolve_1x1_s8_dsp"]
    source = _source(name, tmp_path)

    call = re.search(r"return (arm_convolve_1x1_s8_dsp)\(\s*&\w+_ctx,\s*&\w+_conv_params,(.*?)\);", source, re.S)
    assert call and re.search(r"_biases,\s*&\w+_output_dims,", call.group(2))
    assert re.search(r"arm_convolve_1x1_s8_dsp_get_buffer_size\(&\w+_input_dims\)", source)
    assert "weight_sum" not in source
    assert "arm_convolve_wrapper_s8(" not in source
    # The static scratch holds the entry's query: 16 * ceil(13 / 4) + 24 * 32 + 4.
    size = int(re.search(r"_BUFFER_SIZE_MAX (\d+)", source).group(1))
    assert size >= 16 * 4 + 24 * 32 + 4


def test_dsp_1x1_in_gate_case_declines_where_the_library_builds_no_implementation(tmp_path: Path) -> None:
    source = _source("convolve_entry_1x1_dsp_c8_3x5_co16_s8", tmp_path)
    run = source[source.index("_test_case_run(void)"):]

    declined, full = re.findall(r"#if (!defined\(ARM_MATH_DSP\) \|\| defined\(ARM_MATH_MVEI\).*?)\n(.*?)#else(.*?)#endif", run, re.S)[-1][1:]
    assert "ARM_CMSIS_NN_NO_IMPL_ERROR" in declined and "HELIA_GUARD_CHECK_UNTOUCHED(" in declined
    assert "HELIA_VALIDATE_OUTPUTS(" in full and "HELIA_VALIDATE_STATUS(" in full
    assert "HELIA_CMSIS_NN_INT_AUTOVECTORIZE" not in source


def test_dsp_1x1_out_of_gate_case_expects_the_decline_on_every_build(tmp_path: Path) -> None:
    source = _source("convolve_entry_1x1_dsp_declines_c3_4x4_co8_s8", tmp_path)

    assert "#if !defined(ARM_MATH_DSP)" not in source
    assert re.search(r"HELIA_VALIDATE_EXPECTED_STATUS\([^;]*ARM_CMSIS_NN_NO_IMPL_ERROR", source)
    assert "HELIA_VALIDATE_OUTPUTS(" not in source


def test_dsp_1x1_entry_rejects_the_autovectorize_flag(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="drop autovectorize_declines"):
        _source("convolve_entry_1x1_dsp_c8_3x5_co16_s8", tmp_path, autovectorize_declines=True)
