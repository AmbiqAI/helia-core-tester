"""Boolean mask goldens, suite routing, kernel gates and the C reference entries."""

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.ops.ComparisonFunctions.bool_mask import OpBoolMask, bool_mask_input
from helia_core_tester.generation.reference.bindings import ReferenceKernelError
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.test_ops import generate_test, should_run_test

ROOT = Path(__file__).resolve().parents[2]
DESCRIPTORS = ROOT / "assets/descriptors/ComparisonFunctions"
CASES = [case for stem in ("cast_bool", "cast_bool_float", "count_true")
         for case in load_descriptor(str(DESCRIPTORS / f"{stem}.yaml"))]


def _literals(header, name):
    match = re.search(rf"{name}\[\] = \{{([^}}]*)\}};", header)
    assert match is not None
    return [token.strip() for token in match[1].split(",") if token.strip()]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_bool_mask_goldens(case, tmp_path):
    name = case["name"]
    floating = case["tensor_dtypes"]["output"] == "FP32"
    reduction = case["operator"] == "CountTrue"
    symbol = "arm_nn_count_true" if reduction else f"arm_nn_cast_bool_{'f32' if floating else 's32'}"
    assert case["required_kernel_symbols"] == [symbol]
    assert should_run_test(case, {"suite": "int", "dtype": "s32"}) == (not floating)
    assert should_run_test(case, {"suite": "float", "float_precision": "f32", "dtype": "FP32"}) == floating
    assert not should_run_test(case, {"suite": "float", "float_precision": "f16"})
    generate_test(case, str(tmp_path))
    header = next(tmp_path.rglob("*_bool_mask.h")).read_text()
    source = next(tmp_path.rglob("*_bool_mask.c")).read_text()
    tokens = _literals(header, f"{name}_input")
    assert set(tokens) <= {"true", "false"}
    mask = np.array([token == "true" for token in tokens])
    assert mask.shape == tuple(case["input_shape"])
    if case["hint"]["pattern"] == "mixed":
        assert mask.any() and not mask.all() and not mask[0] and mask[-1]
    else:
        assert np.all(mask == (case["hint"]["pattern"] == "all_true"))
    expected = np.array([np.count_nonzero(mask)], np.int32) if reduction else \
        mask.astype(np.float32 if floating else np.int32)
    emitted = _literals(header, f"{name}_expected_output")
    assert np.array([token.removesuffix("f") for token in emitted], dtype=expected.dtype).tobytes() == expected.tobytes()
    assert f"{symbol}(\n        input, /* input */\n        output, /* output */\n        {mask.size} /* count */" in source
    for bad in ("NULL, " + name + "_output, 1", name + "_input, NULL, 1", name + "_output, 0)", name + "_output, -1)"):
        assert bad in source


@pytest.mark.parametrize("entry, dtype", [("cast_bool_s32", np.int32), ("cast_bool_f32", np.float32)])
def test_reference_cast_is_zero_or_one_with_positive_zero(entry, dtype):
    # Any nonzero byte is true.
    data = np.array([0, 1, 2, 255, 0], dtype=np.uint8)
    out = ReferenceCall(entry, {"unused": 0}, {"input": data}, {"output": data.shape}).output()
    assert out.dtype == dtype and list(out) == [0, 1, 1, 1, 0]
    assert not np.signbit(out).any()


def test_reference_count_refuses_a_wider_output():
    data = np.ones(5, np.uint8)
    assert ReferenceCall("count_true", {"unused": 0}, {"input": data}, {"output": (1,)}).output().tolist() == [5]
    with pytest.raises(ReferenceKernelError, match="E_SHAPE"):
        ReferenceCall("count_true", {"unused": 0}, {"input": data}, {"output": (2,)}).output()


def test_reference_refuses_a_non_bool_input():
    with pytest.raises(TypeError, match="bool"):
        ReferenceCall("cast_bool_s32", {"unused": 0}, {"input": np.ones(3, np.int8)}, {"output": (3,)})


@pytest.mark.parametrize("edit, match", [
    ({"tensor_dtypes": {"input": "S8", "output": "S32"}}, "BOOL input"),
    ({"tensor_dtypes": {"input": "BOOL", "output": "FP16"}}, "BOOL input"),
    ({"input_shape": [2, 3]}, "one positive row"),
    ({"input_shape": [0]}, "one positive row"),
    ({"input_shape": [2 ** 29]}, "INT32_MAX"),
    ({"activation": "RELU"}, "activation NONE"),
])
def test_invalid_descriptors_are_refused(edit, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        OpBoolMask({**CASES[0], **edit}, seed=0, target_cpu="cortex-m55").generate_c_files(tmp_path)
    assert not list(tmp_path.rglob("*.c"))


def test_count_true_takes_no_float_output(tmp_path):
    case = next(c for c in CASES if c["operator"] == "CountTrue")
    with pytest.raises(ValueError, match="S32 output"):
        OpBoolMask({**case, "tensor_dtypes": {"input": "BOOL", "output": "FP32"}}, seed=0,
                   target_cpu="cortex-m55").generate_c_files(tmp_path)


def test_unknown_pattern_is_refused():
    with pytest.raises(ValueError, match="pattern"):
        bool_mask_input("striped", 4, np.random.default_rng(0))


_FLOAT_MASK_STUB = """#include <stdbool.h>
#include "arm_nnfunctions.h"
arm_cmsis_nn_status arm_nn_cast_bool_f32(const bool *input, float32_t *output, int32_t count) {
    if (input == NULL || output == NULL || count <= 0) {
#if FAULT == 3
        if (output != NULL) output[0] = 0.5f;
#endif
        return ARM_CMSIS_NN_ARG_ERROR;
    }
    for (int32_t i = 0; i < count; ++i) {
        output[i] = input[i] ? 1.0f : 0.0f;
    }
#if FAULT == 1
    for (int32_t i = 0; i < count; ++i) if (!input[i]) { output[i] = -0.0f; break; }
#elif FAULT == 2
    output[count - 1] = input[count - 1] ? 0.0f : 1.0f;
#endif
    return ARM_CMSIS_NN_SUCCESS;
}
"""


@pytest.mark.parametrize("fault, should_fail", [(0, False), (1, True), (2, True), (3, True)],
                         ids=["faithful", "negative-zero-false", "wrong-last-lane", "writes-during-refusal"])
def test_float_mask_harness_checks_representation_and_refusals(fault, should_fail, tmp_path):
    """The float cast compares object representations (a false of -0.0f fails) and checks the refusals
    against the output the run wrote rather than the golden, so record mode can capture it."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("host C compiler required")
    case = next(c for c in CASES if c["tensor_dtypes"]["output"] == "FP32")
    generate_test(case, str(tmp_path))
    source = next(tmp_path.rglob("*_bool_mask.c"))
    text = source.read_text()
    assert f"HELIA_VALIDATE_FLOAT_REPRESENTATION({case['name']}_output, {case['name']}_expected_output," in text
    assert "(const unsigned char *)" not in text
    assert f"memcmp({case['name']}_output, {case['name']}_expected_output" not in text
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "arm_nnfunctions.h").write_text(
        "#pragma once\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n"
        "typedef float float32_t;\n"
        "typedef enum { ARM_CMSIS_NN_SUCCESS = 0, ARM_CMSIS_NN_ARG_ERROR = -1, ARM_CMSIS_NN_NO_IMPL_ERROR = -2 }"
        " arm_cmsis_nn_status;\n"
        "arm_cmsis_nn_status arm_nn_cast_bool_f32(const bool *input, float32_t *output, int32_t count);\n")
    (stubs / "arm_nn_types.h").write_text("#pragma once\n")
    (stubs / "kernel.c").write_text(_FLOAT_MASK_STUB)
    (stubs / "runtime.c").write_text(
        "#define helia_test_finish helia_test_finish_on_target\n"
        f'#include "{ROOT / "src" / "test_runtime" / "helia_test_runtime.c"}"\n'
        "#undef helia_test_finish\n#include <stdlib.h>\n"
        "void helia_test_finish(int32_t n) { exit(n != 0); }\n")
    binary = tmp_path / "probe"
    subprocess.run(
        [cc, "-std=c11", "-O2", f"-DFAULT={fault}", "-I", str(stubs), "-I", str(source.parent / "includes"),
         "-I", str(ROOT / "src"), str(source), str(stubs / "runtime.c"), str(stubs / "kernel.c"), "-o", str(binary)],
        check=True, capture_output=True, text=True)
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    assert run.returncode == (1 if should_fail else 0), run.stdout + run.stderr
