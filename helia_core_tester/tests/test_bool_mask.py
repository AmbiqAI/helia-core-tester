"""Boolean mask goldens, suite routing, kernel gates and the C reference entries."""

import re
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.ops.ComparisonFunctions.bool_mask import OpBoolMask, bool_mask_input
from helia_core_tester.generation.reference.bindings import ReferenceKernelError
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.test_ops import generate_test, should_run_test

DESCRIPTORS = Path(__file__).resolve().parents[2] / "assets/descriptors/ComparisonFunctions"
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
