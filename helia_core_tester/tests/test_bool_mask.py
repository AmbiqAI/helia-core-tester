"""Check generated Boolean mask goldens, suite routing, and kernel gates."""

import re
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.test_ops import generate_test, should_run_test
from helia_core_tester.generation.utils.litert_builder import litert
from helia_core_tester.generation.utils.litert_utils import load_builtin_reference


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
    model_path, = tmp_path.rglob("*.tflite")
    model = litert.ModelT.InitFromObj(litert.Model.GetRootAsModel(model_path.read_bytes(), 0))
    builtins = [model.operatorCodes[op.opcodeIndex].builtinCode for op in model.subgraphs[0].operators]
    assert builtins == [litert.BuiltinOperator.CAST] + ([litert.BuiltinOperator.SUM] if reduction else [])
    reference = load_builtin_reference(str(model_path))
    header_path, = tmp_path.rglob("*_bool_mask.h")
    header = header_path.read_text()
    tokens = _literals(header, f"{name}_input")
    assert set(tokens) <= {"true", "false"}
    mask = np.array([token == "true" for token in tokens])
    assert mask.shape == tuple(case["input_shape"])
    if case["hint"]["pattern"] == "mixed":
        assert mask.any() and not mask.all() and mask[-1]
    else:
        assert np.all(mask == (case["hint"]["pattern"] == "all_true"))

    ref_input, = reference.get_input_details()
    ref_output, = reference.get_output_details()
    reference.set_tensor(ref_input["index"], mask)
    reference.invoke()
    actual = reference.get_tensor(ref_output["index"])
    expected = np.int32(np.count_nonzero(mask)) if reduction else mask.astype(np.float32 if floating else np.int32)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()
    emitted = _literals(header, f"{name}_expected_output")
    assert np.array([token.removesuffix("f") for token in emitted], dtype=actual.dtype).tobytes() == actual.tobytes()
