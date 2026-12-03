"""SinCos: two ordered outputs from one angle tensor, C reference goldens rounded once from binary64."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.ops.BasicMathFunctions.sincos import OpSinCos, sincos_angles
from helia_core_tester.generation.reference.bindings import ReferenceKernelError
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.test_ops import generate_test

CASES = load_descriptor(str(Path(__file__).resolve().parents[2] / "assets/descriptors/BasicMathFunctions/sincos_float.yaml"))


def _emitted(header: str, name: str, dtype) -> np.ndarray:
    match = re.search(rf"static const float(?:16|32)_t {name}\[\] = \{{([^}}]*)\}};", header)
    assert match is not None, name
    tokens = match[1].replace("(float16_t)", "").replace("f", "").strip().rstrip(",").split(",")
    return np.array([float(token) for token in tokens], dtype=dtype)


@pytest.mark.parametrize("desc", CASES, ids=lambda d: d["name"])
def test_sincos_outputs(desc, tmp_path):
    generate_test(desc, str(tmp_path))
    half = desc["tensor_dtypes"]["input"] == "FP16"
    dtype = np.float16 if half else np.float32
    symbol = "arm_nn_sincos_f16" if half else "arm_nn_sincos_f32"
    assert desc["required_kernel_symbols"] == [symbol]
    name = desc["name"]
    header = next(tmp_path.rglob("*_sincos.h")).read_text()
    source = next(tmp_path.rglob("*_sincos.c")).read_text()
    angles = _emitted(header, f"{name}_input", dtype)
    for output, fn in (("sine", np.sin), ("cosine", np.cos)):
        emitted = _emitted(header, f"{name}_expected_{output}", dtype)
        # Each golden is the binary64 value rounded once (numpy's libm agrees to the last binary32/binary16 bit
        # on these angles).
        np.testing.assert_array_equal(emitted.view(np.uint16 if half else np.uint32),
                                      fn(angles.astype(np.float64)).astype(dtype).view(np.uint16 if half else np.uint32))
    assert re.search(rf"{symbol}\(\s*input, /\* input \*/\s*output, /\* sine \*/\s*{name}_cosine, /\* cosine \*/",
                     source)
    metadata = json.loads(next(tmp_path.rglob("*_sincos.sidecar.json")).read_text())
    assert metadata["kernel_fn"] == symbol
    assert f"&{name}_input[i], sizeof(float{'16' if half else '32'}_t)" in source
    if half:
        assert source.count("HELIA_VALIDATE_FLOAT_BITS(") == 2
        assert "HELIA_VALIDATE_OUTPUTS(" not in source
    else:
        # The descriptor's comparison only tightens assert_close.
        assert source.count("0.0f, 1.6e-07f, 20, failures);") == 2
    if desc["hint"]["pattern"] == "mixed":
        assert np.signbit(angles[1]) and angles[1] == 0


@pytest.mark.parametrize("half", [False, True])
def test_reference_keeps_signed_zero_and_refuses_nonfinite_angles_as_nan(half):
    dtype = np.float16 if half else np.float32
    angles = np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=dtype)
    out = ReferenceCall(f"sincos_{'f16' if half else 'f32'}", {"unused": 0}, {"input": angles},
                        {"sine": angles.shape, "cosine": angles.shape}).run()
    assert list(np.signbit(out["sine"][:2])) == [False, True]
    assert list(out["cosine"][:2]) == [1.0, 1.0]
    assert np.isnan(out["sine"][2:]).all() and np.isnan(out["cosine"][2:]).all()


@pytest.mark.parametrize("shapes", [{"sine": (4,), "cosine": (3,)}, {"sine": (3,), "cosine": (1, 3)}])
def test_reference_refuses_mismatched_outputs(shapes):
    with pytest.raises(ReferenceKernelError, match="E_SHAPE"):
        ReferenceCall("sincos_f32", {"unused": 0}, {"input": np.zeros(3, np.float32)}, shapes).run()


@pytest.mark.parametrize("edit, match", [
    ({"tensor_dtypes": {"input": "FP32", "output": "FP16"}}, "matching FP32 or FP16"),
    ({"tensor_dtypes": {"input": "S8", "output": "S8"}}, "matching FP32 or FP16"),
    ({"input_shape": []}, "positive dimensions"),
    ({"input_shape": [0]}, "positive dimensions"),
    ({"input_shape": [2 ** 16, 2 ** 13]}, "INT32_MAX"),
    ({"activation": "RELU"}, "activation NONE"),
])
def test_invalid_descriptors_are_refused(edit, match, tmp_path):
    op = OpSinCos({**CASES[0], **edit}, seed=0, target_cpu="cortex-m55")
    with pytest.raises(ValueError, match=match):
        op.generate_c_files(tmp_path)
    assert not list(tmp_path.rglob("*.c"))


def test_unknown_pattern_is_refused():
    with pytest.raises(ValueError, match="pattern"):
        sincos_angles("ramp", 4, False)
