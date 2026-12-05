"""L2Normalization through the public generator: last-axis rows, the 1e-6 floor, and the derived bound."""
import re
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.ops.BasicMathFunctions.l2_normalization import OpL2Normalization, l2_input, \
    l2_relative_bound
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.test_ops import generate_test

CASES = load_descriptor(str(Path(__file__).resolve().parents[2] / "assets" / "descriptors" /
                            "BasicMathFunctions" / "l2_norm_float.yaml"))


def _floats(text: str, name: str) -> np.ndarray:
    body = text.split(f"{name}[] = {{", 1)[1].split("};", 1)[0]
    return np.array([float(t.strip().rstrip("f")) for t in body.split(",") if t.strip()], dtype=np.float32)


@pytest.mark.parametrize("desc", CASES, ids=lambda d: d["name"])
def test_l2_reference(desc, tmp_path):
    generate_test(desc, str(tmp_path))
    name, shape = desc["name"], desc["input_shape"]
    header = next(tmp_path.rglob("*_l2_normalization.h")).read_text()
    source = next(tmp_path.rglob("*_l2_normalization.c")).read_text()
    values = _floats(header, f"{name}_input").reshape(shape)
    expected = _floats(header, f"{name}_expected_output").reshape(shape)
    norm = np.sqrt(np.sum(values.astype(np.float64) ** 2, axis=-1, keepdims=True))
    np.testing.assert_allclose(expected, values / np.maximum(norm, np.float32(1e-6)), atol=1.5e-7, rtol=0)
    if desc["hint"]["pattern"] == "epsilon":
        np.testing.assert_array_equal(expected.reshape(-1, shape[-1])[:, -1], [0, -0.25, 1, -1])
    assert desc["required_kernel_symbols"] == ["arm_nn_l2_normalization_f32"]
    rows = values.size // shape[-1]
    assert re.search(rf"arm_nn_l2_normalization_f32\(\s*input, /\* input \*/\s*{rows}, /\* num_rows \*/\s*"
                     rf"{shape[-1]}, /\* row_size \*/\s*output /\* output \*/", source)
    tolerance = re.search(r"HELIA_VALIDATE_OUTPUTS\((?:[^,]*,){5}\s*([^,]+)f,\s*([^,]+)f,", source)
    atol, rtol = float(tolerance[1]), float(tolerance[2])
    if "comparison" in desc:
        # A stated comparison only tightens.
        assert (atol, rtol) == (desc["comparison"]["atol"], desc["comparison"]["rtol"])
    else:
        # The shipped golden is the kernel's own arithmetic: assert_close's rtol, and no absolute slack.
        assert (atol, rtol) == (0.0, pytest.approx(1.3e-6))


def test_reference_matches_the_definition_on_hard_rows():
    data = np.array([[0.0, 0.0, 0.0], [3e-7, -4e-7, 0.0], [1e30, 1e30, -1e30], [np.nan, 1.0, 2.0],
                     [np.inf, 1.0, -2.0], [5e-7, 0.0, 0.0]], dtype=np.float32)
    out = ReferenceCall("l2_normalization_f32", {"unused": 0}, {"input": data}, {"output": data.shape}).output()
    np.testing.assert_array_equal(out[0], [0.0, 0.0, 0.0])
    # Below the floor the row is scaled by 1e6, not normalized.
    np.testing.assert_allclose(out[1], np.float32([3e-7, -4e-7, 0.0]) / np.float32(1e-6), rtol=1e-7)
    # Exact binary64 norm: no float32 overflow.
    np.testing.assert_allclose(out[2], np.array([1, 1, -1]) / np.sqrt(3), rtol=1e-7)
    assert np.isnan(out[3]).all()
    assert np.isnan(out[4, 0]) and list(out[4, 1:]) == [0.0, -0.0] and np.signbit(out[4, 2])
    assert out[5, 0] == np.float32(5e-7) / np.float32(1e-6)


@pytest.mark.parametrize("shape", [[], [0], [2, -1], [1, 1, 1, 1, 1], [2**16, 2**13]])
def test_invalid_l2_geometry_fails_before_writing(shape, tmp_path):
    op = OpL2Normalization({**CASES[0], "input_shape": shape}, seed=0, target_cpu="cortex-m55")
    with pytest.raises(ValueError, match="dimensions|INT32_MAX"):
        op.generate_c_files(tmp_path)
    assert not list(tmp_path.rglob("*.c"))


@pytest.mark.parametrize("edit, match", [
    ({"tensor_dtypes": {"input": "FP16", "output": "FP16"}}, "FP32"),
    ({"activation": "RELU"}, "activation NONE"),
])
def test_invalid_descriptors_are_refused(edit, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        OpL2Normalization({**CASES[0], **edit}, seed=0, target_cpu="cortex-m55").generate_c_files(tmp_path)


def test_bound_and_pattern_edges():
    assert l2_relative_bound(1) == pytest.approx(4.5 * 2.0 ** -24)
    with pytest.raises(ValueError, match="positive"):
        l2_relative_bound(0)
    with pytest.raises(ValueError, match="pattern"):
        l2_input("ramp", (2, 3), np.random.default_rng(0))
