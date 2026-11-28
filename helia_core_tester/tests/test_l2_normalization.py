"""Exercise the public generator, including last-axis and near-zero semantics."""
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.ops.BasicMathFunctions import l2_normalization
from helia_core_tester.generation.test_ops import generate_test


CASES = load_descriptor(str(Path(__file__).resolve().parents[2] / "assets" / "descriptors" /
                            "BasicMathFunctions" / "l2_normalization_f32.yaml"))


@pytest.mark.parametrize("desc", CASES, ids=lambda d: d["name"])
def test_l2_reference(desc, tmp_path, monkeypatch):
    references = []
    original = l2_normalization.load_builtin_reference

    def capture(path):
        references.append(original(path))
        return references[-1]

    monkeypatch.setattr(l2_normalization, "load_builtin_reference", capture)
    generate_test(desc, str(tmp_path))
    model, = references
    values = model.get_tensor(model.get_input_details()[0]["index"])
    expected = model.get_tensor(model.get_output_details()[0]["index"])
    norm = np.sqrt(np.sum(values.astype(np.float64) ** 2, axis=-1, keepdims=True))
    np.testing.assert_allclose(expected, values / np.maximum(norm, 1e-6), atol=1.5e-7, rtol=0)
    if desc["hint"]["pattern"] == "epsilon":
        np.testing.assert_array_equal(expected[:, -1], [0, -0.25, 1, -1])
    assert desc["required_kernel_symbols"] == ["arm_nn_l2_normalization_f32"]
    source, = tmp_path.rglob("*_l2_normalization.c")
    assert f'arm_nn_l2_normalization_f32({desc["name"]}_input, {values.size // values.shape[-1]}, {values.shape[-1]},' in source.read_text()


@pytest.mark.parametrize("shape", [[], [0], [2, -1], [1, 1, 1, 1, 1], [2**16, 2**13]])
def test_invalid_l2_geometry_fails_before_allocation(shape, tmp_path):
    desc = {**CASES[0], "input_shape": shape}
    with pytest.raises(ValueError, match="dimensions|INT32_MAX"):
        generate_test(desc, str(tmp_path))
    assert not list(tmp_path.rglob("*.tflite"))
