"""The reference artifact must retain two ordered outputs from one angle tensor."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.ops.BasicMathFunctions import sincos
from helia_core_tester.generation.test_ops import generate_test


CASES = load_descriptor(str(Path(__file__).resolve().parents[2] / "assets/descriptors/BasicMathFunctions/sincos_float.yaml"))


@pytest.mark.parametrize("desc", CASES, ids=lambda d: d["name"])
def test_sincos_outputs(desc, tmp_path, monkeypatch):
    references = []
    load = sincos.load_builtin_reference

    def capture(path):
        references.append(load(path))
        return references[-1]

    monkeypatch.setattr(sincos, "load_builtin_reference", capture)
    generate_test(desc, str(tmp_path))
    reference, = references
    angles = reference.get_tensor(reference.get_input_details()[0]["index"]).astype(np.float64)
    half = desc["tensor_dtypes"]["input"] == "FP16"
    symbol = "arm_nn_sincos_f16" if half else "arm_nn_sincos_f32"
    if half:
        np.testing.assert_array_equal(angles, angles.astype(np.float16).astype(np.float64))
    outputs = reference.get_output_details()
    assert [out["name"] for out in outputs] == ["sine", "cosine"]
    for out, fn in zip(outputs, [np.sin, np.cos]):
        np.testing.assert_array_max_ulp(reference.get_tensor(out["index"]), fn(angles).astype(np.float32), maxulp=1)
    source, = tmp_path.rglob("*_sincos.c")
    assert desc["required_kernel_symbols"] == [symbol]
    for name in ["sine", "cosine"]:
        assert f'{desc["name"]}_expected_{name}' in source.read_text()
    sidecar, = tmp_path.rglob("*_sincos.sidecar.json")
    metadata = json.loads(sidecar.read_text())
    assert metadata["kernel_fn"] == symbol
    if half:
        header, = tmp_path.rglob("*_sincos.h")
        arrays = {"input": angles}
        for output in outputs:
            arrays["expected_" + output["name"]] = reference.get_tensor(output["index"])
        for suffix, values in arrays.items():
            declaration = rf'static const float16_t {desc["name"]}_{suffix}\[\] = \{{([^}}]*)\}};'
            match = re.search(declaration, header.read_text())
            assert match is not None, suffix
            tokens = match[1].replace("(float16_t)", "").replace("f", "").strip().rstrip(",").split(",")
            emitted = np.array([float(token) for token in tokens], dtype=np.float16)
            np.testing.assert_array_equal(emitted.view(np.uint16), values.ravel().astype(np.float16).view(np.uint16))
        if desc["hint"]["pattern"] == "mixed":
            assert np.signbit(angles.ravel()[1]) and angles.ravel()[1] == 0
        assert f'&{desc["name"]}_input[i], sizeof(float16_t)' in source.read_text()
        assert metadata["scalars"]["max_ulp"] == 1
        assert source.read_text().count("HELIA_VALIDATE_FLOAT_BITS(") == 2
    assert all(not key.endswith("_array_str") for key in metadata["scalars"])
