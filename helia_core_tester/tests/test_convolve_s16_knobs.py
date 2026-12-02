"""The random-shape s16 convolution knobs on the C reference: positive weights, a real bias range, int64 biases
beyond int32 and a minimum effective scale."""

from __future__ import annotations

import numpy as np
import pytest

from helia_core_tester.generation import random_shapes as rs
from helia_core_tester.generation.ops.ConvolutionFunctions.convolve import OpConvolve

CPU = "cortex-m55"


def _edge(edge: str) -> dict:
    for seed in (0, 1, 7, 12345):
        for case in rs.sample_cases(12, seed, ops=(("Convolve", "S16"),)):
            if case.get("edge") == edge:
                return case
    raise AssertionError(f"no {edge} draw")


def _generate(desc: dict, tmp_path):
    op = OpConvolve(dict(desc), seed=3, target_cpu=CPU)
    op.generate_c_files(tmp_path)
    return op.reference


def test_int64_edge_draws_positive_weights_and_wide_bias(tmp_path) -> None:
    desc = _edge("int64")
    call = _generate(desc, tmp_path)
    assert (call.inputs["filter"] >= 0).all()
    bias = call.inputs["bias"]
    lo, hi = desc["wide_bias"]
    assert bias.dtype == np.int64 and (np.abs(bias) >= lo).all() and (np.abs(bias) <= hi).all()
    assert np.abs(bias).max() > 2 ** 31 - 1
    # The widened output scale keeps every reachable accumulator off the int16 rails.
    output = call.output()
    assert np.abs(output.astype(np.int64)).max() < 32767


def test_requant_edge_sets_the_minimum_effective_scale(tmp_path) -> None:
    desc = _edge("requant")
    call = _generate(desc, tmp_path)
    in_scale, out_scale = call.quant["input"]["scale"], call.quant["output"]["scale"]
    smallest = in_scale * min(call.quant["filter_scales"]) / out_scale
    assert smallest == pytest.approx(desc["min_effective_scale"], rel=1e-6)
    lo, hi = desc["bias_range"]
    real = call.inputs["bias"] * in_scale * np.asarray(call.quant["filter_scales"])
    assert (real >= lo * (1 + 1e-6) - 1e-12).all() and (real <= hi * (1 + 1e-6) + 1e-12).all()


@pytest.mark.parametrize("edit", [{"use_bias": False}, {"bias_dtype": "S32"}])
def test_wide_bias_needs_an_int64_bias(edit, tmp_path) -> None:
    with pytest.raises(ValueError, match="wide_bias needs an s16 case with an int64 bias"):
        _generate({**_edge("int64"), **edit}, tmp_path)


def test_clamp_codes_with_a_fused_relu6_generate(tmp_path) -> None:
    desc = {**_edge("clamp"), "activation": "RELU6", "activation_min": 15094, "activation_max": 26250}
    call = _generate(desc, tmp_path)
    assert (call.params["activation_min"], call.params["activation_max"]) == (15094, 26250)
