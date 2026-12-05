"""A Helium float16 case with a fused activation generates: the generation-time bound check compares the
emulated route's unclamped sum with the exact sum, so a clamped lane is not mistaken for rounding error."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.core.discovery import find_descriptors_dir
from helia_core_tester.generation.io.descriptors import load_all_descriptors
from helia_core_tester.generation.ops import get_op_map
from helia_core_tester.generation.ops._shared import kernel_faithful as kf

SEED = 500
_RELU6 = {"activation": "RELU6"}
# BatchMatMul has no fused activation; its kernel takes explicit limits, tight enough here to clamp most lanes.
_LIMITS = {"activation_min": -0.25, "activation_max": 0.25}


@pytest.fixture(scope="module")
def f16_cases() -> dict[str, dict]:
    return {d["name"]: d for d in load_all_descriptors(str(find_descriptors_dir()))
            if str(d.get("activation_dtype", "")).upper() == "FP16"}


def _pick(cases: dict[str, dict], operator: str, predicate=lambda d: True) -> dict:
    for desc in cases.values():
        if desc["operator"] == operator and str(desc.get("activation", "NONE")).upper() == "NONE" and predicate(desc):
            return desc
    raise AssertionError(f"no unactivated float16 {operator} descriptor")


def _generate(desc: dict, tmp_path: Path, overrides: dict):
    op = get_op_map()[desc["operator"]]({**copy.deepcopy(desc), **overrides}, SEED, target_cpu="cortex-m55")
    op.kernel_numerics = "shipped"
    out = tmp_path / desc["name"]
    out.mkdir()
    op.generate_c_files(out)
    return op.reference


def _cin1(desc: dict) -> bool:
    return int(desc["input_shape"][-1]) == 1


@pytest.mark.parametrize("operator, predicate, overrides", [
    pytest.param("Convolve", lambda d: True, _RELU6, id="convolve-relu6"),
    pytest.param("DepthwiseConv", lambda d: not _cin1(d), _RELU6, id="depthwise-relu6"),
    pytest.param("DepthwiseConv", _cin1, _RELU6, id="depthwise-cin1-relu6"),
    pytest.param("FullyConnected", lambda d: True, _RELU6, id="fully-connected-relu6"),
    pytest.param("BatchMatMul", lambda d: True, _LIMITS, id="batch-matmul-limits"),
])
def test_float16_case_with_a_clamp_generates(f16_cases, tmp_path: Path, operator, predicate, overrides) -> None:
    desc = _pick(f16_cases, operator, predicate)
    call = _generate(desc, tmp_path, overrides)
    assert call is not None and call.entry.endswith("_mve"), (desc["name"], getattr(call, "entry", None))
    unclamped = kf.unclamped_output(call)
    lo, hi = call.params["activation_min"], call.params["activation_max"]
    # The clamp bit: the case is only a test of this fix when some lane lies outside the limits.
    assert np.any((unclamped < lo) | (unclamped > hi)), desc["name"]
    assert np.array_equal(call.output(), np.clip(unclamped, lo, hi)), desc["name"]


def test_the_bound_still_rejects_a_wrong_unclamped_sum() -> None:
    lhs = np.ones((1, 1, 4), np.float16)
    rhs = np.ones((1, 1, 4), np.float16)
    with pytest.raises(kf.KernelDeviationError):
        kf.check_within_bound("case", np.array([[[3.0]]], np.float16), lhs, rhs, None, np.float16)
