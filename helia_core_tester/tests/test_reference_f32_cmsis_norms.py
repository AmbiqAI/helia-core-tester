"""reduce_sum_f32_cmsis and l2_normalization_f32_cmsis (arm_reduce_sum_f32 and arm_nn_l2_normalization_f32 as GCC
-Ofast builds them per float target) against an independent restatement, bit for bit; their parameter and shape
checks; and the generators' choice between the emulated golden and the bounded exact one."""

from __future__ import annotations

import copy
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.core.discovery import find_descriptors_dir
from helia_core_tester.generation.io.descriptors import load_all_descriptors
from helia_core_tester.generation.ops import get_op_map
from helia_core_tester.generation.ops._shared import kernel_faithful as kf
from helia_core_tester.generation.ops.BasicMathFunctions.l2_normalization import l2_relative_bound
from helia_core_tester.generation.reference.bindings import ReferenceKernelError, get_bindings
from helia_core_tester.generation.reference.call import ReferenceCall

f32 = np.float32


def _fma(a, b, c) -> np.float32:
    exact = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    near = f32(float(exact))
    cands = [near, np.nextafter(near, f32(np.inf)), np.nextafter(near, f32(-np.inf))]
    return min(cands, key=lambda v: (abs(Fraction(float(v)) - exact), int(np.array(v).view(np.uint32)) & 1))


def _status(fn) -> str:
    with pytest.raises(ReferenceKernelError) as info:
        fn()
    return info.value.status


# ------------------------------------------------------------------- ReduceSum

def _reduce_model(x: np.ndarray, axes, route: int) -> np.ndarray:
    kept = [d for d in range(x.ndim) if d not in axes]
    rows = np.transpose(x, kept + list(axes)).reshape(-1, int(np.prod([x.shape[a] for a in axes])))
    out = []
    for row in rows:
        if route == 1:
            lane = [f32(0.0)] * 4
            for j, v in enumerate(row):
                lane[j % 4] = f32(lane[j % 4] + v)
            out.append(f32(f32(f32(lane[0] + lane[1]) + lane[2]) + lane[3]))
        else:
            acc = f32(0.0)
            for v in row:
                acc = f32(acc + v)
            out.append(acc)
    return np.array(out, f32).reshape([1 if d in axes else s for d, s in enumerate(x.shape)])


@pytest.mark.parametrize("shape,axes", [((1, 3, 4, 5), [3]), ((1, 8, 8, 16), [1, 2, 3]), ((2, 3, 4, 5), [1, 3]),
                                        ((1, 3, 8, 33), [2]), ((1, 1, 4, 3), [3]), ((2, 2, 3, 7), [0, 2])])
@pytest.mark.parametrize("route", [0, 1])
def test_reduce_sum_matches_the_restatement(shape, axes, route) -> None:
    x = np.random.default_rng(list(shape) + axes).uniform(-1, 1, shape).astype(f32)
    out = tuple(1 if d in axes else s for d, s in enumerate(shape))
    got = get_bindings().run("reduce_sum_f32_cmsis", {"axis_mask": sum(1 << a for a in axes), "route": route},
                             {"input": x}, {"output": out})["output"]
    np.testing.assert_array_equal(got.view(np.uint32), _reduce_model(x, axes, route).view(np.uint32))


def test_the_four_lane_order_differs_from_the_running_sum() -> None:
    # Large then small terms: lanes keep the small ones together, the running sum absorbs them.
    x = np.array([1.0, 1e-8, 1e-8, 1e-8, -1.0, 1e-8, 1e-8, 1e-8], f32).reshape(1, 1, 1, 8)
    run = lambda route: get_bindings().run(  # noqa: E731
        "reduce_sum_f32_cmsis", {"axis_mask": 8, "route": route}, {"input": x}, {"output": (1, 1, 1, 1)})["output"]
    assert float(run(0)[0, 0, 0, 0]) != float(run(1)[0, 0, 0, 0])


def test_reduce_sum_call_routes_by_target_and_path() -> None:
    x = np.zeros((1, 8, 8, 16), f32)
    assert kf.reduce_sum_f32_cmsis_call(x, [1, 2, 3], 0).params["route"] == 1  # Helium flatten
    assert kf.reduce_sum_f32_cmsis_call(x, [1, 2], 0).params["route"] == 0      # Helium spatial
    for target in (1, 2):
        assert kf.reduce_sum_f32_cmsis_call(x, [1, 2, 3], target).params["route"] == 0
    with pytest.raises(ValueError, match="unknown float32 target"):
        kf.reduce_sum_f32_cmsis_call(x, [3], 3)


def test_reduce_sum_rejects_bad_params_and_shapes() -> None:
    lib = get_bindings()
    x = np.zeros((1, 2, 3, 4), f32)

    def run(params, out=(1, 2, 3, 1), **swap):
        return lib.run("reduce_sum_f32_cmsis", params, {"input": swap.get("input", x)}, {"output": out})
    run({"axis_mask": 8, "route": 0})
    assert _status(lambda: run({"axis_mask": 8, "route": 2})) == "E_PARAM"
    assert _status(lambda: run({"axis_mask": -1, "route": 0})) == "E_PARAM"
    assert _status(lambda: run({"axis_mask": 16, "route": 0})) == "E_PARAM"
    assert _status(lambda: run({"axis_mask": 8, "route": 0}, out=(1, 2, 3, 4))) == "E_SHAPE"
    with pytest.raises(TypeError, match="must be float32"):
        run({"axis_mask": 8, "route": 0}, input=x.astype(np.float16))


# ------------------------------------------------------------------- L2Normalization

def _l2_model(x: np.ndarray, target: int) -> np.ndarray:
    rows = x.reshape(-1, x.shape[-1])
    out = np.empty_like(rows)
    for r, row in enumerate(rows):
        if target == 0:
            lane = [f32(0.0)] * 4
            for j, v in enumerate(row):
                lane[j % 4] = _fma(v, v, lane[j % 4])
            s = f32(f32(f32(lane[0] + lane[1]) + lane[2]) + lane[3])
        else:
            s = f32(0.0)
            for v in row:
                s = _fma(v, v, s) if target == 1 else f32(s + f32(v * v))
        norm = f32(np.sqrt(s))
        scale = f32(f32(1.0) / max(norm, f32(1e-6)))
        out[r] = (row * scale).astype(f32)
    return out.reshape(x.shape)


@pytest.mark.parametrize("shape", [(1, 100), (2, 3, 7), (3, 4), (1, 9)])
@pytest.mark.parametrize("target", [0, 1, 2])
def test_l2_matches_the_restatement(shape, target) -> None:
    x = np.random.default_rng(list(shape) + [target]).standard_normal(shape).astype(f32)
    got = get_bindings().run("l2_normalization_f32_cmsis", {"target": target}, {"input": x}, {"output": shape})["output"]
    np.testing.assert_array_equal(got.view(np.uint32), _l2_model(x, target).view(np.uint32))


def test_l2_single_element_rows_and_the_large_row_replay() -> None:
    lib = get_bindings()
    single = np.array([[0.0], [-2.5e-7], [3.0], [-2e30], [np.inf], [np.nan]], f32)
    got = lib.run("l2_normalization_f32_cmsis", {"target": 0}, {"input": single}, {"output": single.shape})["output"]
    # |x| >= 2^64 takes the ordered replay, whose square overflows: the kernel writes the signed zero.
    np.testing.assert_array_equal(got[:4, 0].view(np.uint32),
                                  np.array([0.0, f32(-2.5e-7) * f32(1e6), 1.0, -0.0], f32).view(np.uint32))
    assert np.isnan(got[4, 0]) and np.isnan(got[5, 0])
    # A squared norm past 0x7f000000 replays in order; an infinite one writes NaN at the nonfinite component.
    big = np.array([[1e19, 1e19, 0.5], [3e38, -3e38, 1.0], [np.inf, 1.0, -2.0]], f32)
    got = lib.run("l2_normalization_f32_cmsis", {"target": 1}, {"input": big}, {"output": big.shape})["output"]
    exact = big[0].astype(np.float64) / np.sqrt(np.sum(big[0].astype(np.float64) ** 2))
    np.testing.assert_allclose(got[0], exact, rtol=1e-6)
    np.testing.assert_array_equal(got[1].view(np.uint32), np.array([0.0, -0.0, 0.0], f32).view(np.uint32))
    assert np.isnan(got[2, 0]) and got[2, 1] == 0.0 and np.signbit(got[2, 2])


def test_l2_rejects_bad_params() -> None:
    x = np.ones((2, 3), f32)
    run = lambda t: get_bindings().run(  # noqa: E731
        "l2_normalization_f32_cmsis", {"target": t}, {"input": x}, {"output": (2, 3)})
    run(2)
    assert _status(lambda: run(3)) == "E_PARAM"
    assert _status(lambda: run(-1)) == "E_PARAM"
    with pytest.raises(ValueError, match="unknown float32 target"):
        kf.l2_normalization_f32_cmsis_call(x, 3)


def test_the_relative_check_rejects_a_drifted_emulation() -> None:
    exact = np.array([0.5, -0.25, 0.0], np.float64)
    kf.check_relative_to_exact("case", exact * (1 + 1e-7), exact, 2e-7)
    with pytest.raises(kf.KernelDeviationError, match="relative"):
        kf.check_relative_to_exact("case", exact * (1 + 1e-6), exact, 2e-7)
    with pytest.raises(kf.KernelDeviationError):
        kf.check_relative_to_exact("case", np.array([0.5, -0.25, 1e-30]), exact, 2e-7)


# ------------------------------------------------------------------- generator choice

_DESCS = {d["name"]: d for d in load_all_descriptors(str(find_descriptors_dir()))}


def _generate(name: str, cpu: str, numerics: str, tmp_path: Path):
    op = get_op_map()[_DESCS[name]["operator"]](copy.deepcopy(_DESCS[name]), 500, target_cpu=cpu)
    op.kernel_numerics = numerics
    out = tmp_path / f"{name}_{cpu}_{numerics}"
    out.mkdir()
    op.generate_c_files(out)
    return op.reference, "\n".join(p.read_text() for p in out.glob("*.c"))


@pytest.mark.parametrize("cpu,target", [("cortex-m55", 0), ("cortex-m4", 1), ("cortex-m0", 2),
                                        ("cortex-m55-dsp", 1)])
def test_l2_generator_emulates_the_shipped_target(cpu, target, tmp_path) -> None:
    call, source = _generate("l2_norm_query_embedding_f32", cpu, "shipped", tmp_path)
    assert call.entry == "l2_normalization_f32_cmsis" and call.params == {"target": target}
    assert "0.0f,\n        1.3e-06f," in source


def test_l2_generator_bounds_the_exact_golden_elsewhere(tmp_path) -> None:
    call, source = _generate("l2_norm_query_embedding_f32", "cortex-m55", "bounded", tmp_path)
    assert call.entry == "l2_normalization_f32"
    rtol = 1.3e-6 + l2_relative_bound(100)
    assert "0.0f,\n" in source and f"{np.float32(rtol)!r}"[:6] in source


def test_l2_stated_comparisons_still_win(tmp_path) -> None:
    for numerics in ("shipped", "bounded"):
        _, source = _generate("l2_norm_multirow_tail_f32", "cortex-m55", numerics, tmp_path)
        assert "0.0f,\n        8e-07f," in source
