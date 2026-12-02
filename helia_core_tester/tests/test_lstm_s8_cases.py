"""Model-style s8 LSTM cases (DTLN and the random-shape draws) on the C reference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from helia_core_tester.generation import random_shapes as rs
from helia_core_tester.generation.ops._shared import lstm_reference as lr
from helia_core_tester.generation.reference.bindings import ReferenceKernelError
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.reference.quant import quantize_multiplier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DESCRIPTORS = PROJECT_ROOT / "assets" / "descriptors" / "LSTMFunctions" / "lstm_unidirectional.yaml"
DTLN = ("lstm_unidirectional_dtln_l0_s8", "lstm_unidirectional_dtln_l1_s8",
        "lstm_unidirectional_dtln_l0_t4_s8", "lstm_unidirectional_dtln_l1_t4_s8")


def _dtln() -> dict[str, dict]:
    docs = [d for d in yaml.safe_load_all(DESCRIPTORS.read_text()) if d]
    return {d["name"]: d for d in docs if d["name"] in DTLN}


def _draw(case: dict, rng: np.random.Generator, stateful: bool | None = None) -> lr.LstmIntCase:
    return lr.lstm_explicit_s8_case(
        rng, batch=case["batch_size"], steps=case["time_steps"], input_size=case["feature_size"],
        hidden=case["units"], time_major=case["time_major"], quant=lr.LstmQuant.from_desc(case["lstm_quant"]),
        stateful=case.get("stateful", False) if stateful is None else stateful)


def _golden(case: lr.LstmIntCase, **edits: np.ndarray) -> np.ndarray:
    return ReferenceCall(case.context["entry"], case.params, {**case.inputs, **edits},
                         {"output": case.output_shape}).output()


def test_dtln_cases_match_model() -> None:
    cases = _dtln()
    assert set(cases) == set(DTLN)
    for name, case in cases.items():
        size = 257 if "_l0" in name else 128
        assert (case["batch_size"], case["feature_size"], case["units"], case["time_major"]) == (1, size, 128, False)
        assert case["time_steps"] == (4 if "_t4" in name else 1) and "dataset" not in case
        # helia-rt passes the state tensors.
        assert case["stateful"]
    # Quantized clip: 10.0 over the cell scale.
    l0, l1 = (lr.LstmQuant.from_desc(cases[n]["lstm_quant"]) for n in DTLN[:2])
    assert (lr.quantized_clip(l0), lr.quantized_clip(l1)) == (20480, 32767)
    assert (l0.input_zero_point, l1.output_zero_point) == (-128, -4)


def test_dtln_multipliers_tflm() -> None:
    scales = lr.effective_scales(lr.LstmQuant.from_desc(_dtln()[DTLN[0]]["lstm_quant"]))
    # float32 product, as TFLM's Prepare.
    assert quantize_multiplier(scales["forget_gate_input"]) == (1781429632, 3)
    assert quantize_multiplier(scales["forget_to_cell"]) == (1 << 30, -14)
    assert quantize_multiplier(scales["input_to_cell"]) == (1 << 30, -18)


@pytest.mark.parametrize("name", DTLN[:2])
def test_state_drives_recurrence(name: str) -> None:
    case = _dtln()[name]
    other = np.stack([np.random.default_rng(k).integers(-127, 128, (128, 128)).astype(np.int8) for k in range(4)])
    for stateful in (False, True):
        data = _draw(case, np.random.default_rng(3), stateful)
        output = _golden(data)
        assert len(np.unique(output)) > 32
        # One step from the zero-point hidden state: the recurrent weights cannot matter.
        same = np.array_equal(_golden(data, recurrent_weights=other), output)
        assert same != stateful
        assert ("hidden_state" in data.context["tensors"]) == stateful
        assert data.context["entry"] == ("lstm_s8_state" if stateful else "lstm_s8")


def test_zero_state_matches_the_stateless_entry() -> None:
    data = _draw(_dtln()[DTLN[2]], np.random.default_rng(5), stateful=False)
    state = {"hidden_state": np.full((1, 128), data.params["output_offset"], np.int8),
             "cell_state": np.zeros((1, 128), np.int16)}
    stateful = ReferenceCall("lstm_s8_state", data.params, {**data.inputs, **state}, {"output": data.output_shape})
    assert np.array_equal(stateful.output(), _golden(data))


@pytest.mark.parametrize("edit, error", [
    ({"cell_state": np.zeros((1, 128), np.int8)}, TypeError),
    ({"hidden_state": np.zeros((1, 128), np.int16)}, TypeError),
    ({"hidden_state": np.zeros((128, 1), np.int8)}, ReferenceKernelError),
    ({"cell_state": np.zeros((2, 128), np.int16)}, ReferenceKernelError),
    ({"cell_state": np.zeros((128,), np.int16)}, ReferenceKernelError),
])
def test_state_entry_refuses_a_malformed_state(edit: dict, error: type) -> None:
    data = _draw(_dtln()[DTLN[1]], np.random.default_rng(5), stateful=True)
    with pytest.raises(error):
        _golden(data, **edit)


def test_explicit_params() -> None:
    case = rs.sample_cases(12, 5, ops=(("LSTMUnidirectional", "S8"),))[-2]
    data = _draw(case, np.random.default_rng(1))
    assert data.params["input_offset"] == data.context["input_zero_point"] == -case["lstm_quant"]["input_zero_point"]
    assert data.params["output_offset"] == case["lstm_quant"]["output_zero_point"]
    # The params and the template's multipliers are one set.
    for gate in lr.GATES:
        for src in ("input", "hidden"):
            assert data.params[f"{gate}_{src}_multiplier"] == data.context["mult_shift"][f"{gate}_gate_{src}_multiplier"]
            assert data.params[f"{gate}_{src}_shift"] == data.context["mult_shift"][f"{gate}_gate_{src}_shift"]
    assert data.params["hidden_multiplier"] == data.context["mult_shift"]["output_multiplier"]
    # The reference stacks forget, input, cell, output; the template names gates.
    assert np.array_equal(data.inputs["input_weights"][0], data.context["tensors"]["forget_gate_input_weights"])
    assert np.array_equal(data.inputs["bias"][1], data.context["tensors"]["input_gate_bias"])


@pytest.mark.parametrize("seed", (0, 1, 7, 12345))
def test_hidden_sees_bias_lsb(seed: int) -> None:
    caught = 0
    for case in rs.sample_cases(12, seed, ops=(("LSTMUnidirectional", "S8"),)):
        data = _draw(case, np.random.default_rng(seed))
        caught += not np.array_equal(_golden(data, bias=data.inputs["bias"] + 1), _golden(data))
    # +1 on every gate bias.
    assert caught >= 3


def _quant(**edits) -> dict:
    return {**_dtln()[DTLN[0]]["lstm_quant"], **edits}


@pytest.mark.parametrize("edits, match", [
    ({"weight_scales": [0.01] * 7}, "8 weight scales"),
    ({"bias_ranges": [[-1, 1]] * 3}, "4 bias ranges"),
    ({"input_scale": 0.0}, "input_scale"),
    ({"output_scale": float("nan")}, "output_scale"),
    ({"weight_scales": [0.01] * 7 + [-0.01]}, r"weight_scales\[7\]"),
    ({"input_zero_point": 128}, "input_zero_point"),
    ({"output_zero_point": -129}, "output_zero_point"),
    ({"cell_scale_power": 1}, "cell_scale_power"),
    ({"cell_scale_power": -31}, "cell_scale_power"),
    ({"cell_clip": -1.0}, "cell_clip"),
    ({"weight_std": 0.0}, "weight_std"),
    ({"bias_ranges": [[1, -1]] * 4}, r"bias_ranges\[0\]"),
    ({"input_range": [10, -10]}, "input_range"),
    ({"input_range": [-129, 127]}, "input_range"),
])
def test_quant_is_validated(edits: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        lr.LstmQuant.from_desc(_quant(**edits))


@pytest.mark.parametrize("dim", ["batch", "steps", "input_size", "hidden"])
def test_draw_refuses_an_empty_dimension(dim: str) -> None:
    kw = dict(batch=1, steps=1, input_size=3, hidden=2, time_major=False,
              quant=lr.LstmQuant.from_desc(_quant()), stateful=True)
    with pytest.raises(ValueError, match="must be positive"):
        lr.lstm_explicit_s8_case(np.random.default_rng(0), **{**kw, dim: 0})


def test_unclipped_quant_is_the_int16_maximum() -> None:
    assert lr.quantized_clip(lr.LstmQuant.from_desc(_quant(cell_clip=0.0))) == 32767
    # A clip beyond the cell range saturates rather than wrapping.
    assert lr.quantized_clip(lr.LstmQuant.from_desc(_quant(cell_clip=1e9))) == 32767
