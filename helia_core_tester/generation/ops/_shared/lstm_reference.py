"""Integer LSTM cases on the C reference: the draw, the quantization TFLM's prepare derives from it,
and the golden.

Scales: the input and the hidden state (output) come from the policy (s8 asymmetric over the
draw's real range, s16 symmetric); weights are symmetric int8 per gate; the cell state is a power
of two (TFLM requires it) with `cell_scale_power` from the descriptor, else -11 (range +-16).
Effective scales are TFLM's: gate matmuls to the gate scale 2^-12, forget*cell at 2^-15,
input*cell-gate at 2^-30 / cell scale, output*tanh(cell) at 2^-30 / hidden scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

from helia_core_tester.generation.reference import policy
from helia_core_tester.generation.reference.quant import quantize_multiplier

GATES = ("forget", "input", "cell", "output")
DEFAULT_CELL_SCALE_POWER = -11
GATE_SCALE = 2.0 ** -12


@dataclass(frozen=True)
class LstmIntCase:
    params: Dict[str, int]
    inputs: Dict[str, np.ndarray]
    output_shape: tuple
    context: Dict[str, Any]


def _zero_point(extras: Mapping[str, Any], key: str) -> Optional[int]:
    v = extras.get(key)
    return None if v is None else int(v)


def lstm_int_case(rng: np.random.Generator, *, kind: str, batch: int, steps: int, input_size: int, hidden: int,
                  time_major: bool, extras: Mapping[str, Any], cell_scale_power: Optional[int] = None) -> LstmIntCase:
    """Draw one integer LSTM case and its TFLM quantization parameters.

    `extras` may pin `input_zero_point` / `output_zero_point` (the stored zero points; the
    kernel's input offset is the negated input zero point)."""
    if kind not in ("s8", "s16"):
        raise ValueError(f"integer LSTM takes s8 or s16, got {kind!r}")
    for label, v in (("batch", batch), ("time_steps", steps), ("input_size", input_size), ("hidden", hidden)):
        if int(v) < 1:
            raise ValueError(f"LSTM {label} must be positive, got {v}")
    act = np.int16 if kind == "s16" else np.int8
    info = np.iinfo(act)
    power = DEFAULT_CELL_SCALE_POWER if cell_scale_power is None else int(cell_scale_power)
    if not -30 <= power <= 0:
        raise ValueError(f"cell_scale_power must be in [-30, 0], got {power}")

    in_quant = policy.activation_quant(kind, (-1.0, 1.0))
    hid_quant = policy.activation_quant(kind, (-1.0, 1.0))
    in_zp = _zero_point(extras, "input_zero_point")
    out_zp = _zero_point(extras, "output_zero_point")
    in_zp = in_quant.zero_point if in_zp is None else in_zp
    out_zp = hid_quant.zero_point if out_zp is None else out_zp
    for label, zp in (("input_zero_point", in_zp), ("output_zero_point", out_zp)):
        if not info.min <= zp <= info.max:
            raise ValueError(f"LSTM {label} {zp} is outside {act.__name__}")

    shape_in = (steps, batch, input_size) if time_major else (batch, steps, input_size)
    x = rng.integers(int(info.min), int(info.max) + 1, size=shape_in).astype(act)
    w = rng.integers(-127, 128, size=(4, hidden, input_size)).astype(np.int8)
    r = rng.integers(-127, 128, size=(4, hidden, hidden)).astype(np.int8)
    # Per-gate weight scales around Glorot's limit, so gate pre-activations span the sigmoid's range.
    w_scales = np.sqrt(6.0 / (input_size + hidden)) / 127.0 * rng.uniform(0.75, 1.25, size=4)
    r_scales = np.sqrt(6.0 / (2 * hidden)) / 127.0 * rng.uniform(0.75, 1.25, size=4)
    w_scales = w_scales.astype(np.float32)
    r_scales = r_scales.astype(np.float32)
    # Biases of up to half a unit of gate pre-activation, at the input matmul's scale.
    bias_real = rng.uniform(-0.5, 0.5, size=(4, hidden))
    bias_scale = np.float64(in_quant.scale) * w_scales.astype(np.float64)[:, None]
    bias = np.round(bias_real / bias_scale).astype(np.int64 if kind == "s16" else np.int32)

    params: Dict[str, int] = {"time_major": int(time_major), "input_offset": -int(in_zp), "output_offset": int(out_zp)}
    mult_shift: Dict[str, int] = {}
    for g, gate in enumerate(GATES):
        for src, s_in, s_w in (("input", in_quant.scale, w_scales[g]), ("hidden", hid_quant.scale, r_scales[g])):
            m, sh = quantize_multiplier(float(s_in) * float(s_w) / GATE_SCALE)
            params[f"{gate}_{src}_multiplier"], params[f"{gate}_{src}_shift"] = m, sh
            mult_shift[f"{gate}_gate_{src}_multiplier"], mult_shift[f"{gate}_gate_{src}_shift"] = m, sh
    cell_scale = 2.0 ** power
    for key, real in (("forget_to_cell", 2.0 ** -15), ("input_to_cell", 2.0 ** -30 / cell_scale),
                      ("hidden", 2.0 ** -30 / float(hid_quant.scale))):
        m, sh = quantize_multiplier(real)
        params[f"{key}_multiplier"], params[f"{key}_shift"] = m, sh
        ctx_key = "output" if key == "hidden" else key
        mult_shift[f"{ctx_key}_multiplier"], mult_shift[f"{ctx_key}_shift"] = m, sh
    params["cell_clip"] = 0
    params["cell_scale_power"] = power

    shape_out = (steps, batch, hidden) if time_major else (batch, steps, hidden)
    tensors = {"input_tensor": x}
    for g, gate in enumerate(GATES):
        tensors[f"{gate}_gate_input_weights"] = w[g]
        tensors[f"{gate}_gate_hidden_weights"] = r[g]
        tensors[f"{gate}_gate_bias"] = bias[g]
    context = {
        "input_zero_point": -int(in_zp),  # the kernel's input offset, as the template's macro is used
        "output_zero_point": int(out_zp),
        "cell_scale_power": power,
        "cell_clip": 32767,  # no clip: the int16 maximum
        "mult_shift": mult_shift,
        "tensors": tensors,
        "scales": {"input": float(in_quant.scale), "hidden": float(hid_quant.scale), "cell": cell_scale},
        "entry": f"lstm_{kind}",
    }
    inputs = {"input": x, "input_weights": w, "recurrent_weights": r, "bias": bias}
    return LstmIntCase(params, inputs, shape_out, context)


# Model-style s8 cases (DTLN and the random-shape draws) name their quantization explicitly. Their gate order is
# TFLite's: input, forget, cell, output.
MODEL_GATES = ("input", "forget", "cell", "output")


@dataclass(frozen=True)
class LstmQuant:
    """Explicit s8 LSTM quantization: activation scales and zero points, the cell scale power, a real cell clip
    (0 = none), 8 weight scales (input then recurrent, in MODEL_GATES order), the int8 weight spread, a real bias
    range per gate and the int8 input range."""

    input_scale: float
    input_zero_point: int
    output_scale: float
    output_zero_point: int
    cell_scale_power: int
    cell_clip: float
    weight_scales: tuple
    weight_std: float
    bias_ranges: tuple
    input_range: tuple

    @classmethod
    def from_desc(cls, raw: Mapping[str, Any]) -> "LstmQuant":
        if not isinstance(raw, Mapping):
            raise ValueError("lstm_quant must be a mapping")
        scales = tuple(float(v) for v in raw["weight_scales"])
        biases = tuple((float(lo), float(hi)) for lo, hi in raw["bias_ranges"])
        if len(scales) != 8 or len(biases) != 4:
            raise ValueError("lstm_quant needs 8 weight scales and 4 bias ranges")
        lo, hi = (int(v) for v in raw.get("input_range", (-128, 127)))
        quant = cls(float(raw["input_scale"]), int(raw["input_zero_point"]), float(raw["output_scale"]),
                    int(raw["output_zero_point"]), int(raw["cell_scale_power"]), float(raw.get("cell_clip", 0.0)),
                    scales, float(raw.get("weight_std", 14.0)), biases, (lo, hi))
        quant.validate()
        return quant

    def validate(self) -> None:
        for label, v in (("input_scale", self.input_scale), ("output_scale", self.output_scale),
                         *((f"weight_scales[{k}]", s) for k, s in enumerate(self.weight_scales))):
            if not (np.isfinite(v) and v > 0):
                raise ValueError(f"lstm_quant {label} must be finite and positive, got {v}")
        for label, zp in (("input_zero_point", self.input_zero_point), ("output_zero_point", self.output_zero_point)):
            if not -128 <= zp <= 127:
                raise ValueError(f"lstm_quant {label} {zp} is outside int8")
        if not -30 <= self.cell_scale_power <= 0:
            raise ValueError(f"lstm_quant cell_scale_power must be in [-30, 0], got {self.cell_scale_power}")
        if not (np.isfinite(self.cell_clip) and self.cell_clip >= 0):
            raise ValueError(f"lstm_quant cell_clip must be finite and >= 0, got {self.cell_clip}")
        if not (np.isfinite(self.weight_std) and self.weight_std > 0):
            raise ValueError(f"lstm_quant weight_std must be finite and positive, got {self.weight_std}")
        for k, (lo, hi) in enumerate(self.bias_ranges):
            if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
                raise ValueError(f"lstm_quant bias_ranges[{k}] ({lo}, {hi}) is not an ordered finite range")
        lo, hi = self.input_range
        if not -128 <= lo <= hi <= 127:
            raise ValueError(f"lstm_quant input_range ({lo}, {hi}) is not an ordered int8 range")


def quantized_clip(quant: LstmQuant) -> int:
    """The kernel's cell clip: TFLM divides in double by the float32 cell scale and casts to int16; 32767 = none."""
    if quant.cell_clip <= 0.0:
        return 32767
    value = quant.cell_clip / float(np.float32(2.0 ** quant.cell_scale_power))
    return int(min(max(value, -32768.0), 32767.0))


def effective_scales(quant: LstmQuant) -> Dict[str, float]:
    """TFLM Prepare's effective scales: the weight x activation scale product in float32, then double."""
    f32, scales = np.float32, {}
    for k, gate in enumerate(MODEL_GATES):
        scales[f"{gate}_gate_input"] = float(f32(quant.weight_scales[k]) * f32(quant.input_scale)) / GATE_SCALE
        scales[f"{gate}_gate_hidden"] = float(f32(quant.weight_scales[4 + k]) * f32(quant.output_scale)) / GATE_SCALE
    scales["forget_to_cell"] = 2.0 ** -15
    scales["input_to_cell"] = 2.0 ** (-30 - quant.cell_scale_power)
    scales["output"] = 2.0 ** -30 / float(f32(quant.output_scale))
    return scales


def _draw_weights(rng: np.random.Generator, shape: tuple, std: float) -> np.ndarray:
    """Symmetric int8 weights with one at +-127, as symmetric quantization maps |max| there."""
    w = np.clip(np.round(rng.normal(0.0, std, size=shape)), -127, 127).astype(np.int8)
    w.flat[int(rng.integers(0, w.size))] = 127 if rng.random() < 0.5 else -127
    return w


def lstm_explicit_s8_case(rng: np.random.Generator, *, batch: int, steps: int, input_size: int, hidden: int,
                          time_major: bool, quant: LstmQuant, stateful: bool = False) -> LstmIntCase:
    """Draw one model-style s8 LSTM case from explicit quantization; stateful cases start from a random hidden
    state and a cell within half the clip, golden on lstm_s8_state."""
    for label, v in (("batch", batch), ("time_steps", steps), ("input_size", input_size), ("hidden", hidden)):
        if int(v) < 1:
            raise ValueError(f"LSTM {label} must be positive, got {v}")
    quant.validate()
    shape_in = (steps, batch, input_size) if time_major else (batch, steps, input_size)
    w_in = [_draw_weights(rng, (hidden, input_size), quant.weight_std) for _ in MODEL_GATES]
    w_rec = [_draw_weights(rng, (hidden, hidden), quant.weight_std) for _ in MODEL_GATES]
    biases = []
    for k, (lo, hi) in enumerate(quant.bias_ranges):
        scale = float(np.float32(quant.input_scale) * np.float32(quant.weight_scales[k]))
        real = rng.uniform(lo, hi, size=hidden)
        biases.append(np.clip(np.round(real / scale), -(2 ** 31), 2 ** 31 - 1).astype(np.int32))
    lo, hi = quant.input_range
    x = rng.integers(lo, hi + 1, size=shape_in, dtype=np.int8)
    clip = quantized_clip(quant)
    state = None
    if stateful:
        bound = clip // 2
        state = (rng.integers(-128, 128, size=(batch, hidden), dtype=np.int8),
                 rng.integers(-bound, bound + 1, size=(batch, hidden)).astype(np.int16))

    params: Dict[str, int] = {"time_major": int(time_major), "input_offset": -quant.input_zero_point,
                              "output_offset": quant.output_zero_point, "cell_clip": clip,
                              "cell_scale_power": quant.cell_scale_power}
    mult_shift: Dict[str, int] = {}
    for key, real in effective_scales(quant).items():
        m, sh = quantize_multiplier(real)
        mult_shift[f"{key}_multiplier"], mult_shift[f"{key}_shift"] = m, sh
        param = {"output": "hidden"}.get(key, key.replace("_gate_", "_"))
        params[f"{param}_multiplier"], params[f"{param}_shift"] = m, sh

    order = [MODEL_GATES.index(g) for g in GATES]
    inputs = {"input": x, "input_weights": np.stack([w_in[k] for k in order]),
              "recurrent_weights": np.stack([w_rec[k] for k in order]), "bias": np.stack([biases[k] for k in order])}
    tensors = {"input_tensor": x}
    for k, gate in enumerate(MODEL_GATES):
        tensors[f"{gate}_gate_input_weights"] = w_in[k]
        tensors[f"{gate}_gate_hidden_weights"] = w_rec[k]
        tensors[f"{gate}_gate_bias"] = biases[k]
    if state is not None:
        inputs["hidden_state"], inputs["cell_state"] = state
        tensors["hidden_state"], tensors["cell_state"] = (v.reshape(-1) for v in state)
    context = {
        "input_zero_point": -quant.input_zero_point,
        "output_zero_point": quant.output_zero_point,
        "cell_scale_power": quant.cell_scale_power,
        "cell_clip": clip,
        "mult_shift": mult_shift,
        "tensors": tensors,
        "scales": {"input": quant.input_scale, "hidden": quant.output_scale, "cell": 2.0 ** quant.cell_scale_power},
        "entry": "lstm_s8_state" if stateful else "lstm_s8",
    }
    shape_out = (steps, batch, hidden) if time_major else (batch, steps, hidden)
    return LstmIntCase(params, inputs, shape_out, context)
