"""Seeded held-out shapes."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import yaml

from helia_core_tester.core.cpu_targets import get_cpu_profile, normalize_cpu
from helia_core_tester.core.path_layout import artifacts_root
from helia_core_tester.hardware.generated_test_bridge import (
    _align_up,
    _depthwise_s8_scratch_bytes,
    _with_weight_sums,
)
from helia_core_tester.hardware.wrapper_route import (
    CHANNELWISE, FAST_S16_TAPS, PLANAR, conv_route, conv_s16_route, dw_route, dw_s16_route, opt_variant,
)
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

# Per-case cap; keeps a 50-case stream short.
MAX_MACS = 1_500_000
MAX_TRIES = 500
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61)
MVE_CONV_ROUTES = ("arm_convolve_1x1_out_s8", "arm_convolve_s8_small_cin", "arm_convolve_s8_3x3_c16_s1")
CONV_ROUTES = (
    "arm_convolve_1x1_s8_fast",
    "arm_convolve_1x1_s8",
    "arm_convolve_1_x_n_s8",
    *MVE_CONV_ROUTES,
    "arm_convolve_s8",
)
# One input channel runs as conv.
DW_AS_CONV = "as_conv"
DW16_ROUTES = ("arm_depthwise_conv_fast_s16", "arm_depthwise_conv_s16")
# MVE callees of the s16 conv wrapper.
CONV16_ROUTES = ("arm_convolve_s16", "arm_convolve_1x1_s16_ns_np_nd", "arm_convolve_s16_fast_small_kernel")
# Direct entry; no wrapper.
TC16_ROUTE = "arm_transpose_conv_s16"
TC16_SYMBOLS = [TC16_ROUTE, "arm_transpose_conv_s16_get_buffer_size"]
# Float entries, called directly.
TCF_ROUTES = {"FP32": "arm_transpose_conv_f32", "FP16": "arm_transpose_conv_f16"}
# MVE lanes per vector.
TCF_LANES = {"FP32": 4, "FP16": 8}
SECRET_ENV = "HCT_HIDDEN_SEED"
# Short secrets fall to brute force.
MIN_SECRET = 16
HIDDEN_ID_HEX = 12


@dataclass(frozen=True)
class Generator:
    """Random-shape source for one op and dtype."""

    tag: str
    descriptor_file: str
    # RNG stream id; never reuse one.
    stream: int
    routes: Callable[[bool], list[str]]
    draw: Callable
    # Per-index targets from (n, routes).
    plan: Optional[Callable[[int, list[str]], list[str]]] = None
    suite: str = "int"
    # Draws whole cases; no layer.
    layerless: bool = False
    # Edge draws ordered by seed.
    edges: tuple[str, ...] = ()


@dataclass
class Layer:
    """One sampled layer, NHWC."""

    h: int
    w: int
    cin: int
    cout: int
    kh: int
    kw: int
    sh: int = 1
    sw: int = 1
    dh: int = 1
    dw: int = 1
    padding: str = "VALID"
    mult: int = 1
    transpose: bool = False
    n: int = 1
    # Knobs that replace the drawn ones.
    knobs: dict = field(default_factory=dict)

    def out_hw(self) -> tuple[int, int]:
        """Output height and width."""
        if self.transpose:
            # Keras sizes; VALID adds kernel overhang.
            extra = (0, 0) if self.padding == "SAME" else (max(self.kh - self.sh, 0), max(self.kw - self.sw, 0))
            return self.h * self.sh + extra[0], self.w * self.sw + extra[1]
        ekh, ekw = (self.kh - 1) * self.dh + 1, (self.kw - 1) * self.dw + 1
        if self.padding == "SAME":
            return -(-self.h // self.sh), -(-self.w // self.sw)
        return -(-(self.h - ekh + 1) // self.sh), -(-(self.w - ekw + 1) // self.sw)

    def pads(self) -> tuple[int, int]:
        """TFLite pad_before, as CMSIS uses."""
        if self.padding != "SAME":
            return 0, 0
        oh, ow = self.out_hw()
        ekh, ekw = (self.kh - 1) * self.dh + 1, (self.kw - 1) * self.dw + 1
        return max((oh - 1) * self.sh + ekh - self.h, 0) // 2, max((ow - 1) * self.sw + ekw - self.w, 0) // 2


def _size(rng: np.random.Generator, lo: int, hi: int) -> int:
    """A size biased to primes and odd values."""
    pool = [p for p in PRIMES if lo <= p <= hi]
    if pool and rng.random() < 0.4:
        return int(rng.choice(pool))
    return int(rng.integers(lo, hi + 1))


def _channels(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Channels; mostly not a multiple of 4."""
    roll = rng.random()
    if roll < 0.15 and hi >= 16:
        return int(16 * rng.integers(max(1, -(-lo // 16)), hi // 16 + 1))
    if roll < 0.3 and hi >= 4:
        return int(4 * rng.integers(max(1, -(-lo // 4)), hi // 4 + 1))
    return _size(rng, lo, hi)


def _kernel(rng: np.random.Generator) -> tuple[int, int]:
    shape = rng.choice(["1xn", "nx1", "3x3", "square", "any"])
    n = int(rng.integers(2, 8))
    return {
        "1xn": (1, n), "nx1": (n, 1), "3x3": (3, 3), "square": (n, n),
        "any": (int(rng.integers(1, 8)), int(rng.integers(1, 8))),
    }[str(shape)]


def _stride(rng: np.random.Generator) -> tuple[int, int]:
    return int(rng.integers(1, 4)), int(rng.integers(1, 4))


def _padding(rng: np.random.Generator) -> str:
    return "SAME" if rng.random() < 0.5 else "VALID"


def _maybe_dilate(rng: np.random.Generator, layer: Layer, p: float = 0.5) -> Layer:
    """Dilate at stride 1 (the dilated draws never combine the two)."""
    if rng.random() < p:
        layer.sh = layer.sw = 1
        layer.dh = int(rng.integers(1, 4))
        layer.dw = int(rng.integers(2 if layer.dh == 1 else 1, 4))
    return layer


def _conv_layer(rng: np.random.Generator, route: str) -> Layer:
    """A conv layer aimed at one route."""
    pad = _padding(rng)
    if route == "arm_convolve_1x1_s8_fast":
        return Layer(_size(rng, 1, 24), _size(rng, 1, 24), _channels(rng, 1, 96), _channels(rng, 1, 64), 1, 1, padding=pad)
    if route == "arm_convolve_1x1_s8":
        sh, sw = _stride(rng)
        return Layer(_size(rng, 2, 24), _size(rng, 2, 24), _channels(rng, 1, 96), _channels(rng, 1, 64), 1, 1, sh, sw, padding=pad)
    if route == "arm_convolve_1_x_n_s8":
        kw = int(rng.integers(2, 10))
        return Layer(1, _size(rng, 8, 96), _channels(rng, 1, 48), _channels(rng, 1, 48), 1, kw, *_stride(rng), padding=pad)
    if route == "arm_convolve_1x1_out_s8":
        h, w = _size(rng, 1, 7), _size(rng, 1, 7)
        return Layer(h, w, _channels(rng, 4, 64), _channels(rng, 1, 48), h, w, *_stride(rng), padding="VALID")
    if route == "arm_convolve_s8_small_cin":
        cin = int(rng.integers(1, 4))
        kw = int(rng.integers(1, 16 // cin + 1))
        kh = int(rng.integers(1, max(1, 48 // (kw * cin)) + 1))
        return Layer(_size(rng, 3, 32), _size(rng, 3, 32), cin, 4 * int(rng.integers(1, 9)), kh, kw, *_stride(rng), padding=pad)
    if route == "arm_convolve_s8_3x3_c16_s1":
        return Layer(_size(rng, 3, 20), _size(rng, 3, 20), 16, _channels(rng, 1, 48), 3, 3, padding=pad)
    kh, kw = _kernel(rng)
    layer = Layer(_size(rng, 2, 24), _size(rng, 2, 24), _channels(rng, 1, 48), _channels(rng, 1, 48), kh, kw, *_stride(rng), padding=pad)
    return _maybe_dilate(rng, layer)


def _dw_layer(rng: np.random.Generator, route: str) -> Layer:
    """A depthwise layer aimed at one route."""
    pad = _padding(rng)
    kh, kw = _kernel(rng)
    if route == DW_AS_CONV:
        mult = int(rng.integers(2, 5))
        layer = Layer(_size(rng, 2, 24), _size(rng, 2, 24), 1, mult, kh, kw, *_stride(rng), padding=pad, mult=mult)
        return _maybe_dilate(rng, layer)
    if route in ("arm_depthwise_conv_s8_opt", "arm_depthwise_conv_3x3_s8"):
        if route == "arm_depthwise_conv_3x3_s8" or rng.random() < 0.3:
            # W*C > 1440 overruns 3x3 scratch (#375).
            cin = _channels(rng, 24, 64)
            w = int(rng.integers(1440 // cin + 1, 1440 // cin + 12))
            return Layer(_size(rng, 3, 6), w, cin, cin, 3, 3, *_stride(rng), padding=pad)
        cin = _channels(rng, 1, 96)
        if rng.random() < 0.2:
            # 1D dilation keeps the opt route.
            return Layer(1, _size(rng, 8, 64), cin, cin, 1, kw, dw=int(rng.integers(2, 4)), padding=pad)
        return Layer(_size(rng, 2, 24), _size(rng, 2, 24), cin, cin, kh, kw, *_stride(rng), padding=pad)
    mult = int(rng.integers(1, 5))
    cin = _channels(rng, 2, 48)
    layer = Layer(_size(rng, 2, 24), _size(rng, 2, 24), cin, cin * mult, kh, kw, *_stride(rng), padding=pad, mult=mult)
    return _off_fast_path(rng, layer)


def _off_fast_path(rng: np.random.Generator, layer: Layer) -> Layer:
    """Dilate so the generic route runs."""
    if layer.mult == 1:
        # 2D dilation forces the generic route.
        layer.sh = layer.sw = 1
        layer.dh, layer.dw = int(rng.integers(2, 4)), int(rng.integers(1, 4))
        return layer
    return _maybe_dilate(rng, layer)


def _tcn_variant(layer: Layer) -> str:
    """The MVE opt algorithm for a layer."""
    i, f = (1, layer.h, layer.w, layer.cin), (1, layer.kh, layer.kw, layer.cout)
    o, stride, dil = (1, *layer.out_hw(), layer.cout), (layer.sh, layer.sw), (layer.dh, layer.dw)
    return opt_variant(i, f, o, stride, layer.pads(), dil, layer.mult, True)


def _dw_tcn(rng: np.random.Generator, variant: str) -> Layer:
    """A dilated 1D TCN layer for one variant."""
    lo, hi = (8, 40) if variant == PLANAR else (24, 96)
    for _ in range(MAX_TRIES):
        k, d = int(rng.choice([3, 5, 7, 7, 9])), int(rng.choice([1, 2, 4, 8, 16]))
        w = 240 if rng.random() < 0.5 else int(rng.integers(64, 321))
        cin = _channels(rng, lo, hi)
        pad = "SAME" if rng.random() < 0.8 else "VALID"
        layer = Layer(1, w, cin, cin, 1, k, dw=d, padding=pad)
        if min(layer.out_hw()) >= 1 and _tcn_variant(layer) == variant:
            return layer
    raise RuntimeError(f"No TCN shape for {variant}")


# TCN edges: sleepkit and heartkit layers.
DW_DRAWS = {"tcn_planar": lambda rng: _dw_tcn(rng, PLANAR), "tcn_channelwise": lambda rng: _dw_tcn(rng, CHANNELWISE)}
DW_EDGES = tuple(DW_DRAWS)


def _dw_draw(rng: np.random.Generator, target: str) -> Layer:
    edge = DW_DRAWS.get(target)
    return edge(rng) if edge else _dw_layer(rng, target)


def _dw16_layer(rng: np.random.Generator, route: str) -> Layer:
    """An s16 depthwise layer aimed at one route."""
    pad = _padding(rng)
    kh, kw = _kernel(rng)
    fast = route == DW16_ROUTES[0]
    mult = 1 if fast else int(rng.integers(1, 5))
    roll = rng.random()
    if roll < 0.15:
        # Taps straddle the fast limit.
        kh = int(rng.integers(8, 24))
        kw = (FAST_S16_TAPS - 1) // kh if fast else -(-FAST_S16_TAPS // kh)
        cin = _channels(rng, 1, 8)
        h, w = kh + int(rng.integers(0, 3)), kw + int(rng.integers(0, 3))
        return Layer(h, w, cin, cin * mult, kh, kw, padding="VALID", mult=mult)
    cin = _channels(rng, 1, 64)
    if fast and roll < 0.35:
        # 1D dilation keeps the fast route.
        return Layer(1, _size(rng, 8, 96), cin, cin, 1, kw, dw=int(rng.integers(2, 5)), padding=pad)
    layer = Layer(_size(rng, 2, 24), _size(rng, 2, 24), cin, cin * mult, kh, kw, *_stride(rng), padding=pad, mult=mult)
    return layer if fast else _off_fast_path(rng, layer)


def _odd_channels(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Channels; mostly odd."""
    if rng.random() < 0.7:
        return int(rng.choice(np.arange(lo | 1, hi + 1, 2)))
    return int(rng.integers(lo, hi + 1))


def edge_count(n: int, kinds: int) -> int:
    """Edge slots in an n-case draw.

    max(ceil(n/3), min(kinds, floor(2n/3))): at least a third
    (so one case is all edge), more so every category fits once
    n >= 3 * kinds / 2, else at most two thirds. Slots take the
    categories in order; each shape is still drawn.
    """
    return max(-(-n // 3), min(kinds, 2 * n // 3))


def tc16_edge_count(n: int) -> int:
    """Edge slots in an n-case tc16 draw."""
    return edge_count(n, len(TC16_EDGES))


def _edge_plan(n: int, routes: list[str], edges: tuple[str, ...]) -> list[str]:
    """Route cycling, then edge categories."""
    count = edge_count(n, len(edges))
    return [routes[i % len(routes)] for i in range(n - count)] + [edges[i % len(edges)] for i in range(count)]


def _tc16_plan(n: int, routes: list[str]) -> list[str]:
    return _edge_plan(n, routes, TC16_EDGES)


def _glorot_limit(layer: Layer) -> float:
    """Keras Glorot uniform weight bound."""
    return float(np.sqrt(6.0 / (layer.kh * layer.kw * (layer.cin + layer.cout))))


def _tc16_requant(rng: np.random.Generator) -> Layer:
    """Large multipliers: one LSB flips outputs."""
    layer = Layer(_size(rng, 1, 6), _size(rng, 4, 24), _odd_channels(rng, 1, 15), int(rng.integers(1, 9)),
                  int(rng.integers(1, 5)), int(rng.integers(1, 5)), int(rng.integers(1, 4)), int(rng.integers(1, 4)),
                  padding=_padding(rng), transpose=True)
    scale = float(rng.uniform(0.5, 2.0))
    taps = layer.cin * -(-layer.kh // layer.sh) * -(-layer.kw // layer.sw)
    # Accumulators near 6000 output steps.
    amplitude = float(max(np.sqrt(3.0) * 6000.0 / (scale * 73.0 * np.sqrt(taps)), 2.0)) / 32767.0
    calib = float(rng.uniform(2.0, 16.0))
    # Bias near 3000 output steps.
    bias = 3000.0 / scale * (calib / 32767.0) * (_glorot_limit(layer) / 127.0)
    layer.knobs = {"activation": "NONE", "use_bias": True, "calibration_range": [-calib, calib],
                   "input_range": [-calib * amplitude, calib * amplitude], "bias_range": [-2 * bias, 2 * bias],
                   "min_effective_scale": scale}
    return layer


def _tc16_int64(rng: np.random.Generator) -> Layer:
    """Bias and accumulators beyond int32."""
    kh, kw = int(rng.integers(6, 9)), int(rng.integers(6, 9))
    # Inputs cover the kernel: full-tap outputs.
    h, w = kh + int(rng.integers(0, 3)), kw + int(rng.integers(0, 3))
    layer = Layer(h, w, _odd_channels(rng, 45, 63), int(rng.integers(2, 4)), kh, kw, padding=_padding(rng),
                  transpose=True)
    # Positive data: ~2e6 per tap, 1600+ taps.
    layer.knobs = {"activation": "NONE", "use_bias": True, "calibration_range": [0.0, 1.0],
                   "input_range": [0.85, 1.0], "positive_weights": True,
                   "wide_bias": [2.0**31, float(2 ** int(rng.integers(32, 37)))]}
    return layer


def _tc16_clamp(rng: np.random.Generator) -> Layer:
    """Clamps hit on both sides."""
    layer = _tc16_mixed(rng)
    calib = float(rng.uniform(1.0, 32.0))
    layer.knobs = {"activation": "NONE", "use_bias": bool(rng.random() < 0.7),
                   "calibration_range": [-calib, calib], "input_range": [-calib, calib],
                   "activation_min": -int(rng.integers(500, 5000)), "activation_max": int(rng.integers(500, 5000))}
    return layer


def _tc16_batch2(rng: np.random.Generator) -> Layer:
    """Two images in one call."""
    layer = _tc16_mixed(rng)
    layer.n = 2
    return layer


def _tc16_fastenhancer(rng: np.random.Generator) -> Layer:
    """FastEnhancer's 1xK, stride 4, VALID."""
    cin, cout = _odd_channels(rng, 9, 40), int(rng.integers(1, 5))
    return Layer(1, _size(rng, 32, 80), cin, cout, 1, int(rng.integers(4, 9)), 1, 4, transpose=True)


def _tc16_gaps(rng: np.random.Generator) -> Layer:
    """Stride beyond kernel: bias-only outputs."""
    sh, sw = int(rng.integers(1, 5)), int(rng.integers(2, 5))
    kh = int(rng.integers(1, sh)) if sh > 1 and rng.random() < 0.5 else 1
    h = 1 if kh == 1 and sh == 1 else _size(rng, 2, 8)
    return Layer(h, _size(rng, 4, 24), _odd_channels(rng, 1, 32), _odd_channels(rng, 1, 16), kh,
                 int(rng.integers(1, sw)), sh, sw, padding=_padding(rng), transpose=True)


def _tc16_overlap(rng: np.random.Generator) -> Layer:
    """Kernel well beyond stride."""
    kh, kw = int(rng.integers(5, 9)), int(rng.integers(5, 9))
    return Layer(_size(rng, 2, 8), _size(rng, 2, 10), _odd_channels(rng, 1, 24), _odd_channels(rng, 1, 16),
                 kh, kw, int(rng.integers(1, 3)), int(rng.integers(1, 3)), padding=_padding(rng), transpose=True)


def _tc16_odd_tail(rng: np.random.Generator) -> Layer:
    """Odd Cin and Cout."""
    layer = _tc16_mixed(rng)
    layer.cin, layer.cout = int(rng.choice(np.arange(3, 48, 2))), int(rng.choice(np.arange(3, 32, 2)))
    return layer


def _tc16_unit_tail(rng: np.random.Generator) -> Layer:
    """One input, one output channel."""
    return Layer(_size(rng, 1, 12), _size(rng, 4, 48), 1, 1, int(rng.integers(1, 9)), int(rng.integers(1, 9)),
                 int(rng.integers(1, 5)), int(rng.integers(1, 5)), padding=_padding(rng), transpose=True)


# Edge categories, highest priority first.
TC16_DRAWS: dict[str, Callable[[np.random.Generator], Layer]] = {
    "requant": _tc16_requant, "int64": _tc16_int64, "clamp": _tc16_clamp, "batch2": _tc16_batch2,
    "fastenhancer": _tc16_fastenhancer, "gaps": _tc16_gaps, "overlap": _tc16_overlap,
    "odd_tail": _tc16_odd_tail, "unit_tail": _tc16_unit_tail,
}
TC16_EDGES = tuple(TC16_DRAWS)


def _tc16_layer(rng: np.random.Generator, target: str) -> Layer:
    """An s16 transpose conv layer."""
    return TC16_DRAWS.get(target, _tc16_mixed)(rng)


def _tc16_mixed(rng: np.random.Generator) -> Layer:
    """The normal mix."""
    pad, roll = _padding(rng), rng.random()
    if roll < 0.25:
        # Near FastEnhancer's 1x8, stride 4.
        sw = int(rng.integers(2, 5))
        cin, cout = _odd_channels(rng, 9, 40), int(rng.integers(1, 5))
        return Layer(1, _size(rng, 32, 80), cin, cout, 1, int(rng.integers(sw, 9)), 1, sw, padding=pad, transpose=True)
    cin, cout = _odd_channels(rng, 1, 48), _odd_channels(rng, 1, 32)
    if roll < 0.55:
        # 1D: kernel and stride on W.
        kw, sw = int(rng.integers(1, 9)), int(rng.integers(1, 5))
        return Layer(1, _size(rng, 4, 96), cin, cout, 1, kw, 1, sw, padding=pad, transpose=True)
    kh, kw = int(rng.integers(1, 9)), int(rng.integers(1, 9))
    sh, sw = int(rng.integers(1, 5)), int(rng.integers(1, 5))
    return Layer(_size(rng, 1, 16), _size(rng, 1, 16), cin, cout, kh, kw, sh, sw, padding=pad, transpose=True)


def _conv16_layer(rng: np.random.Generator, route: str) -> Layer:
    """An s16 conv layer aimed at one route."""
    pad = _padding(rng)
    if route == "arm_convolve_1x1_s16_ns_np_nd":
        cin, cout = _channels(rng, 1, 96), _channels(rng, 1, 128)
        if rng.random() < 0.5:
            # 1D rows, as in heartkit.
            return Layer(1, _size(rng, 8, 256), cin, cout, 1, 1, padding=pad)
        return Layer(_size(rng, 1, 16), _size(rng, 1, 16), cin, cout, 1, 1, padding=pad)
    if route == "arm_convolve_s16_fast_small_kernel":
        # Under 9 taps, no padding.
        cin = int(rng.integers(1, 5))
        kw = int(rng.integers(1, 8 // cin + 1))
        kh = int(rng.integers(1, 8 // (kw * cin) + 1))
        layer = Layer(_size(rng, 2, 24), _size(rng, 4, 32), cin, _channels(rng, 1, 48), kh, kw, *_stride(rng))
        return _maybe_dilate(rng, layer, 0.2)
    cin, cout = _channels(rng, 1, 64), _channels(rng, 1, 64)
    if rng.random() < 0.3:
        # 1D kernel along W.
        kw, sw = int(rng.choice([3, 5, 7, 9])), int(rng.integers(1, 3))
        return Layer(1, _size(rng, 16, 256), cin, cout, 1, kw, 1, sw, padding=pad)
    kh, kw = _kernel(rng)
    layer = Layer(_size(rng, 2, 24), _size(rng, 2, 24), cin, cout, kh, kw, *_stride(rng), padding=pad)
    return _maybe_dilate(rng, layer, 0.3)


def _conv16_mixed(rng: np.random.Generator) -> Layer:
    """Any route; the edge sets one knob."""
    route = str(rng.choice(CONV16_ROUTES))
    return _conv16_layer(rng, route)


def _conv16_requant(rng: np.random.Generator) -> Layer:
    """Large multipliers: one LSB flips outputs."""
    layer = Layer(_size(rng, 1, 6), _size(rng, 4, 24), _odd_channels(rng, 1, 15), int(rng.integers(1, 9)),
                  int(rng.integers(1, 5)), int(rng.integers(1, 5)), int(rng.integers(1, 3)), int(rng.integers(1, 3)),
                  padding=_padding(rng))
    scale = float(rng.uniform(0.5, 2.0))
    taps = layer.cin * layer.kh * layer.kw
    # Accumulators near 6000 output steps.
    amplitude = float(max(np.sqrt(3.0) * 6000.0 / (scale * 73.0 * np.sqrt(taps)), 2.0)) / 32767.0
    calib = float(rng.uniform(2.0, 16.0))
    # Bias near 3000 output steps.
    bias = 3000.0 / scale * (calib / 32767.0) * (_glorot_limit(layer) / 127.0)
    layer.knobs = {"activation": "NONE", "use_bias": True, "calibration_range": [-calib, calib],
                   "input_range": [-calib * amplitude, calib * amplitude], "bias_range": [-2 * bias, 2 * bias],
                   "min_effective_scale": scale}
    return layer


def _conv16_int64(rng: np.random.Generator) -> Layer:
    """Bias and accumulators beyond int32."""
    kh, kw = int(rng.integers(6, 9)), int(rng.integers(6, 9))
    # Inputs cover the kernel: full-tap outputs.
    h, w = kh + int(rng.integers(0, 3)), kw + int(rng.integers(0, 3))
    layer = Layer(h, w, _odd_channels(rng, 45, 63), int(rng.integers(2, 6)), kh, kw, padding="VALID")
    # Positive data: ~2e6 per tap, 1600+ taps.
    layer.knobs = {"activation": "NONE", "use_bias": True, "calibration_range": [0.0, 1.0],
                   "input_range": [0.85, 1.0], "positive_weights": True,
                   "wide_bias": [2.0**31, float(2 ** int(rng.integers(32, 37)))]}
    return layer


def _conv16_clamp(rng: np.random.Generator) -> Layer:
    """Clamps hit on both sides."""
    layer = _conv16_mixed(rng)
    calib = float(rng.uniform(1.0, 32.0))
    layer.knobs = {"activation": "NONE", "use_bias": bool(rng.random() < 0.7),
                   "calibration_range": [-calib, calib], "input_range": [-calib, calib],
                   "activation_min": -int(rng.integers(500, 5000)), "activation_max": int(rng.integers(500, 5000))}
    return layer


# Heartkit widths and channel counts.
HEARTKIT_W = (13, 25, 50, 100, 200, 256, 400, 800)
HEARTKIT_C = (1, 4, 6, 8, 12, 16, 18, 24, 32, 48, 64, 72, 128)


def _conv16_heartkit(rng: np.random.Generator) -> Layer:
    """Heartkit 1D rows: 1x1, 1x7, 1x9 stride 2."""
    kw = int(rng.choice([1, 1, 7, 9]))
    sw = 2 if kw == 9 else 1
    cin, cout = (int(rng.choice(HEARTKIT_C)) for _ in range(2))
    if rng.random() < 0.3:
        # Off-grid channels near the model's.
        cin, cout = cin + int(rng.integers(-1, 2)) or 1, cout + int(rng.integers(-1, 2)) or 1
    return Layer(1, int(rng.choice(HEARTKIT_W)), cin, cout, 1, kw, 1, sw, padding="SAME")


def _conv16_cin1(rng: np.random.Generator) -> Layer:
    """One to three input channels."""
    cin, cout = int(rng.choice([1, 1, 2, 3])), _odd_channels(rng, 2, 33)
    if rng.random() < 0.5:
        kw, sw = int(rng.integers(1, 10)), int(rng.integers(1, 3))
        return Layer(1, _size(rng, 16, 400), cin, cout, 1, kw, 1, sw, padding=_padding(rng))
    kh, kw = _kernel(rng)
    return Layer(_size(rng, 2, 24), _size(rng, 2, 24), cin, cout, kh, kw, *_stride(rng), padding=_padding(rng))


def _conv16_tail(rng: np.random.Generator) -> Layer:
    """Cout past the last 4 or 8 lanes."""
    layer = _conv16_mixed(rng)
    lanes = int(rng.choice([4, 8]))
    layer.cout = lanes * int(rng.integers(0, 6)) + int(rng.integers(1, lanes))
    layer.cin = _odd_channels(rng, 1, 47)
    return layer


def _conv16_stride(rng: np.random.Generator) -> Layer:
    """Strides 2-4, some beyond the kernel."""
    sh, sw = int(rng.integers(1, 5)), int(rng.integers(2, 5))
    kh, kw = int(rng.integers(1, sh + 2)), int(rng.integers(1, sw + 2))
    return Layer(_size(rng, 2, 24), _size(rng, 4, 48), _odd_channels(rng, 1, 32), _odd_channels(rng, 1, 32),
                 kh, kw, sh, sw, padding=_padding(rng))


def _conv16_pad(rng: np.random.Generator) -> Layer:
    """SAME odd pads, or VALID one-output rows."""
    cin, cout = _odd_channels(rng, 1, 32), _odd_channels(rng, 1, 32)
    kh, kw = int(rng.integers(1, 6)), int(rng.integers(2, 8))
    if rng.random() < 0.5:
        # Even kernels pad unevenly.
        kh, kw = kh + (kh % 2), kw + (kw % 2)
        return Layer(_size(rng, 1, 12), _size(rng, 2, 24), cin, cout, kh, kw, *_stride(rng), padding="SAME")
    # Input matches the kernel: one output.
    return Layer(kh, kw + int(rng.integers(0, 2)), cin, cout, kh, kw, padding="VALID")


def _conv16_large_k(rng: np.random.Generator) -> Layer:
    """Long dot products, few pixels."""
    kh, kw = int(rng.integers(3, 8)), int(rng.integers(3, 8))
    cin = int(rng.integers(600, 2000)) // (kh * kw) + 1
    return Layer(kh + int(rng.integers(0, 3)), kw + int(rng.integers(0, 4)), cin, _odd_channels(rng, 1, 24),
                 kh, kw, padding=_padding(rng))


def _conv16_pixel(rng: np.random.Generator) -> Layer:
    """One-pixel input, as in squeeze-excite."""
    k = int(rng.choice([1, 1, 3]))
    return Layer(1, 1, _channels(rng, 2, 96), _channels(rng, 2, 96), k, k, padding="SAME")


# Edge categories; requant always runs. No
# batch2: the conv bridge runs one image.
CONV16_DRAWS: dict[str, Callable[[np.random.Generator], Layer]] = {
    "requant": _conv16_requant, "int64": _conv16_int64, "clamp": _conv16_clamp,
    "heartkit": _conv16_heartkit, "cin1": _conv16_cin1, "tail": _conv16_tail, "stride": _conv16_stride,
    "pad": _conv16_pad, "large_k": _conv16_large_k, "pixel": _conv16_pixel,
}
CONV16_EDGES = tuple(CONV16_DRAWS)


def _conv16_draw(rng: np.random.Generator, target: str) -> Layer:
    edge = CONV16_DRAWS.get(target)
    return edge(rng) if edge else _conv16_layer(rng, target)


def _seeded_plan(n: int, routes: list[str], edges: tuple[str, ...], rng: np.random.Generator) -> list[str]:
    """Routes, then a third edges, seed-ordered."""
    count = -(-n // 3)
    # The first edge leads; the rest shuffle.
    order = [edges[0], *(edges[1 + int(i)] for i in rng.permutation(len(edges) - 1))]
    return [routes[i % len(routes)] for i in range(n - count)] + [order[i % len(order)] for i in range(count)]


def _tcf_rms(layer: Layer, data: float) -> float:
    """Output RMS for Glorot weights, |x| <= data."""
    taps = layer.cin * max(layer.kh / layer.sh, 1.0) * max(layer.kw / layer.sw, 1.0)
    return float(np.sqrt(taps * (_glorot_limit(layer) * data) ** 2 / 9 + 0.25 / 3))


def _tcf_long(rng: np.random.Generator, dtype: str) -> Layer:
    """Thousands of terms per output."""
    kh, kw = int(rng.integers(5, 9)), int(rng.integers(5, 9))
    # Inputs cover the kernel: full-tap outputs.
    layer = Layer(kh + int(rng.integers(0, 3)), kw + int(rng.integers(0, 3)), int(rng.integers(32, 97)),
                  int(rng.integers(1, 5)), kh, kw, padding=_padding(rng), transpose=True)
    # One-signed data never cancels.
    low = 0.0 if rng.random() < 0.5 else -1.0
    layer.knobs = {"activation": "NONE", "use_bias": True, "input_range": [low, 1.0]}
    return layer


def _tcf_nonfinite(rng: np.random.Generator, dtype: str) -> Layer:
    """One NaN or Inf input."""
    kh, kw = int(rng.integers(1, 5)), int(rng.integers(1, 5))
    # Five rows beat a four-tap patch.
    layer = Layer(_size(rng, 5, 10), _size(rng, 5, 14), _odd_channels(rng, 1, 24), _odd_channels(rng, 1, 16), kh, kw,
                  int(rng.integers(1, 4)), int(rng.integers(1, 4)), padding=_padding(rng), transpose=True)
    token, bias = str(rng.choice(["nan", "inf", "-inf"])), bool(rng.random() < 0.85)
    position = int(rng.integers(0, layer.h * layer.w * layer.cin))
    layer.knobs = {"activation": "NONE", "use_bias": bias, "input_mode": "nonfinite_sweep", "nonfinite_tokens": [token],
                   "nonfinite_positions": [position], "nonfinite_policy": "mask"}
    return layer


def _tcf_clamp(rng: np.random.Generator, dtype: str) -> Layer:
    """Clamps hit on both sides."""
    layer = _tc16_mixed(rng)
    rms, cast = _tcf_rms(layer, 1.0), np.float16 if dtype == "FP16" else np.float32
    low, high = (float(cast(rms * sign * rng.uniform(0.1, 0.8))) for sign in (-1, 1))
    layer.knobs = {"activation": "NONE", "use_bias": bool(rng.random() < 0.7), "activation_min": low,
                   "activation_max": high}
    return layer


def _tcf_tail(rng: np.random.Generator, dtype: str) -> Layer:
    """Channels past the last full vector."""
    layer, lanes = _tc16_mixed(rng), TCF_LANES[dtype]
    layer.cin = lanes * int(rng.integers(0, 4)) + int(rng.integers(1, lanes))
    layer.cout = lanes * int(rng.integers(1, 4)) + int(rng.integers(1, lanes))
    return layer


def _tcf_wide(rng: np.random.Generator, dtype: str) -> Layer:
    """Data far from unit scale."""
    layer = _tc16_mixed(rng)
    # At least 10x off unit scale.
    scale = float(10 ** (rng.choice([-1, 1]) * rng.uniform(1, 2 if dtype == "FP16" else 3)))
    if dtype == "FP16":
        # Keep outputs well inside half range.
        scale = min(scale, 1e4 / _tcf_rms(layer, 1.0))
    layer.knobs = {"activation": "NONE", "use_bias": True, "input_range": [-scale, scale],
                   "bias_range": [-scale / 2, scale / 2]}
    return layer


def _tcf_same_offset(rng: np.random.Generator, dtype: str) -> Layer:
    """SAME with an odd total pad."""
    sh, sw = int(rng.integers(1, 4)), int(rng.integers(1, 4))
    # Kernel minus stride is odd.
    kh, kw = sh + 2 * int(rng.integers(0, 3)) + 1, sw + 2 * int(rng.integers(0, 3)) + 1
    return Layer(_size(rng, 1, 10), _size(rng, 2, 16), _odd_channels(rng, 1, 24), _odd_channels(rng, 1, 16),
                 kh, kw, sh, sw, padding="SAME", transpose=True)


# Float edge categories, highest priority first.
TCF_DRAWS: dict[str, Callable[[np.random.Generator, str], Layer]] = {
    "long_acc": _tcf_long, "nonfinite": _tcf_nonfinite, "clamp": _tcf_clamp, "odd_tail": _tcf_tail,
    "batch2": lambda rng, dtype: _tc16_batch2(rng), "wide": _tcf_wide, "gaps": lambda rng, dtype: _tc16_gaps(rng),
    "same_offset": _tcf_same_offset, "overlap": lambda rng, dtype: _tc16_overlap(rng),
}
TCF_EDGES = tuple(TCF_DRAWS)


def _tcf_draw(dtype: str) -> Callable[[np.random.Generator, str], Layer]:
    """A float transpose conv draw."""
    def draw(rng: np.random.Generator, target: str) -> Layer:
        edge = TCF_DRAWS.get(target)
        return edge(rng, dtype) if edge else _tc16_mixed(rng)
    return draw


def _float_knobs(rng: np.random.Generator, layer: Layer) -> dict[str, Any]:
    """Activation and data knobs, float."""
    oh, ow = layer.out_hw()
    # Few outputs flatten under clamps.
    act = str(rng.choice(["NONE", "RELU", "RELU6"])) if oh * ow * layer.cout >= 64 else "NONE"
    knobs: dict[str, Any] = {"activation": act, "use_bias": bool(rng.random() < 0.85)}
    data = 1.0
    if rng.random() < 0.3:
        # Off-centre data shifts the mean.
        data = float(rng.uniform(0.5, 2.0))
        knobs["input_range"] = [-float(rng.uniform(0.0, 1.0)), data]
    if act == "RELU6":
        # Pre-activation RMS near 6.
        knobs["weight_gain"] = (6.0 / _tcf_rms(layer, data)) ** 2 * float(rng.uniform(0.5, 2.0))
    return knobs


SOFTMAX_ROUTE = "arm_softmax_s8"
# Elements per case: two 4096 rows.
SOFTMAX_MAX = 8192
# Row patterns softmax.py applies.
SOFTMAX_PATTERNS = ("equal", "max_first", "max_last", "peak")


def _sm_size(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Log-spread size; mostly off the 4 grid."""
    top = int(round(2 ** float(rng.uniform(math.log2(lo), math.log2(hi)))))
    return _channels(rng, lo, max(lo, top))


def _sm_knobs(rng: np.random.Generator, low: float, high: float, pattern: Optional[str] = None) -> dict[str, Any]:
    """Steps per e-fold in [low, high]; sets the scale."""
    # Reduce sensitivity to libm last-bit drift in serialized calibration spans.
    span = round(255.0 / math.exp(float(rng.uniform(math.log(low), math.log(high)))), 9)
    lo = -span * float(rng.uniform(0.0, 1.0))
    knobs: dict[str, Any] = {"calibration_range": [lo, lo + span]}
    if pattern:
        knobs["input_pattern"] = pattern
    return knobs


def _sm_mixed(rng: np.random.Generator) -> tuple[int, int, dict]:
    """The normal mix; goldens keep a spread."""
    rows, size = _sm_size(rng, 1, 64), _sm_size(rng, 2, 1024)
    # Under 32 elements flatten by chance.
    rows = max(rows, -(-32 // size))
    pattern = str(rng.choice(SOFTMAX_PATTERNS[1:3])) if rng.random() < 0.2 else None
    # Measured bounds for a non-flat golden.
    return rows, size, _sm_knobs(rng, 9 + size / 100, min(2000.0, 25000 / size), pattern)


def _sm_diff_min(rng: np.random.Generator) -> tuple[int, int, dict]:
    """Coarse scale: most diffs below diff_min."""
    pattern = "peak" if rng.random() < 0.5 else None
    return _sm_size(rng, 1, 16), _sm_size(rng, 4, 512), _sm_knobs(rng, 0.1, 1.5, pattern)


def _sm_pattern(rng: np.random.Generator) -> tuple[int, int, dict]:
    """Equal rows, edge maxima or one peak."""
    pattern = str(rng.choice(SOFTMAX_PATTERNS))
    return _sm_size(rng, 1, 32), _sm_size(rng, 2, 1024), _sm_knobs(rng, 0.5, 3000.0, pattern)


def _sm_long(rng: np.random.Generator) -> tuple[int, int, dict]:
    """One or two rows of 3072+."""
    # Equal or peak rows lose the sum.
    pattern = str(rng.choice(SOFTMAX_PATTERNS[1:3])) if rng.random() < 0.3 else None
    return int(rng.integers(1, 3)), _channels(rng, 3072, 4096), _sm_knobs(rng, 0.5, 300.0, pattern)


def _sm_short(rng: np.random.Generator) -> tuple[int, int, dict]:
    """Rows of 1-3, or vectors plus a tail."""
    tail = int(rng.choice([1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]))
    size = int(rng.integers(1, 4)) if rng.random() < 0.5 else 16 * int(rng.integers(0, 5)) + tail
    return _sm_size(rng, 1, 64), size, _sm_knobs(rng, 0.5, 3000.0)


# Softmax edge categories, highest priority first.
SOFTMAX_DRAWS: dict[str, Callable[[np.random.Generator], tuple[int, int, dict]]] = {
    "diff_min": _sm_diff_min, "pattern": _sm_pattern, "long_row": _sm_long, "short_row": _sm_short,
}
SOFTMAX_EDGES = tuple(SOFTMAX_DRAWS)


def _sm_draw(rng: np.random.Generator, target: str) -> dict[str, Any]:
    """An s8 softmax case body."""
    for _ in range(MAX_TRIES):
        rows, size, knobs = SOFTMAX_DRAWS.get(target, _sm_mixed)(rng)
        if rows * size <= SOFTMAX_MAX:
            break
    else:
        raise RuntimeError(f"No Softmax S8 shape for {target}")
    case = {
        "activation_dtype": "S8", "weight_dtype": "S8", "activation": "NONE",
        "hint": {"call_style": "per_tensor"}, "input_shape": [1, rows, size],
        "expected_route": SOFTMAX_ROUTE, **knobs,
    }
    if target in SOFTMAX_DRAWS:
        # Saturated or flat by design.
        case["degenerate_golden_reason"] = f"softmax {target} edge"
    return case


LSTM_ROUTE = "arm_lstm_unidirectional_s8"
# Room under the smallest TCM workspace.
LSTM_MAX_BYTES = 96 * 1024
# DTLN layers: (input size, quant).
LSTM_DTLN = (
    (257, {"input_scale": 0.0686, "input_zero_point": -128, "output_scale": 0.00765, "output_zero_point": 0,
           "cell_scale_power": -11, "weight_std": 5.0, "input_range": [-128, -104]}),
    (128, {"input_scale": 0.00765, "input_zero_point": 0, "output_scale": 0.00736, "output_zero_point": -4,
           "cell_scale_power": -12, "weight_std": 14.0, "input_range": [-64, 64]}),
)


def lstm_bytes(b: int, t: int, i: int, h: int) -> int:
    """Firmware workspace bytes, TCM placement."""
    state = _align_up(2 * b * h, 16)
    # Blobs, sums, temps, cell, output.
    used = b * t * i + 4 * h * (i + h) + 16 * h + 124
    return _align_up(used, 16) + _align_up(32 * h, 16) + 3 * state + b * t * h + 64


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _lstm_knobs(rng: np.random.Generator) -> dict[str, Any]:
    """Model-style quant: scales, offsets, biases."""
    roll = rng.random()
    in_zp = -128 if roll < 0.3 else 0 if roll < 0.6 else int(rng.integers(-128, 128))
    low = int(rng.integers(-128, 0)) if rng.random() < 0.5 else -128
    spread = [float(rng.uniform(0.2, 1.5)) for _ in range(3)]
    return {
        "input_scale": _log_uniform(rng, 0.003, 0.1), "input_zero_point": in_zp,
        "output_scale": _log_uniform(rng, 2.0**-9, 2.0**-6.5), "output_zero_point": int(rng.integers(-8, 9)),
        "cell_scale_power": int(rng.integers(-15, -10)),
        "cell_clip": 0.0 if rng.random() < 0.4 else float(rng.uniform(1.0, 10.0)),
        "weight_scales": [_log_uniform(rng, 0.005, 0.05) for _ in range(8)],
        "weight_std": float(rng.uniform(4.0, 20.0)),
        # Forget bias leans positive, as Keras.
        "bias_ranges": [[-spread[0], spread[0]], [float(rng.uniform(0.0, 0.8)), float(rng.uniform(1.0, 2.0))],
                        [-spread[1], spread[1]], [-spread[2], spread[2]]],
        "input_range": [low, int(rng.integers(low + 32, 128))],
    }


def _lstm_mixed(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """The normal mix."""
    roll = rng.random()
    b = 1 if roll < 0.6 else 2 if roll < 0.85 else 3
    return (b, _size(rng, 1, 12), _channels(rng, 1, 96), _channels(rng, 1, 64)), _lstm_knobs(rng)


def _lstm_dtln(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """DTLN-like: one step, wide input."""
    size, base = LSTM_DTLN[int(rng.integers(0, 2))]
    knobs = {**_lstm_knobs(rng), **base, "cell_clip": 10.0}
    # Jitter the model scales.
    for key in ("input_scale", "output_scale"):
        knobs[key] *= float(rng.uniform(0.8, 1.25))
    i = min(size, int(rng.integers(96, 258)))
    t = 1 if rng.random() < 0.7 else 2
    h = next(h for h in range(int(rng.integers(64, 129)), 0, -1) if lstm_bytes(1, t, i, h) <= LSTM_MAX_BYTES)
    return (1, t, i, h), {**knobs, "time_major": False}


def _lstm_tails(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """Units and input past full vectors."""
    (b, t, _, _), knobs = _lstm_mixed(rng)
    return (b, t, _lstm_tail(rng), _lstm_tail(rng)), knobs


def _lstm_tail(rng: np.random.Generator) -> int:
    """Size not a multiple of 4."""
    return 16 * int(rng.integers(0, 4)) + int(rng.choice([1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]))


def _lstm_input1(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """One input feature."""
    (b, _, _, h), knobs = _lstm_mixed(rng)
    return (b, _size(rng, 2, 16), 1, h), knobs


def _lstm_step1(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """One step: no recurrent product."""
    (_, _, i, h), knobs = _lstm_mixed(rng)
    return (int(rng.integers(1, 4)), 1, i, h), knobs


def _lstm_batch2(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """Two sequences per call."""
    (_, _, i, h), knobs = _lstm_mixed(rng)
    return (2, int(rng.integers(2, 9)), i, h), knobs


def _lstm_requant(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """Large gate scales: one LSB moves outputs."""
    (b, t, i, h), knobs = _lstm_mixed(rng)
    knobs.update({
        "input_scale": _log_uniform(rng, 0.03, 0.1), "weight_scales": [_log_uniform(rng, 0.02, 0.06) for _ in range(8)],
        "weight_std": float(rng.uniform(1.0, 3.0)), "output_scale": _log_uniform(rng, 2.0**-11, 2.0**-9),
        "cell_scale_power": int(rng.integers(-15, -13)), "cell_clip": 0.0, "input_range": [-24, 24],
        "bias_ranges": [[-0.5, 0.5], [0.0, 1.0], [-0.5, 0.5], [-0.5, 0.5]],
    })
    return (b, max(t, 4), i, max(h, 8)), knobs


def _lstm_clip(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """Cell state pinned at the clip."""
    (b, t, i, h), knobs = _lstm_mixed(rng)
    power = int(rng.integers(-15, -10))
    # 10-90 % of the cell range.
    clip = 2.0 ** (power + 15) * float(rng.uniform(0.1, 0.9))
    knobs.update({"cell_scale_power": power, "cell_clip": clip,
                  "bias_ranges": [[0.5, 2.0], [1.0, 3.0], [-2.0, 2.0], [-1.5, 1.5]]})
    return (b, max(t, 4), i, max(h, 8)), knobs


def _lstm_extreme(rng: np.random.Generator) -> tuple[tuple[int, ...], dict]:
    """Scales and offsets at the limits."""
    shape, knobs = _lstm_mixed(rng)
    big = rng.random() < 0.5
    in_scale = _log_uniform(rng, 0.3, 2.0) if big else _log_uniform(rng, 1e-4, 1e-3)
    # Gate scale under 41: no int32 wrap.
    top = min(0.2, 0.01 / in_scale)
    knobs.update({
        "input_scale": in_scale, "input_zero_point": int(rng.choice([-128, 127])),
        "output_scale": 2.0 ** float(rng.uniform(-15, -12)) if big else 2.0 ** float(rng.uniform(-4, -1)),
        "output_zero_point": int(rng.choice([-128, -100, 100, 127])),
        "weight_scales": [_log_uniform(rng, 1e-4, top) for _ in range(8)],
    })
    return shape, knobs


def _six_digits(value: Any) -> Any:
    """Floats to 6 digits; libm drift stays hidden."""
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {k: _six_digits(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_six_digits(v) for v in value]
    return value


# LSTM edge categories, highest priority first.
LSTM_DRAWS: dict[str, Callable[[np.random.Generator], tuple[tuple[int, ...], dict]]] = {
    "dtln": _lstm_dtln, "requant": _lstm_requant, "clip": _lstm_clip, "tails": _lstm_tails,
    "input1": _lstm_input1, "step1": _lstm_step1, "batch2": _lstm_batch2, "extreme": _lstm_extreme,
}
LSTM_EDGES = tuple(LSTM_DRAWS)


def _lstm_draw(rng: np.random.Generator, target: str) -> dict[str, Any]:
    """An s8 LSTM case body."""
    for _ in range(MAX_TRIES):
        (b, t, i, h), knobs = LSTM_DRAWS.get(target, _lstm_mixed)(rng)
        if lstm_bytes(b, t, i, h) <= LSTM_MAX_BYTES and b * t * 4 * h * (i + h) <= MAX_MACS:
            break
    else:
        raise RuntimeError(f"No LSTM S8 shape for {target}")
    time_major = bool(knobs.pop("time_major", rng.random() < 0.5))
    # helia-rt keeps state; DTLN always.
    stateful = target == "dtln" or bool(rng.random() < 0.5)
    knobs = _six_digits(knobs)
    case = {
        "activation_dtype": "S8", "weight_dtype": "S8", "activation": "NONE", "batch_size": b, "time_steps": t,
        "feature_size": i, "units": h, "time_major": time_major, "stateful": stateful, "input_shape": [b, t, i],
        "hint": {"call_style": "per_tensor", "force_cmsis": True}, "lstm_quant": knobs, "expected_route": LSTM_ROUTE,
    }
    if target == "extreme":
        # Extreme offsets may saturate.
        case["degenerate_golden_reason"] = "lstm extreme edge"
    return case


def _conv_routes(mve: bool) -> list[str]:
    return [r for r in CONV_ROUTES if mve or r not in MVE_CONV_ROUTES]


def _dw_routes(mve: bool) -> list[str]:
    first = DW_AS_CONV if mve else "arm_depthwise_conv_3x3_s8"
    return [first, "arm_depthwise_conv_s8_opt", "arm_depthwise_conv_s8"]


def _dw16_routes(mve: bool) -> list[str]:
    return list(DW16_ROUTES)


def _conv16_routes(mve: bool) -> list[str]:
    return list(CONV16_ROUTES) if mve else [CONV16_ROUTES[0]]


def _tc16_routes(mve: bool) -> list[str]:
    return [TC16_ROUTE]


def _tcf_gen(dtype: str, stream: int) -> Generator:
    """Float transpose conv generator."""
    route = TCF_ROUTES[dtype]
    return Generator(
        f"tcf{dtype[2:]}", "ConvolutionFunctions/transpose_conv_float.yaml", stream, lambda mve: [route],
        _tcf_draw(dtype), lambda n, routes: _edge_plan(n, routes, TCF_EDGES), "float",
    )


# Float activation entries, called directly.
ACT_ROUTES = {"FP32": "arm_nn_activation_f32", "FP16": "arm_nn_activation_f16"}
ACT_MAX_LEN = 6144
# Smallest |x| where sigmoid rounds to 1.
SIG_ROUNDS = {"FP32": 17.4, "FP16": 8.4}
# Largest magnitude drawn; FP16 stays in range.
ACT_MAX_ABS = {"FP32": 1e5, "FP16": 6e4}
# Inputs whose sigmoid falls in subnormals.
SIG_SUBNORMAL = {"FP32": (-103.5, -87.4), "FP16": (-16.6, -9.71)}
# Log10 of the near-zero |x| bounds.
SIG_TINY = {"FP32": (-44.0, -4.0), "FP16": (-7.0, -3.0)}


def _act_len(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Log-uniform length in [lo, hi]."""
    return min(int(np.exp(rng.uniform(np.log(lo), np.log(hi + 1)))), hi)


def _sig_mixed(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """Ordinary data, unit to saturating scale."""
    high = float(10 ** rng.uniform(-0.5, 1.5))
    # Off-centre data skews to one side.
    low = -high * float(rng.uniform(0.0, 1.0)) if rng.random() < 0.3 else -high
    return _act_len(rng, 1, 4096), {"input_min": low, "input_max": high}


def _sig_saturate(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """|x| far past rounding to 0 or 1."""
    high = float(10 ** rng.uniform(np.log10(4 * SIG_ROUNDS[dtype]), np.log10(ACT_MAX_ABS[dtype])))
    return _act_len(rng, 8, 1024), {"input_min": -high, "input_max": high}


def _sig_knee(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """One side, just short of rounding."""
    low, high = (SIG_ROUNDS[dtype] * float(rng.uniform(*span)) for span in ((0.3, 0.5), (1.0, 1.5)))
    knobs = {"input_min": low, "input_max": high} if rng.random() < 0.5 else {"input_min": -high, "input_max": -low}
    return _act_len(rng, 8, 1024), knobs


def _sig_nonfinite(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """Inf and -Inf at random lanes."""
    # NaN is outside the kernel contract.
    length, knobs = _sig_mixed(rng, dtype)
    tokens = [str(t) for t in rng.permutation(["inf", "-inf"])[: int(rng.integers(1, 3))]]
    length = max(length, 2)
    positions = [int(p) for p in rng.choice(length, size=len(tokens), replace=False)]
    return length, {**knobs, "input_mode": "nonfinite_sweep", "nonfinite_tokens": tokens,
                    "nonfinite_positions": positions, "nonfinite_policy": "strict"}


def _sig_tail(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """Length past the last full vector."""
    lanes = TCF_LANES[dtype]
    length = lanes * int(rng.integers(0, 64)) + int(rng.integers(1, lanes))
    return length, _sig_mixed(rng, dtype)[1]


def _sig_underflow(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """Outputs at or below the subnormals."""
    low, high = SIG_SUBNORMAL[dtype]
    return _act_len(rng, 8, 1024), {"input_min": low - float(rng.uniform(0, 4)),
                                    "input_max": high + float(rng.uniform(0, 2))}


def _sig_near_zero(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """Tiny |x|, subnormals included."""
    high = float(10 ** rng.uniform(*SIG_TINY[dtype]))
    return _act_len(rng, 8, 1024), {"input_min": -high, "input_max": high}


def _sig_long(rng: np.random.Generator, dtype: str) -> tuple[int, dict]:
    """Several thousand elements."""
    return _act_len(rng, 2048, ACT_MAX_LEN), _sig_mixed(rng, dtype)[1]


# Sigmoid edge categories, highest priority first.
SIG_DRAWS: dict[str, Callable[[np.random.Generator, str], tuple[int, dict]]] = {
    "saturate": _sig_saturate, "knee": _sig_knee, "nonfinite": _sig_nonfinite, "odd_tail": _sig_tail,
    "underflow": _sig_underflow, "near_zero": _sig_near_zero, "long": _sig_long,
}
SIG_EDGES = tuple(SIG_DRAWS)


def _sig_draw(dtype: str) -> Callable[[np.random.Generator, str], dict]:
    """A float sigmoid case body."""
    def draw(rng: np.random.Generator, target: str) -> dict:
        length, knobs = SIG_DRAWS.get(target, _sig_mixed)(rng, dtype)
        return {"suite": "float", "activation_dtype": dtype, "tensor_dtypes": {"input": dtype, "output": dtype},
                "input_shape": [1, length], "activation_type": "ARM_NN_FLT_ACT_SIGMOID", "act_param": 0.0, **knobs,
                "expected_route": ACT_ROUTES[dtype]}
    return draw


def _sig_gen(dtype: str, stream: int) -> Generator:
    """Float sigmoid generator."""
    route = ACT_ROUTES[dtype]
    return Generator(
        f"sig{dtype[2:]}", "ActivationFunctions/nn_activation_float.yaml", stream, lambda mve: [route],
        _sig_draw(dtype), lambda n, routes: _edge_plan(n, routes, SIG_EDGES), "float", layerless=True,
    )


# Register new random-shape ops here.
GENERATORS: dict[tuple[str, str], Generator] = {
    ("Convolve", "S8"): Generator("conv", "ConvolutionFunctions/convolve.yaml", 0, _conv_routes, _conv_layer),
    ("DepthwiseConv", "S8"): Generator(
        "dw", "ConvolutionFunctions/depthwise_conv.yaml", 1, _dw_routes, _dw_draw,
        lambda n, routes: _edge_plan(n, routes, DW_EDGES),
    ),
    ("DepthwiseConv", "S16"): Generator("dw16", "ConvolutionFunctions/depthwise_conv.yaml", 2, _dw16_routes, _dw16_layer),
    ("TransposeConv", "S16"): Generator(
        "tc16", "ConvolutionFunctions/transpose_conv.yaml", 3, _tc16_routes, _tc16_layer, _tc16_plan,
    ),
    ("TransposeConv", "FP32"): _tcf_gen("FP32", 4),
    ("TransposeConv", "FP16"): _tcf_gen("FP16", 5),
    ("NNActivationFloat", "FP32"): _sig_gen("FP32", 6),
    ("NNActivationFloat", "FP16"): _sig_gen("FP16", 7),
    ("Softmax", "S8"): Generator(
        "sm8", "SoftmaxFunctions/softmax.yaml", 8, lambda mve: [SOFTMAX_ROUTE], _sm_draw,
        lambda n, routes: _edge_plan(n, routes, SOFTMAX_EDGES), layerless=True,
    ),
    ("Convolve", "S16"): Generator(
        "conv16", "ConvolutionFunctions/convolve.yaml", 9, _conv16_routes, _conv16_draw, edges=CONV16_EDGES,
    ),
    ("LSTMUnidirectional", "S8"): Generator(
        "lstm8", "LSTMFunctions/lstm_unidirectional.yaml", 10, lambda mve: [LSTM_ROUTE], _lstm_draw,
        lambda n, routes: _edge_plan(n, routes, LSTM_EDGES), layerless=True,
    ),
}
# (op, dtype) keys, in draw order.
OPS = tuple(GENERATORS)


def _parts(value: str | None) -> list[str]:
    return [part.strip() for part in str(value or "").split(",") if part.strip()]


def _matches(op: str, gen: Generator, wanted: str) -> bool:
    """Match --op as loaded descriptors do."""
    from helia_core_tester.generation.io.descriptors import descriptor_matches_op

    path = Path(gen.descriptor_file)
    probe = {"name": "", "operator": op, "_source_stem": path.stem, "_source_relpath": str(path)}
    # Names are drawn, so no case prefixes.
    return descriptor_matches_op(probe, wanted)


def random_case_pattern() -> re.Pattern:
    """Names of drawn cases, any op."""
    tags = "|".join(re.escape(gen.tag) for gen in GENERATORS.values())
    return re.compile(rf"rs\d+_({tags})_\d+")


def select_ops(op_filter: str | None = None, dtype_filter: str | None = None) -> tuple[tuple[str, str], ...]:
    """Generator keys matching generate filters."""
    from helia_core_tester.generation.io.dtypes import normalize_dtype

    ops, dtypes = _parts(op_filter), [normalize_dtype(d) for d in _parts(dtype_filter)]
    have = ", ".join(f"{op} {dtype}" for op, dtype in GENERATORS)
    # Every token must name a generator.
    unknown = [w for w in ops if not any(_matches(key[0], gen, w) for key, gen in GENERATORS.items())]
    if unknown:
        raise ValueError(f"No random shapes for {', '.join(unknown)}; have {have}")
    picked = tuple(
        key for key, gen in GENERATORS.items()
        if (not ops or any(_matches(key[0], gen, wanted) for wanted in ops)) and (not dtypes or key[1] in dtypes)
    )
    if not picked:
        raise ValueError(f"No random shapes for that op/dtype; have {have}")
    return picked


def op_suites(op_filter: str | None = None, dtype_filter: str | None = None) -> set[str]:
    """Generated-test suites a draw writes."""
    return {GENERATORS[key].suite for key in select_ops(op_filter, dtype_filter)}


def layer_route(op: str, layer: Layer, mve: bool, dtype: str = "S8") -> str:
    """The wrapper's direct callee."""
    if op == "TransposeConv":
        return TCF_ROUTES.get(dtype, TC16_ROUTE)
    oh, ow = layer.out_hw()
    i, o = (1, layer.h, layer.w, layer.cin), (1, oh, ow, layer.cout)
    stride, dil, pad = (layer.sh, layer.sw), (layer.dh, layer.dw), layer.pads()
    if op == "Convolve":
        route = conv_s16_route if dtype == "S16" else conv_route
        return route(i, (layer.cout, layer.kh, layer.kw, layer.cin), o, stride, pad, dil, mve)
    if dtype == "S16":
        return dw_s16_route(i, (1, layer.kh, layer.kw, layer.cout), o, stride, pad, dil, layer.mult)
    return dw_route(i, (1, layer.kh, layer.kw, layer.cout), o, stride, pad, dil, layer.mult, mve)


def footprint(op: str, layer: Layer, dtype: str = "S8") -> int:
    """Firmware workspace bytes, TCM placement."""
    oh, ow = layer.out_hw()
    idims = {"n": 1, "h": layer.h, "w": layer.w, "c": layer.cin}
    odims = {"n": 1, "h": oh, "w": ow, "c": layer.cout}
    if dtype in TCF_ROUTES:
        return _float_footprint(layer, idims, odims, 4 if dtype == "FP32" else 2)
    # Element and bias bytes.
    item, bias = (2, 8) if dtype == "S16" else (1, 4)
    if op == "Convolve":
        fdims = {"h": layer.kh, "w": layer.kw, "c": layer.cin, "n": layer.cout}
        scratch = TemplateContextBuilder.calculate_buffer_size_max(idims, fdims, odims, output_dtype=dtype)
        # S8 bridges also place weight sums.
        scratch = scratch if dtype == "S16" else _with_weight_sums(scratch, layer.cout)
        weights = layer.kh * layer.kw * layer.cin * layer.cout
    elif op == "TransposeConv":
        fdims = {"h": layer.kh, "w": layer.kw, "c": layer.cin, "n": layer.cout}
        scratch = TemplateContextBuilder.calculate_transpose_conv_buffer_size_max(
            idims, fdims, odims, output_dtype=dtype, stride_h=layer.sh, stride_w=layer.sw)
        weights = layer.kh * layer.kw * layer.cin * layer.cout
    elif dtype == "S16":
        fdims = {"n": 1, "h": layer.kh, "w": layer.kw, "c": layer.cout}
        scratch = TemplateContextBuilder.calculate_depthwise_buffer_size_max(idims, fdims, odims, output_dtype="S16")
        weights = layer.kh * layer.kw * layer.cout
    else:
        fdims = {"n": 1, "h": layer.kh, "w": layer.kw, "c": layer.cout}
        scratch = _depthwise_s8_scratch_bytes(idims, fdims, odims, ch_mult=layer.mult, stride=(layer.sh, layer.sw),
                                              padding=layer.pads(), dilation=(layer.dh, layer.dw))
        weights = layer.kh * layer.kw * layer.cout
    used = 0
    # input, weights, bias, multiplier, shift
    blobs = ((item * layer.n * layer.h * layer.w * layer.cin, item), (weights, 1), (bias * layer.cout, bias),
             *[(4 * layer.cout, 4)] * 2)
    for size, align in blobs:
        used = _align_up(used, align) + size
    used = _align_up(used, 16) + scratch
    return _align_up(used, 16) + item * layer.n * oh * ow * layer.cout


def _float_footprint(layer: Layer, idims: dict, odims: dict, item: int) -> int:
    """Float transpose conv workspace bytes."""
    idims, odims = {**idims, "n": layer.n}, {**odims, "n": layer.n}
    fdims = {"n": layer.cout, "h": layer.kh, "w": layer.kw, "c": layer.cin}
    ctx, reverse = TemplateContextBuilder.float_transpose_conv_scratch(idims, fdims, odims)
    used = 0
    # input, weights, bias
    for size, align in ((item * layer.n * layer.h * layer.w * layer.cin, item),
                        (item * layer.kh * layer.kw * layer.cin * layer.cout, item), (item * layer.cout, item)):
        used = _align_up(used, align) + size
    used = _align_up(used, 16) + _align_up(_align_up(ctx, 16) + reverse, 16)
    return _align_up(used, 16) + item * layer.n * odims["h"] * odims["w"] * layer.cout


def layer_macs(op: str, layer: Layer) -> int:
    if op == "TransposeConv":
        # Each input scatters one kernel.
        return layer.n * layer.h * layer.w * layer.cin * layer.cout * layer.kh * layer.kw
    oh, ow = layer.out_hw()
    depth = layer.cin if op == "Convolve" else 1
    return oh * ow * layer.cout * layer.kh * layer.kw * depth


def _second_moment(data: tuple[float, float], calib: tuple[float, float]) -> float:
    """E[x^2] of data clipped to calibration."""
    lo, hi = min(calib[0], 0.0), max(calib[1], 0.0)
    x = np.clip(np.linspace(*data, 257), lo, hi)
    return float(np.mean(x * x))


def _relu6_gain(op: str, layer: Layer, data: tuple, calib: tuple) -> float:
    """Gain putting pre-activation RMS near 6."""
    taps = layer.kh * layer.kw
    depth, outs = (layer.cin, layer.cout) if op in ("Convolve", "TransposeConv") else (1, layer.mult)
    fan_avg = taps * (layer.cin + outs) / 2
    # Strides spread a transpose kernel's taps.
    terms = max(taps / (layer.sh * layer.sw), 1.0) if op == "TransposeConv" else taps
    return 36.0 * fan_avg / (terms * depth * max(_second_moment(data, calib), 1e-6))


def _quant(rng: np.random.Generator, op: str, layer: Layer, dtype: str = "S8") -> dict[str, Any]:
    """Activation, clamp and quant knobs."""
    act = str(rng.choice(["NONE", "RELU", "RELU6"]))
    oh, ow = layer.out_hw()
    # Few outputs flatten under clamps.
    roomy = oh * ow * layer.cout >= 64
    # Dilated graphs keep the activation outside.
    act = act if roomy and (layer.dh, layer.dw) == (1, 1) else "NONE"
    knobs: dict[str, Any] = {"activation": act, "use_bias": bool(rng.random() < 0.85)}
    calib = (-32.0, 32.0)
    if rng.random() < 0.5:
        # Off-centre ranges give non-zero offsets.
        calib = (-float(rng.integers(0, 64)), float(rng.integers(1, 64)))
    data = calib
    if rng.random() < 0.25:
        # Wider data than calibration saturates.
        spread = float(rng.uniform(1.2, 2.5))
        data = (calib[0] * spread - 1.0, calib[1] * spread)
    knobs["calibration_range"], knobs["input_range"] = list(calib), list(data)
    if act == "RELU6":
        knobs["weight_gain"] = _relu6_gain(op, layer, data, calib) * float(rng.uniform(0.7, 2.0))
    elif rng.random() < 0.4:
        knobs["weight_gain"] = float(10 ** rng.uniform(-2, 2))
    qmax = 32767 if dtype == "S16" else 127
    # Int16 fused activations clamp at zero.
    floor = 0 if dtype == "S16" and act != "NONE" else -qmax - 1
    span = qmax + 1 - floor
    if rng.random() < 0.25 and roomy:
        low = int(rng.integers(floor, floor + span // 2))
        knobs["activation_min"] = low
        knobs["activation_max"] = int(rng.integers(low + span // 4, qmax + 1))
    elif floor == 0:
        knobs["activation_min"] = 0
    return knobs


def _descriptor(
    op: str, dtype: str, name: str, layer: Layer, knobs: dict, seed: int, route: str
) -> dict[str, Any]:
    desc: dict[str, Any] = {
        "operator": op,
        "name": name,
        "activation_dtype": dtype,
        "weight_dtype": dtype if dtype in TCF_ROUTES else "S8",
        "input_shape": [layer.n, layer.h, layer.w, layer.cin],
        "strides": [layer.sh, layer.sw],
        "padding": layer.padding,
        "dilation": [layer.dh, layer.dw],
        "shape_seed": seed,
        "expected_route": route,
        **knobs,
    }
    if op == "Convolve":
        desc["filter_shape"] = [layer.kh, layer.kw, layer.cin, layer.cout]
    elif dtype in TCF_ROUTES:
        desc["filter_shape"] = [layer.kh, layer.kw, layer.cout, layer.cin]
        desc["suite"] = "float"
        desc["tensor_dtypes"] = dict.fromkeys(("input", "output", "weights", "bias"), dtype)
    elif op == "TransposeConv":
        desc["filter_shape"] = [layer.kh, layer.kw, layer.cout, layer.cin]
        # Skip on kernels without the entry.
        desc["required_kernel_symbols"] = list(TC16_SYMBOLS)
    else:
        desc["filter_shape"] = [layer.kh, layer.kw, layer.cin, layer.mult]
        desc["depth_multiplier"] = layer.mult
    return desc


def sample_op(key: tuple[str, str], n: int, seed: int, cpu: str, workspace: int) -> list[dict[str, Any]]:
    """N descriptors for one generator, cycling routes."""
    mve = get_cpu_profile(cpu).has_mve
    gen, (op, dtype) = GENERATORS[key], key
    # One stream per op keeps ops independent.
    rng = np.random.default_rng([seed, gen.stream])
    routes, draw = gen.routes(mve), gen.draw
    targets = gen.plan(n, routes) if gen.plan else routes
    if gen.edges:
        # Own stream: shape draws stay put.
        targets = _seeded_plan(n, routes, gen.edges, np.random.default_rng([seed, gen.stream, 1]))
    cases = []
    for index in range(n):
        target = targets[index % len(targets)]
        name = f"rs{seed}_{gen.tag}_{index:03d}"
        if gen.layerless:
            case = {"operator": op, "name": name, **draw(rng, target), "shape_seed": seed}
            if target not in routes:
                case["edge"] = target
            cases.append(case)
            continue
        for _ in range(MAX_TRIES):
            layer = draw(rng, target)
            oh, ow = layer.out_hw()
            if oh < 1 or ow < 1:
                continue
            route = layer_route(op, layer, mve, dtype)
            # Edges take any of the op's routes.
            hit = route == target or (target == DW_AS_CONV and route in CONV_ROUTES) or (
                target not in routes and route in routes)
            if hit and layer_macs(op, layer) <= MAX_MACS and footprint(op, layer, dtype) <= workspace:
                break
        else:
            raise RuntimeError(f"No {op} {dtype} shape for route {target}")
        knobs = layer.knobs or (_float_knobs(rng, layer) if gen.suite == "float" else _quant(rng, op, layer, dtype))
        case = _descriptor(op, dtype, name, layer, knobs, seed, route)
        if target not in routes:
            case["edge"] = target
        cases.append(case)
    return cases


def min_workspace(cpu: str) -> int:
    """Smallest board workspace for cpu."""
    from helia_core_tester.hardware.boards import load_board_table

    boards = load_board_table()
    sizes = [b.workspace_bytes for b in boards if normalize_cpu(b.cpu) == normalize_cpu(cpu)]
    # FVP-only CPUs: smallest of all.
    return min(sizes or [b.workspace_bytes for b in boards])


def sample_cases(
    n: int, seed: int, cpu: str = "cortex-m55", ops: tuple[tuple[str, str], ...] = OPS
) -> list[dict[str, Any]]:
    """N descriptors per generator, deterministic in seed."""
    workspace = min_workspace(cpu)
    return [case for key in ops for case in sample_op(key, n, seed, cpu, workspace)]


def route_counts(cases: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Cases per route, per op."""
    counts: dict[str, Counter] = {}
    for case in cases:
        counts.setdefault(case["operator"], Counter())[case["expected_route"]] += 1
    return {op: dict(sorted(c.items())) for op, c in sorted(counts.items())}


def write_cases(root: Path, cases: list[dict[str, Any]], header: dict[str, Any], cpu: str) -> Path:
    """Write descriptors and summary; return descriptors dir."""
    shutil.rmtree(root, ignore_errors=True)
    descriptors = root / "descriptors"
    by_file: dict[str, list] = {}
    for case in cases:
        key = case["operator"], case["activation_dtype"]
        by_file.setdefault(GENERATORS[key].descriptor_file, []).append(case)
    for relpath, docs in by_file.items():
        path = descriptors / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump_all(docs, sort_keys=False))
    dtypes: dict[str, dict[str, None]] = {}
    for case in cases:
        dtypes.setdefault(case["operator"], {})[case["activation_dtype"]] = None
    ops = {op: ",".join(seen) for op, seen in dtypes.items()}
    summary = {**header, "cpu": normalize_cpu(cpu), "cases": len(cases), "ops": dict(sorted(ops.items())),
               "routes": route_counts(cases)}
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Random shapes ({json.dumps(header)}): {json.dumps(summary['routes'])}")
    return descriptors


def prepare_shapes(repo_root: Path, n: int, seed: int, cpu: str, ops: tuple[tuple[str, str], ...] = OPS) -> Path:
    """Sample and write cases; return descriptors dir."""
    root = artifacts_root(repo_root) / "random_shapes" / f"s{seed}" / normalize_cpu(cpu)
    return write_cases(root, sample_cases(n, seed, cpu, ops), {"shape_seed": seed}, cpu)


def hidden_secret(raw: str | None = None) -> bytes:
    """Secret seed, by default from the environment."""
    secret = (os.environ.get(SECRET_ENV, "") if raw is None else raw).strip()
    if len(secret) < MIN_SECRET:
        raise ValueError(f"{SECRET_ENV} needs {MIN_SECRET}+ characters")
    return secret.encode()


def seed_commitment(secret: bytes) -> str:
    """Public hash of the secret."""
    return hashlib.sha256(b"hct-hidden-commit\0" + secret).hexdigest()


def hidden_cases(n: int, secret: bytes, cpu: str, ops: tuple[tuple[str, str], ...] = OPS) -> list[dict[str, Any]]:
    """Secret-seeded cases with opaque ids."""
    seed = int.from_bytes(hashlib.sha256(b"hct-hidden-seed\0" + secret).digest(), "big")
    cases = sample_cases(n, seed, cpu, ops)
    for case in cases:
        # Keyed hash hides seed and index.
        case["name"] = "h" + hmac.new(secret, case["name"].encode(), "sha256").hexdigest()[:HIDDEN_ID_HEX]
        del case["shape_seed"]
    return cases


def check_hidden_paths(hidden_dir: Path, repo_root: Path, cpu: str, suite: str = "int") -> None:
    """Refuse hidden writes that could touch the checkout."""
    from helia_core_tester.core.path_layout import generated_tests_dir, generation_report_dir

    root, repo = Path(hidden_dir).resolve(), Path(repo_root).resolve()
    # Deleting either would reach the other.
    if root.is_relative_to(repo) or repo.is_relative_to(root):
        raise ValueError(f"{root} must neither hold nor sit inside the checkout")
    for target in (
        generated_tests_dir(root, normalize_cpu(cpu), suite=suite),
        hidden_root(root, cpu),
        generation_report_dir(root, normalize_cpu(cpu), suite=suite),
    ):
        _refuse_links(root, target)


def _refuse_links(root: Path, target: Path) -> None:
    """Refuse any link from root through target."""
    path = root
    for part in target.relative_to(root).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"{path} is a symlink; hidden trees allow none")
    if not target.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        for name in (*dirnames, *filenames):
            entry = Path(dirpath) / name
            if entry.is_symlink():
                raise ValueError(f"{entry} is a symlink; hidden trees allow none")
            # In-place writes would reach the other name.
            if entry.is_file() and entry.lstat().st_nlink > 1:
                raise ValueError(f"{entry} is hard-linked; hidden trees allow none")


def hidden_root(hidden_dir: Path, cpu: str) -> Path:
    """Hidden descriptors and summary for cpu."""
    # The hidden dir mirrors a tester root.
    return artifacts_root(hidden_dir) / "random_shapes" / normalize_cpu(cpu)


def prepare_hidden(hidden_dir: Path, n: int, cpu: str, ops: tuple[tuple[str, str], ...] = OPS) -> Path:
    """Write hidden cases; return descriptors dir."""
    secret = hidden_secret()
    root = hidden_root(hidden_dir, cpu)
    return write_cases(root, hidden_cases(n, secret, cpu, ops), {"seed_commitment": seed_commitment(secret)}, cpu)
