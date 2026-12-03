"""The bilinear resize goldens: the C reference's resize_bilinear_s8 (TFLite's ResizeBilinearInteger) and
resize_bilinear_f16/f32 (the kernel's sampling, an exact four-tap sum)."""

import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from helia_core_tester.generation.io.descriptors import load_descriptor
from helia_core_tester.generation.ops.catalog import get_operator_spec
from helia_core_tester.generation.ops.ReshapeFunctions.resize_bilinear import OpResizeBilinear
from helia_core_tester.generation.reference.bindings import ReferenceKernelError, get_bindings
from helia_core_tester.hardware.generated_test_bridge import _extract_typed_array

_ROOT = Path(__file__).resolve().parents[2]
_DESCRIPTORS = _ROOT / "assets" / "descriptors" / "ReshapeFunctions" / "resize_bilinear.yaml"
_FLOAT_DESCRIPTORS = _ROOT / "assets" / "descriptors" / "ReshapeFunctions" / "resize_bilinear_float.yaml"


def _resize(x, size, align=False, half=False):
    return get_bindings().run(
        "resize_bilinear_s8", {"align_corners": int(align), "half_pixel_centers": int(half)},
        {"input": np.ascontiguousarray(x, dtype=np.int8)},
        {"output": (x.shape[0], size[0], size[1], x.shape[3])})["output"]


def _axis(value, scale, half, size):
    scaled = value * scale + scale // 2 - (1 << 9) if half else value * scale
    lo = max(int(scaled / (1 << 10)), 0)
    hi = min(int((scaled + (1 << 10) - 1) / (1 << 10)), size - 1)
    return scaled, lo, hi


def _scale(in_size, out_size, align):
    if align and out_size > 1:
        return ((1 << 10) * (in_size - 1) + (out_size - 1) // 2) // (out_size - 1)
    return ((1 << 10) * in_size + out_size // 2) // out_size


def _model(x, size, align, half):
    """TFLite reference_ops::ResizeBilinearInteger, element by element (C division truncates toward zero)."""
    n, ih, iw, c = x.shape
    oh, ow = size
    sh, sw = _scale(ih, oh, align), _scale(iw, ow, align)
    out = np.zeros((n, oh, ow, c), np.int8)
    for b in range(n):
        for y in range(oh):
            ys, y0, y1 = _axis(y, sh, half, ih)
            fy = ys - (1 << 10) * y0
            for xo in range(ow):
                xs, x0, x1 = _axis(xo, sw, half, iw)
                fx = xs - (1 << 10) * x0
                for ch in range(c):
                    total = (int(x[b, y0, x0, ch]) * ((1 << 10) - fy) * ((1 << 10) - fx)
                             + int(x[b, y1, x0, ch]) * fy * ((1 << 10) - fx)
                             + int(x[b, y0, x1, ch]) * ((1 << 10) - fy) * fx
                             + int(x[b, y1, x1, ch]) * fy * fx)
                    rounding = (1 << 19) if total > 0 else -(1 << 19)
                    out[b, y, xo, ch] = int((total + rounding) / (1 << 20))
    return out


@pytest.mark.parametrize(
    "align,half,expected",
    [
        # The values LiteRT's builtin reference kernel gave for this input before the C reference.
        (False, False, [0, 6, 12, 12]),
        (False, True, [0, 3, 9, 12]),
        (True, False, [0, 4, 8, 12]),
    ],
)
def test_coordinate_options_match_the_litert_values(align, half, expected):
    x = np.array([0, 12], dtype=np.int8).reshape(1, 1, 2, 1)
    np.testing.assert_array_equal(_resize(x, (1, 4), align, half).reshape(-1), expected)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("align,half", [(False, False), (False, True), (True, False)])
def test_reference_matches_the_integer_model(seed, align, half):
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(1, 3)), int(rng.integers(1, 6)), int(rng.integers(1, 6)), int(rng.integers(1, 4)))
    size = (int(rng.integers(1, 11)), int(rng.integers(1, 11)))
    x = rng.integers(-128, 128, shape, dtype=np.int8)
    np.testing.assert_array_equal(_resize(x, size, align, half), _model(x, size, align, half))


@pytest.mark.parametrize("value", [-128, 127])
def test_a_constant_input_resizes_to_itself_at_the_dtype_limits(value):
    x = np.full((1, 3, 2, 2), value, np.int8)
    for align, half in ((False, False), (False, True), (True, False)):
        assert np.all(_resize(x, (7, 5), align, half) == value)


@pytest.mark.parametrize(
    "params",
    [{"align_corners": 1, "half_pixel_centers": 1}, {"align_corners": 2, "half_pixel_centers": 0}],
)
def test_reference_rejects_invalid_options(params):
    with pytest.raises(ReferenceKernelError, match="E_PARAM"):
        get_bindings().run("resize_bilinear_s8", params, {"input": np.zeros((1, 2, 2, 1), np.int8)},
                           {"output": (1, 4, 4, 1)})


def test_reference_rejects_a_channel_count_change():
    with pytest.raises(ReferenceKernelError, match="E_SHAPE"):
        get_bindings().run("resize_bilinear_s8", {"align_corners": 0, "half_pixel_centers": 0},
                           {"input": np.zeros((1, 2, 2, 3), np.int8)}, {"output": (1, 4, 4, 2)})


def _op(desc):
    return OpResizeBilinear(dict(desc), seed=500, target_cpu="cortex-m55")


@pytest.mark.parametrize(
    "desc,match",
    [
        ({"activation_dtype": "S16"}, "require S8"),
        ({"hint": {"kernel": "arm_resize_bilinear_s16"}}, "unsupported bilinear entry"),
        ({"size": [0, 4]}, "size must be two positive dims"),
        ({"input_shape": [1, 2, 2]}, "input_shape must be four positive dims"),
        ({"align_corners": True, "half_pixel_centers": True}, "cannot both be set"),
    ],
)
def test_bilinear_rejects_invalid_descriptors_before_generating(tmp_path, desc, match):
    base = {"name": "rb", "operator": "ResizeBilinear", "input_shape": [1, 1, 2, 1], "size": [1, 4]}
    with pytest.raises(ValueError, match=match):
        _op({**base, **desc}).generate_c_files(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("desc", [d for d in yaml.safe_load_all(_DESCRIPTORS.read_text()) if d],
                         ids=lambda d: d["name"])
def test_descriptor_golden_is_the_recorded_reference_call(tmp_path, desc):
    op = _op(desc)
    op.generate_c_files(tmp_path)
    call = op.reference
    assert call is not None and call.entry == "resize_bilinear_s8"
    x = call.inputs["input"]
    want = _model(x, desc["size"], bool(desc.get("align_corners")), bool(desc.get("half_pixel_centers")))
    np.testing.assert_array_equal(call.output(), want)
    assert not list(tmp_path.rglob("*.tflite"))


def _float_axis(pos, in_size, out_size, align, half):
    """arm_nn_bilinear_resize's coordinate: exact samples on the reduced grid, else TFLite's binary32 position."""
    numerator, denominator = (in_size - 1, out_size - 1) if align and out_size > 1 else (in_size, out_size)
    g = int(np.gcd(numerator, denominator))
    out_step, in_step = denominator // g, numerator // g
    first = (0, 0) if not half else (out_step // 2, in_step // 2) if out_step & in_step & 1 else None
    if first is not None and pos >= first[0] and (pos - first[0]) % out_step == 0:
        sample = first[1] + (pos - first[0]) // out_step * in_step
        return sample, sample, np.float32(0)
    scale = np.float32(numerator) / np.float32(denominator)
    x = (np.float32(pos) + np.float32(0.5)) * scale - np.float32(0.5) if half else np.float32(pos) * scale
    if x <= 0:
        return 0, 0, np.float32(0)
    lo = int(x)
    if lo >= in_size - 1:
        return in_size - 1, in_size - 1, np.float32(0)
    fraction = np.float32(x - np.float32(lo))
    return lo, lo + int(fraction > 0), fraction


def _float_model(x, size, align, half):
    """The four-tap sum with the kernel's binary32 weights, exact, rounded once to the storage dtype."""
    n, ih, iw, c = x.shape
    oh, ow = size
    if (ih, iw) == (oh, ow):
        return x.copy()
    out = np.zeros((n, oh, ow, c), x.dtype)
    one = np.float32(1)
    for y in range(oh):
        y0, y1, fy = (0, 0, np.float32(0)) if ih == iw == 1 else _float_axis(y, ih, oh, align, half)
        for xo in range(ow):
            x0, x1, fx = (0, 0, np.float32(0)) if ih == iw == 1 else _float_axis(xo, iw, ow, align, half)
            w = [(one - fy) * (one - fx), fy * (one - fx), (one - fy) * fx, fy * fx]
            taps = [x[:, y0, x0], x[:, y1, x0], x[:, y0, x1], x[:, y1, x1]]
            total = sum(t.astype(np.float64) * np.float64(wi) for t, wi in zip(taps, w))
            out[:, y, xo] = total.astype(np.float32).astype(x.dtype)
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("align,half", [(False, False), (False, True), (True, False)])
def test_float_reference_matches_the_sampling_model(dtype, seed, align, half):
    rng = np.random.default_rng(seed)
    shape = (int(rng.integers(1, 3)), int(rng.integers(1, 6)), int(rng.integers(1, 6)), int(rng.integers(1, 4)))
    size = (int(rng.integers(1, 11)), int(rng.integers(1, 11)))
    x = rng.uniform(-2, 2, shape).astype(dtype)
    entry = "resize_bilinear_f32" if dtype == np.float32 else "resize_bilinear_f16"
    got = get_bindings().run(entry, {"align_corners": int(align), "half_pixel_centers": int(half)}, {"input": x},
                             {"output": (shape[0], size[0], size[1], shape[3])})["output"]
    np.testing.assert_array_equal(got, _float_model(x, size, align, half))


def test_float_reference_refuses_a_dtype_mismatch():
    with pytest.raises(TypeError, match="must be float32"):
        get_bindings().run("resize_bilinear_f32", {"align_corners": 0, "half_pixel_centers": 0},
                           {"input": np.zeros((1, 2, 2, 1), np.float16)}, {"output": (1, 4, 4, 1)})


@pytest.mark.parametrize("desc", [d for d in yaml.safe_load_all(_FLOAT_DESCRIPTORS.read_text()) if d],
                         ids=lambda d: d["name"])
def test_float_descriptor_generates_direct_call_and_reference(tmp_path, desc):
    assert "ReshapeFunctions/resize_bilinear_float.yaml" in get_operator_spec("ResizeBilinear").descriptor_relpaths
    bits = 16 if desc["tensor_dtypes"]["input"] == "FP16" else 32
    symbol = f"arm_resize_bilinear_f{bits}"
    assert desc["required_kernel_symbols"] == [symbol]
    op = _op(desc)
    op.generate_c_files(tmp_path)
    name = desc["name"]
    source = (tmp_path / f"{name}_resize_bilinear.c").read_text()
    header = (tmp_path / "includes" / f"{name}_resize_bilinear.h").read_text()
    assert f"{symbol}(" in source
    storage = "float16_t" if bits == 16 else "(?:float|float32_t)"
    assert re.search(rf"\b{storage} {name}_expected_output\[\]", header)
    call = op.reference
    assert call.entry == f"resize_bilinear_f{bits}"
    want = _float_model(call.inputs["input"], desc["size"], bool(desc.get("align_corners")),
                        bool(desc.get("half_pixel_centers")))
    np.testing.assert_array_equal(call.output(), want)
    assert not list(tmp_path.rglob("*.tflite"))


def test_fp16_half_pixel_native_rounding_is_within_the_derived_bound(tmp_path):
    name = "resize_bilinear_half_pixel_f16"
    desc = next(d for d in load_descriptor(str(_FLOAT_DESCRIPTORS)) if d["name"] == name)
    seed = 5940
    op = OpResizeBilinear(desc, seed=seed, target_cpu="cortex-m55")
    op.generate_c_files(tmp_path)
    stored = np.random.default_rng(seed).uniform(-2, 2, desc["input_shape"]).astype(np.float16)
    header = (tmp_path / "includes" / f"{name}_resize_bilinear.h").read_text()
    np.testing.assert_array_equal(_extract_typed_array(header, f"{name}_input", "FP16"), stored.ravel())
    golden = _extract_typed_array(header, f"{name}_expected_output", "FP16").reshape(2, 6, 10, 9)

    # Output (3, 3) samples input (1.25, 1.25). Round each weight, product and sum in binary16, in the
    # scalar kernel's top-left, bottom-left, top-right, bottom-right order.
    samples = stored[1, 1:3, 1:3, 3].T.ravel()
    weights = np.array([9, 3, 3, 1], dtype=np.float16) / 16
    native = float(np.add.accumulate(samples * weights, dtype=np.float16)[-1])
    expected = float(golden[1, 3, 3, 3])
    source = (tmp_path / f"{name}_resize_bilinear.c").read_text()
    call = re.search(r"HELIA_VALIDATE_OUTPUTS\(\s*FLOAT,[^,]*,[^,]*,[^,]*,[^,]*,\s*([0-9.e+-]+)f,\s*([0-9.e+-]+)f", source)
    atol, rtol = float(call.group(1)), float(call.group(2))
    assert abs(native - expected) <= atol + rtol * abs(expected)
    # The bound is the derived one, wider than assert_close's float16 defaults, not a hand-set override.
    assert atol > 1e-5 and "comparison" not in desc
