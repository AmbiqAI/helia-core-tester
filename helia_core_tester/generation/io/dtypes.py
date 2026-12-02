"""Resolved descriptor dtype and comparison helpers."""

from __future__ import annotations

from typing import Any, Dict, Mapping


TENSOR_DTYPE_KEYS = ("input", "output", "weights", "bias")
ALLOWED_TENSOR_DTYPES = ("FP32", "FP16", "S8", "S16", "S32", "S4", "U16", "BOOL")
# Element types only a pack case resolves from its contract; operator descriptors cannot name them (schema.json).
PACK_DTYPES = ("FP64", "U8", "U32", "S64")
LEGACY_ACTIVATION_DTYPES = ("S8", "S16", "S32")
LEGACY_WEIGHT_DTYPES = ("S4", "S8")

FLOAT_DTYPES = frozenset({"FP32", "FP16"})
INTEGER_DTYPES = frozenset({"S8", "S16", "S32", "S4", "U16"})
_RESOLVED_FLOAT_DTYPES = FLOAT_DTYPES | {"FP64"}
_RESOLVED_INTEGER_DTYPES = INTEGER_DTYPES | {"U8", "U32", "S64"}

_DTYPE_TO_C_TYPE = {
    "FP32": "float",
    "FP16": "float16_t",
    "S8": "int8_t",
    "S16": "int16_t",
    "S32": "int32_t",
    "S4": "int8_t",
    "U16": "uint16_t",
    "BOOL": "bool",
    "FP64": "float64_t",
    "U8": "uint8_t",
    "U32": "uint32_t",
    "S64": "int64_t",
}

# torch.testing.assert_close's defaults. A descriptor may only tighten them; a generator widens them only by a
# bound it derives for an exact golden (kernel_faithful.bounded_context).
_DEFAULT_FLOAT_COMPARISON = {
    "FP32": {"atol": 1.0e-5, "rtol": 1.3e-6},
    "FP16": {"atol": 1.0e-5, "rtol": 1.0e-3},
    "FP64": {"atol": 1.0e-7, "rtol": 1.0e-7},
}


def normalize_dtype(dtype: str) -> str:
    normalized = str(dtype).upper()
    if normalized not in ALLOWED_TENSOR_DTYPES and normalized not in PACK_DTYPES:
        raise ValueError(f"Unsupported tensor dtype: {dtype}")
    return normalized


def normalize_tensor_dtypes(tensor_dtypes: Mapping[str, Any] | None) -> Dict[str, str]:
    if tensor_dtypes is None:
        return {}
    normalized: Dict[str, str] = {}
    for role, dtype in tensor_dtypes.items():
        role_key = str(role).lower()
        if role_key not in TENSOR_DTYPE_KEYS:
            raise ValueError(
                f"Unsupported tensor_dtypes role: {role}. "
                f"Expected one of {', '.join(TENSOR_DTYPE_KEYS)}"
            )
        normalized[role_key] = normalize_dtype(str(dtype))
    return normalized


def descriptor_dtype_to_c_type(dtype: str) -> str:
    return _DTYPE_TO_C_TYPE[normalize_dtype(dtype)]


def is_float_dtype(dtype: str) -> bool:
    return normalize_dtype(dtype) in _RESOLVED_FLOAT_DTYPES


def is_integer_dtype(dtype: str) -> bool:
    return normalize_dtype(dtype) in _RESOLVED_INTEGER_DTYPES


def _legacy_tensor_dtypes(desc: Mapping[str, Any]) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    operator = str(desc.get("operator", ""))
    activation_dtype = desc.get("activation_dtype")
    weight_dtype = desc.get("weight_dtype")

    if operator == "Quantize":
        resolved["input"] = "FP32"
        if activation_dtype is not None:
            resolved["output"] = normalize_dtype(str(activation_dtype))
    elif operator == "Dequantize":
        if activation_dtype is not None:
            resolved["input"] = normalize_dtype(str(activation_dtype))
        resolved["output"] = "FP32"
    else:
        if activation_dtype is not None:
            normalized_activation = normalize_dtype(str(activation_dtype))
            resolved["input"] = normalized_activation
            resolved["output"] = normalized_activation

    if weight_dtype is not None:
        resolved["weights"] = normalize_dtype(str(weight_dtype))

    return resolved


def resolve_tensor_dtypes(desc: Mapping[str, Any]) -> Dict[str, str]:
    resolved = _legacy_tensor_dtypes(desc)
    resolved.update(normalize_tensor_dtypes(desc.get("tensor_dtypes")))

    if "input" not in resolved:
        raise ValueError("Descriptor must resolve an input tensor dtype")
    if "output" not in resolved:
        resolved["output"] = resolved["input"]

    return resolved


def derive_legacy_activation_dtype(desc: Mapping[str, Any], resolved: Mapping[str, str]) -> str | None:
    if desc.get("activation_dtype") is not None:
        return normalize_dtype(str(desc["activation_dtype"]))
    operator = str(desc.get("operator", ""))
    if operator in {"Quantize", "CastBool", "CountTrue"}:
        return resolved.get("output")
    if operator == "Dequantize":
        return resolved.get("input")
    return resolved.get("input")


def derive_legacy_weight_dtype(desc: Mapping[str, Any], resolved: Mapping[str, str]) -> str | None:
    if desc.get("weight_dtype") is not None:
        return normalize_dtype(str(desc["weight_dtype"]))
    return resolved.get("weights")


def get_resolved_tensor_dtype(desc: Mapping[str, Any], role: str, default: str | None = None) -> str:
    resolved = desc.get("resolved_tensor_dtypes") or resolve_tensor_dtypes(desc)
    dtype = resolved.get(str(role).lower())
    if dtype is None:
        if default is None:
            raise KeyError(f"Descriptor is missing resolved dtype for role '{role}'")
        return normalize_dtype(default)
    return normalize_dtype(dtype)


# Single source of truth for per-operator integer comparison tolerance.
# Both resolve_comparison() (hardware bridge manifest) and
# template_context.py's infer_validation_tolerance() (FVP codegen) read this
# table, so both paths always validate a given case under the same tolerance.
#
# Operators that historically relied on the template's implicit tolerance-1
# fallback are listed explicitly below so generated C, sidecars, and streamed
# hardware manifests all consume the same resolved comparison object.
_OPERATOR_TOLERANCE_OVERRIDES: Dict[str, int] = {
    # LUT-style requantization with a scalar-vs-MVE rounding divergence of 1 LSB
    # observed on real Apollo510 hardware against the scalar golden.
    "LeakyRelu": 1,
    "HardSwishCompat": 1,
    # Exact match required, even though hardware has been observed to
    # diverge by up to 2 LSB on the dilation/non-optimized path.
    "DepthwiseConv": 0,
    # Pure byte-copy/index-permutation kernels (arm_reshape_s8,
    # arm_concatenation_s8, arm_split_s8, arm_pad_s8, arm_transpose_*,
    # arm_strided_slice_*, arm_space_to_depth_s8, arm_batch_to_space_nd_s8,
    # arm_space_to_batch_nd_s8) -- no requantization/rounding, so exact
    # match is expected.
    "Reshape": 0,
    "Concatenation": 0,
    "Split": 0,
    "Pad": 0,
    "Transpose": 0,
    "StridedSlice": 0,
    "Squeeze": 0,
    "SpaceToDepth": 0,
    "BatchToSpaceND": 0,
    "SpaceToBatchND": 0,
    # Kernel rounds 1 LSB off TFLite.
    "Convolve": 1,
    "TransposeConv": 1,
    "Mean": 1,
    "Quantize": 1,
    # Exact on MVE, DSP and pure C.
    "PReLU": 0,
    "FullyConnected": 0,
    "BatchMatMul": 0,
    "AvgPool": 0,
    "MaxPool": 0,
    "Logistic": 0,
    "Relu": 0,
    "Relu6": 0,
    "Tanh": 0,
    "ReduceMax": 0,
    "ReduceMin": 0,
    "Sub": 0,
    # Unmeasured off MVE: keep 1 LSB.
    "Softmax": 1,
    "HardSwish": 1,
    "MinMax": 1,
}

# Per-operator tolerance overrides that apply only when the resolved output
# dtype is S16 (int16_t). Distinct from _OPERATOR_TOLERANCE_OVERRIDES because
# s8 and s16 outputs take different kernels.
_OPERATOR_INT16_TOLERANCE_OVERRIDES: Dict[str, int] = {
    # Kernel rounds 1 LSB off TFLite.
    "FullyConnected": 1,
    "Convolve": 0,
    # Direct kernel; bit-exact with TFLite.
    "TransposeConv": 0,
    "Abs": 0,
    "Add": 0,
    "SquaredDifference": 0,
}


def has_int_tolerance_override(operator: str, output_dtype: str) -> bool:
    """True if ``operator`` has an explicit tolerance entry (including an
    explicit 0, e.g. DepthwiseConv) for the given resolved ``output_dtype`` --
    as opposed to no entry at all, which falls back to each caller's own
    default (see the KNOWN GAP note above _OPERATOR_TOLERANCE_OVERRIDES).
    """
    normalized_output = normalize_dtype(output_dtype)
    if normalized_output == "S16" and operator in _OPERATOR_INT16_TOLERANCE_OVERRIDES:
        return True
    return operator in _OPERATOR_TOLERANCE_OVERRIDES


def default_int_tolerance(operator: str, output_dtype: str) -> int:
    """Return the single-source-of-truth integer comparison tolerance for
    ``operator`` (as declared in a descriptor's ``operator`` field) given its
    resolved ``output_dtype``. Used identically by generation's FVP validation
    codegen (template_context.py) and by resolve_comparison() below, so both
    paths always agree. Returns 0 if no explicit override exists; callers
    that need to distinguish "no override" from "explicit override of 0"
    should check has_int_tolerance_override() first.
    """
    normalized_output = normalize_dtype(output_dtype)
    if normalized_output == "S16" and operator in _OPERATOR_INT16_TOLERANCE_OVERRIDES:
        return _OPERATOR_INT16_TOLERANCE_OVERRIDES[operator]
    return _OPERATOR_TOLERANCE_OVERRIDES.get(operator, 0)


def default_comparison_for_dtype(dtype: str) -> Dict[str, Any]:
    normalized = normalize_dtype(dtype)
    if normalized in _RESOLVED_FLOAT_DTYPES:
        defaults = _DEFAULT_FLOAT_COMPARISON[normalized]
        return {
            "mode": "float",
            "atol": float(defaults["atol"]),
            "rtol": float(defaults["rtol"]),
        }
    if normalized == "BOOL":
        return {"mode": "bool"}
    return {"mode": "exact_int"}


def resolve_comparison(desc: Mapping[str, Any], resolved_tensor_dtypes: Mapping[str, str] | None = None) -> Dict[str, Any]:
    resolved = dict(resolved_tensor_dtypes or desc.get("resolved_tensor_dtypes") or resolve_tensor_dtypes(desc))
    comparison = default_comparison_for_dtype(resolved["output"])
    user_config = desc.get("comparison")
    if comparison["mode"] == "exact_int" and not isinstance(user_config, Mapping):
        # No explicit per-descriptor override -- fall back to the single-source-of-truth
        # per-operator tolerance policy (see _OPERATOR_TOLERANCE_OVERRIDES above) instead of
        # silently defaulting to zero tolerance. A tolerance of 0 is functionally identical
        # to exact_int, so operators with no override (the common case) are unaffected.
        operator = str(desc.get("operator", ""))
        tolerance = default_int_tolerance(operator, resolved["output"])
        if tolerance > 0:
            return {"mode": "tolerant_int", "tolerance": tolerance}
        return comparison
    if not isinstance(user_config, Mapping):
        return comparison
    if comparison["mode"] == "exact_int":
        if user_config.get("tolerance") is not None:
            comparison = {
                "mode": "tolerant_int",
                "tolerance": int(user_config["tolerance"]),
            }
        return comparison
    if comparison["mode"] == "float":
        if user_config.get("atol") is not None:
            comparison["atol"] = float(user_config["atol"])
        if user_config.get("rtol") is not None:
            comparison["rtol"] = float(user_config["rtol"])
    return comparison


def case_dtype(desc: Mapping[str, Any]) -> str | None:
    """Kernel-name dtype: S4 weights, else activations."""
    # arm_convolve_s4 takes s8 activations.
    resolved = desc.get("resolved_tensor_dtypes") or resolve_tensor_dtypes(desc)
    if resolved.get("weights") == "S4":
        return "S4"
    return derive_legacy_activation_dtype(desc, resolved)


def descriptor_matches_dtype_filter(desc: Mapping[str, Any], dtype: str) -> bool:
    return case_dtype(desc) == normalize_dtype(dtype)
