"""SquaredDifference operation implementation."""

from pathlib import Path
from helia_core_tester.generation.ops._shared.binary_basic_math_base import BinaryBasicMathBase, broadcast_cmsis_dims
from typing import Any, Dict, Tuple
import numpy as np


FLOAT_DTYPES = {"FP16": np.float16, "FP32": np.float32}

# The s8 inputs carry a moderate asymmetric zero point rather than the -128 the
# output legitimately uses (squared difference being non-negative). -128 would
# pin every input lane to a non-negative post-offset value and hide the
# sign-dependent kernel paths, while 0 would leave the input offset term dead in
# every s8 case; -40 does neither (hct#81).
SQUARED_DIFFERENCE_QUANT_PRESETS = {
    "int8": {
        "input_1_quant": ([1.0 / 128.0], [-40]),
        "input_2_quant": ([1.0 / 256.0], [-40]),
        "output_quant": ([1.0 / 64.0], [-128]),
    },
    "int16": {
        "input_1_quant": ([1.0 / 32768.0], [0]),
        "input_2_quant": ([1.0 / 65536.0], [0]),
        "output_quant": ([1.0 / 32768.0], [0]),
    },
}


# A relu-shaped input range: the zero point sits at the bottom of the domain, so
# every post-offset lane is non-negative. Two s8 cases keep it deliberately, to
# hold the regime the upstream reference vectors for this kernel were captured
# in; they declare operand_sign_span_exempt for it.
SQUARED_DIFFERENCE_QUANT_PRESET_VARIANTS = {
    "relu_range": {
        "int8": {
            "input_1_quant": ([1.0 / 128.0], [-128]),
            "input_2_quant": ([1.0 / 256.0], [-128]),
            "output_quant": ([1.0 / 64.0], [-128]),
        },
    },
}


def squared_difference_quant_preset(dtype: str, quant_preset: str = "default") -> dict:
    """Quantization preset for a SquaredDifference case, by dtype and variant."""
    if quant_preset == "default":
        return SQUARED_DIFFERENCE_QUANT_PRESETS[dtype]
    try:
        return SQUARED_DIFFERENCE_QUANT_PRESET_VARIANTS[quant_preset][dtype]
    except KeyError:
        raise ValueError(
            f"SquaredDifference has no '{quant_preset}' quantization preset for {dtype}; "
            f"variants: {sorted(SQUARED_DIFFERENCE_QUANT_PRESET_VARIANTS)}"
        ) from None


class OpSquaredDifference(BinaryBasicMathBase):
    """SquaredDifference operation."""

    SIGN_SPAN_OPERANDS = ("input_1", "input_2")
    # Argument faults the flat float kernel diagnoses with ARM_CMSIS_NN_ARG_ERROR
    # (ns-cmsis-nn#490): each NULL pointer on its own, so every operand of the
    # guard's short-circuit chain is the one that trips it, plus the two sides of
    # `block_size < 1`.
    FAULT_KINDS = ("null_input_1", "null_input_2", "null_output", "zero_block", "negative_block")

    def uses_reference(self) -> bool:
        return True

    def _select_cmsis_squared_difference_kernel(self) -> Dict[str, str]:
        """
        Select appropriate CMSIS-NN kernel function for SquaredDifference operation.
        
        Returns:
            Dictionary with kernel_fn, input_c_type, output_c_type
        """
        activation_dtype = self.tensor_dtype("input", default=str(self.desc.get('activation_dtype', 'S8')))
        
        if activation_dtype == 'S8':
            return {
                'kernel_fn': 'arm_squared_difference_s8',
                'input_c_type': 'int8_t',
                'output_c_type': 'int8_t',
                'float_kernel': False,
            }
        elif activation_dtype == 'S16':
            call_style = self.desc.get("hint", {}).get("call_style", "")
            if str(call_style).lower() == "elementwise":
                return {
                    'kernel_fn': 'arm_elementwise_squared_difference_s16',
                    'input_c_type': 'int16_t',
                    'output_c_type': 'int16_t',
                    'float_kernel': False,
                }
            return {
                'kernel_fn': 'arm_squared_difference_s16',
                'input_c_type': 'int16_t',
                'output_c_type': 'int16_t',
                'float_kernel': False,
            }
        elif activation_dtype in FLOAT_DTYPES:
            output_dtype = self.tensor_dtype("output", default=activation_dtype)
            if output_dtype != activation_dtype:
                raise ValueError(
                    f"Descriptor {self.desc.get('name')!r}: SquaredDifference float kernels take "
                    f"one storage dtype, got input {activation_dtype} and output {output_dtype}"
                )
            broadcast = self._float_broadcast_call(auto_on_shape_mismatch=True)
            suffix = "f16" if activation_dtype == "FP16" else "f32"
            c_type = self.tensor_c_type("input", default=activation_dtype)
            return {
                'kernel_fn': f"arm_elementwise_squared_difference_{'broadcast_' if broadcast else ''}{suffix}",
                'input_c_type': c_type,
                'output_c_type': c_type,
                'float_kernel': True,
                'broadcast': broadcast,
            }
        else:
            raise NotImplementedError(f"Unsupported SquaredDifference dtype: {activation_dtype}")

    def _check_fault_reachable(self, kind: str, kernel_info: Dict[str, Any]) -> None:
        """Reject fault kinds the selected kernel does not diagnose.

        Both float APIs diagnose null data pointers. Only the flat API accepts a block
        size. The integer signatures use a different calling convention.
        """
        if kernel_info.get("broadcast") and kind in {"zero_block", "negative_block"}:
            raise self.fault_unreachable(kind, "broadcast squared difference takes shapes and has no block size")
        if not kernel_info["float_kernel"]:
            raise self.fault_unreachable(
                kind, f"{kernel_info['kernel_fn']} is not covered by the float fault edits"
            )

    def _float_operands(
        self, input1_shape: Tuple[int, ...], input2_shape: Tuple[int, ...]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Draw the two float operands, or take them verbatim from the descriptor.

        `hint.extras.input_1_values` / `input_2_values` pin an operand element for
        element (flat, NHWC order). A pinned operand is the case -- overflow to
        +Inf, the largest finite square, subnormal squares, identical operands --
        so it is emitted exactly as written and never steered or swept. Either
        operand may be pinned on its own; the other is drawn as usual.
        """
        extras = (self.desc.get("hint", {}) or {}).get("extras", {}) or {}
        drawn_1, drawn_2 = self._sample_dual_uniform_inputs(input1_shape, input2_shape)
        pinned = {"input_1_values": input1_shape, "input_2_values": input2_shape}
        if self.input_mode() == "nonfinite_sweep" and "input_1_values" in extras:
            raise ValueError(
                f"Descriptor {self.desc.get('name')!r} pins input_1_values and requests "
                "input_mode 'nonfinite_sweep'; the sweep overwrites the left operand, so "
                "pin the tokens in the values instead of combining the two"
            )
        dtype = FLOAT_DTYPES[self.tensor_dtype("input", default="FP16")]
        operands = [drawn_1, drawn_2]
        for index, (key, shape) in enumerate(pinned.items()):
            if key not in extras:
                continue
            values = np.asarray(extras[key], dtype=np.float64).flatten()
            expected = int(np.prod(shape))
            if values.size != expected:
                raise ValueError(
                    f"Descriptor {self.desc.get('name')!r}: {key} has {values.size} entries, "
                    f"expected {expected} to match shape {list(shape)}"
                )
            with np.errstate(over="ignore"):
                pinned_values = values.astype(dtype)
            widened = pinned_values.astype(np.float64)
            finite = np.isfinite(values)
            if not np.array_equal(widened[finite], values[finite]):
                raise ValueError(
                    f"Descriptor {self.desc.get('name')!r}: {key} holds values that are not "
                    f"exactly representable in {np.dtype(dtype).name}; write the rounded value so the emitted "
                    "operand is the one the golden was computed from"
                )
            operands[index] = pinned_values.reshape(shape)
        return operands[0].astype(dtype), operands[1].astype(dtype)

    def _bit_exact(self) -> bool:
        """`hint.extras.bit_exact: true` validates the output bit for bit.

        The tolerance validator compares `fabs(actual - expected)`, which cannot
        tell -0 from +0. The pinned boundary cases assert the sign of zero, so
        they compare storage bits through HELIA_VALIDATE_FLOAT_BITS instead.
        """
        extras = (self.desc.get("hint", {}) or {}).get("extras", {}) or {}
        return bool(extras.get("bit_exact", False))

    def _generate_float_c_files(
        self,
        output_dir: Path,
        *,
        name: str,
        kernel_info: Dict[str, Any],
        input1_shape: Tuple[int, ...],
        input2_shape: Tuple[int, ...],
        output_shape: Tuple[int, ...],
    ) -> None:
        from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

        broadcast = kernel_info["broadcast"]
        builder = TemplateContextBuilder()
        if broadcast:
            input1_dims, input2_dims, output_dims = broadcast_cmsis_dims(
                "SquaredDifference", input1_shape, input2_shape, output_shape
            )
        else:
            if input1_shape != input2_shape or input1_shape != output_shape:
                raise ValueError(f"{name}: flat squared difference requires equal input and output shapes")
            input1_dims = builder.nhwc_to_cmsis_dims(input1_shape)
            input2_dims = builder.nhwc_to_cmsis_dims(input2_shape)
            output_dims = builder.nhwc_to_cmsis_dims(output_shape)

        from helia_core_tester.generation.reference.call import ReferenceCall

        input1_q, input2_q = self._float_operands(input1_shape, input2_shape)
        # (a - b) then d * d in the storage format's arithmetic, one IEEE rounding per
        # operation, as both kernel legs compute it (MVE vsubq/vmulq; the scalar leg in C).
        suffix = "f16" if input1_q.dtype == np.float16 else "f32"
        output_data = self.reference_golden(ReferenceCall(
            f"squared_difference_{suffix}", {"unused": 0},
            {"input1": np.ascontiguousarray(input1_q), "input2": np.ascontiguousarray(input2_q)},
            {"output": output_shape},
        ))
        bit_exact = self._bit_exact()
        if bit_exact and self.input_mode() == "nonfinite_sweep":
            raise ValueError(
                f"Descriptor {self.desc.get('name')!r} combines bit_exact with a non-finite "
                "sweep; the sweep's golden is policy-compared, not bit-compared"
            )
        expected_bits = output_data.reshape(-1).view(np.uint16 if input1_q.dtype == np.float16 else np.uint32)
        output_data, nonfinite_context = self.apply_nonfinite_policy(
            output_data, reference=self.reference_probe, inputs=[input1_q, input2_q]
        )

        context: Dict[str, Any] = {
            'name': name,
            'input1_dims': input1_dims,
            'input2_dims': input2_dims,
            'output_dims': output_dims,
            'block_size': int(np.prod(output_shape)),
            'call_style': str(self.desc.get("hint", {}).get("call_style", "")),
            'input1_data_array': builder.format_array_as_c_literal(input1_q),
            'input2_data_array': builder.format_array_as_c_literal(input2_q),
            'expected_output_array': builder.format_array_as_c_literal(output_data),
            'input_dtype': kernel_info["input_c_type"],
            'output_dtype': kernel_info["output_c_type"],
            'kernel_fn': kernel_info["kernel_fn"],
            'float_kernel': True,
            'validation_mode': 'float',
            'bit_exact': bit_exact,
            'broadcast': broadcast,
        }
        if bit_exact:
            context['expected_bits_array'] = builder.format_array_as_c_literal(expected_bits)
        context.update(nonfinite_context)

        c_template = "BasicMathFunctions/squared_difference/squared_difference.c.j2"
        fault = self.fault_kind()
        if fault:
            self._check_fault_reachable(fault, kernel_info)
            context.update(self.fault_context())
            c_template = "BasicMathFunctions/squared_difference/squared_difference_fault.c.j2"

        cmake_context = {
            'name': name,
            'operator': self.desc.get('operator', 'SquaredDifference'),
            'operator_name': 'squared_difference'
        }
        self._write_op_outputs(
            output_dir,
            "squared_difference",
            "BasicMathFunctions/squared_difference/squared_difference.h.j2",
            c_template,
            context,
            cmake_context,
        )

    def generate_c_files(self, output_dir: Path) -> None:
        """
        Generate C and H files from templates for SquaredDifference operation.
        """
        from helia_core_tester.generation.reference import quant as ref_quant
        from helia_core_tester.generation.reference.abi import activation_code
        from helia_core_tester.generation.reference.bindings import get_bindings, output_shape_for
        from helia_core_tester.generation.reference.call import ReferenceCall
        from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

        name = self.desc['name']
        kernel_info = self._select_cmsis_squared_difference_kernel()
        input1_shape = tuple(int(d) for d in self.desc["input_1_shape"])
        input2_shape = tuple(int(d) for d in self.desc["input_2_shape"])
        output_shape = output_shape_for("squared_difference", input1_shape, input2_shape)

        if kernel_info["float_kernel"]:
            self._generate_float_c_files(
                output_dir,
                name=name,
                kernel_info=kernel_info,
                input1_shape=input1_shape,
                input2_shape=input2_shape,
                output_shape=output_shape,
            )
            return
        if self.fault_kind():
            self._check_fault_reachable(self.fault_kind(), kernel_info)
        
        activation_dtype = self.desc.get('activation_dtype', 'S8')
        preset = squared_difference_quant_preset(
            "int16" if activation_dtype == "S16" else "int8", str(self.desc.get("quant_preset", "default")))
        (input1_scale,), (input1_zp,) = preset["input_1_quant"]
        (input2_scale,), (input2_zp,) = preset["input_2_quant"]
        (output_scale,), (output_zp,) = preset["output_quant"]
        
        builder = TemplateContextBuilder()
        
        # Convert shapes to CMSIS dims
        input1_dims = builder.nhwc_to_cmsis_dims(input1_shape)
        input2_dims = builder.nhwc_to_cmsis_dims(input2_shape)
        output_dims = builder.nhwc_to_cmsis_dims(output_shape)
        
        params = get_bindings().prepare("squared_difference_prepare", {
            "dtype": ref_quant.hct_dtype(activation_dtype), "activation": activation_code("NONE"),
            "input1_scale": input1_scale, "input1_zero_point": input1_zp,
            "input2_scale": input2_scale, "input2_zero_point": input2_zp,
            "output_scale": output_scale, "output_zero_point": output_zp,
        })
        mult1, shift1 = params["input1_multiplier"], params["input1_shift"]
        mult2, shift2 = params["input2_multiplier"], params["input2_shift"]
        output_mult, output_shift = params["output_multiplier"], params["output_shift"]
        left_shift = params["left_shift"]
        activation_min, activation_max = params["activation_min"], params["activation_max"]
        
        # Generate input data and quantize
        rng_state = self.rng.__getstate__()
        self.rng = np.random.default_rng(self.seed)
        
        input1_data = self.rng.uniform(-1.0, 1.0, size=input1_shape).astype(np.float32)
        input2_data = self.rng.uniform(-1.0, 1.0, size=input2_shape).astype(np.float32)
        
        self.rng.__setstate__(rng_state)
        
        # Quantize inputs
        if kernel_info["input_c_type"] == "int8_t":
            np_in_dtype = np.int8
            qmin, qmax = -128, 127
        elif kernel_info["input_c_type"] == "int16_t":
            np_in_dtype = np.int16
            qmin, qmax = -32768, 32767
        else:
            raise ValueError(f"Unsupported input_c_type: {kernel_info['input_c_type']}")
        
        input1_q = np.round(input1_data / float(input1_scale) + float(input1_zp)).astype(np.int32)
        input1_q = np.clip(input1_q, qmin, qmax).astype(np_in_dtype)
        
        input2_q = np.round(input2_data / float(input2_scale) + float(input2_zp)).astype(np.int32)
        input2_q = np.clip(input2_q, qmin, qmax).astype(np_in_dtype)
        input1_q, input2_q = self._enforce_int_operand_sign_span(
            (("input_1", input1_q, input1_zp), ("input_2", input2_q, input2_zp)),
            steerable=("input_1", "input_2"),
        )
        
        output_data = self.reference_golden(ReferenceCall(
            f"squared_difference_{ref_quant.kind(activation_dtype)}", params,
            {"input1": np.ascontiguousarray(input1_q), "input2": np.ascontiguousarray(input2_q)},
            {"output": output_shape},
            quant={"input1": {"scale": input1_scale, "zero_point": input1_zp},
                   "input2": {"scale": input2_scale, "zero_point": input2_zp},
                   "output": {"scale": output_scale, "zero_point": output_zp}},
        ))

        # Format arrays
        input1_array_str = builder.format_array_as_c_literal(input1_q)
        input2_array_str = builder.format_array_as_c_literal(input2_q)
        expected_output_array_str = builder.format_array_as_c_literal(output_data)
        
        # Build template context
        context = {
            'name': name,
            'input1_dims': input1_dims,
            'input2_dims': input2_dims,
            'output_dims': output_dims,
            'input1_offset': -int(input1_zp),
            'input1_mult': int(mult1),
            'input1_shift': int(shift1),
            'input2_offset': -int(input2_zp),
            'input2_mult': int(mult2),
            'input2_shift': int(shift2),
            'left_shift': int(left_shift),
            'out_offset': int(output_zp),
            'out_mult': int(output_mult),
            'out_shift': int(output_shift),
            'out_activation_min': int(activation_min),
            'out_activation_max': int(activation_max),
            'block_size': int(np.prod(output_shape)),
            'call_style': str(self.desc.get("hint", {}).get("call_style", "")),
            'input1_data_array': input1_array_str,
            'input2_data_array': input2_array_str,
            'expected_output_array': expected_output_array_str,
            'input_dtype': kernel_info["input_c_type"],
            'output_dtype': kernel_info["output_c_type"],
            'kernel_fn': kernel_info["kernel_fn"],
            'float_kernel': False,
        }
        
        cmake_context = {
            'name': name,
            'operator': self.desc.get('operator', 'SquaredDifference'),
            'operator_name': 'squared_difference'
        }
        self._write_op_outputs(output_dir, "squared_difference", "BasicMathFunctions/squared_difference/squared_difference.h.j2", "BasicMathFunctions/squared_difference/squared_difference.c.j2", context, cmake_context)



from helia_core_tester.generation.harness import FaultEdit  # noqa: E402
from helia_core_tester.generation.harness.faults import with_fault  # noqa: E402
from helia_core_tester.generation.harness.model import Declaration as _Declaration, ArrayLiteral as _ArrayLiteral  # noqa: E402
from helia_core_tester.generation.harness.registry import harness_pool  # noqa: E402
from helia_core_tester.generation.harness.simple import binary_case_pool  # noqa: E402

# Pinned boundary cases compare storage bits: the tolerance validator cannot tell -0 from +0.
_BIT_EXACT_VALIDATION = """    for (int i = 0; i < {{ name|upper }}_OUTPUT_SIZE; ++i) {
        {{ 'uint16_t' if output_dtype == 'float16_t' else 'uint32_t' }} actual;
        memcpy(&actual, &{{ name }}_output[i], sizeof(actual));
        HELIA_VALIDATE_FLOAT_BITS(actual, {{ name }}_expected_bits[i], {{ '0x7c00u' if output_dtype == 'float16_t' else '0x7f800000u' }}, 0, i,
                                  {{ validation_report_limit | default(20) }}, failures);
    }"""

_SQUARED_DIFFERENCE_FAULTS = {
    "null_input_1": {"input_1_data": "NULL"},
    "null_input_2": {"input_2_data": "NULL"},
    "null_output": {"output_data": "NULL"},
    "zero_block": {"block_size": "0"},
    "negative_block": {"block_size": "-1"},
}


@harness_pool("BasicMathFunctions/squared_difference/squared_difference.c.j2", label="SquaredDifference")
def squared_difference_argument_pool(context):
    if context.get("bit_exact"):
        bits_ctype = "uint16_t" if context["output_dtype"] == "float16_t" else "uint32_t"
        bits = _Declaration(f"{context['name']}_expected_bits", bits_ctype, _ArrayLiteral(context["expected_bits_array"]),
                            array=True)
        return binary_case_pool(context, validation=_BIT_EXACT_VALIDATION, extra_header=(bits,), includes=("<string.h>",))
    return binary_case_pool(context, includes=("<string.h>",))


@harness_pool("BasicMathFunctions/squared_difference/squared_difference_fault.c.j2", label="SquaredDifference")
def squared_difference_fault_pool(context):
    kind = context["fault"]
    if kind not in _SQUARED_DIFFERENCE_FAULTS:
        raise ValueError(f"{context['name']}: no SquaredDifference fault edit for {kind!r}")
    return with_fault(squared_difference_argument_pool(context),
                      FaultEdit(kind=kind, values=_SQUARED_DIFFERENCE_FAULTS[kind]))
