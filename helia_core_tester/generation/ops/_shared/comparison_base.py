"""Shared implementation for CMSIS-NN comparison generation."""

from typing import Dict
import numpy as np
from pathlib import Path
from helia_core_tester.generation.ops._shared.base import OperationBase


_OP_MAP = {
    "equal": ("EQUAL", "ARM_COMPARE_EQUAL", "arm_equal"),
    "not_equal": ("NOT_EQUAL", "ARM_COMPARE_NOT_EQUAL", "arm_not_equal"),
    "greater": ("GREATER", "ARM_COMPARE_GREATER", "arm_greater"),
    "greater_equal": ("GREATER_EQUAL", "ARM_COMPARE_GREATER_EQUAL", "arm_greater_equal"),
    "less": ("LESS", "ARM_COMPARE_LESS", "arm_less"),
    "less_equal": ("LESS_EQUAL", "ARM_COMPARE_LESS_EQUAL", "arm_less_equal"),
}

_DTYPE_INFO = {
    "S8": ("int8", "int8_t", np.int8, -128, 127, "s8"),
    "S16": ("int16", "int16_t", np.int16, -32768, 32767, "s16"),
    "FP32": ("float32", "float32_t", np.float32, None, None, "f32"),
    "S32": ("int32", "int32_t", np.int32, -(2**31), 2**31 - 1, "s32"),
}


def _near_step(params: Dict[str, int]) -> int:
    """Smallest input gap the rescale keeps."""
    gains = [
        params[f"input_{i}_mult"] * 2.0 ** (params[f"input_{i}_shift"] + params["left_shift"] - 31)
        for i in (1, 2)
    ]
    return max(1, int(np.ceil(1.0 / min(gains))))


def _pin_near(rng, source, target, output_shape, qmin, qmax, gap) -> None:
    """Tie or nudge target to source."""
    src_ids = np.broadcast_to(np.arange(source.size).reshape(source.shape), output_shape).reshape(-1)
    dst_ids = np.broadcast_to(np.arange(target.size).reshape(target.shape), output_shape).reshape(-1)
    # One output per target element.
    order = np.argsort(dst_ids, kind="stable")
    counts = np.bincount(dst_ids, minlength=target.size)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    picks = order[starts + np.arange(target.size) % counts]
    src = source.reshape(-1)[src_ids[picks]]
    flat = target.reshape(-1)
    flat[::3] = src[::3]
    step = gap * rng.choice([-1, 1], size=flat[1::3].size)
    near = src[1::3] + step
    # Step inward at the dtype bounds.
    flat[1::3] = np.where((near < qmin) | (near > qmax), src[1::3] - step, near)


class ComparisonFamilyBase(OperationBase):
    """Shared implementation for the generic CMSIS-NN comparison API."""

    def uses_reference(self) -> bool:
        return True

    def _quant_params(self, activation_dtype: str, op_enum: str) -> Dict[str, int]:
        """Both operands carry the preset quantization; the reference prepare derives the rest."""
        from helia_core_tester.generation.reference import quant as ref_quant
        from helia_core_tester.generation.reference.abi import comparison_code
        from helia_core_tester.generation.reference.bindings import get_bindings

        scale, zero_point = ref_quant.preset_quant(activation_dtype)
        p = get_bindings().prepare("comparison_prepare", {
            "dtype": ref_quant.hct_dtype(activation_dtype), "operation": comparison_code(op_enum),
            "input1_scale": scale, "input1_zero_point": zero_point,
            "input2_scale": scale, "input2_zero_point": zero_point,
        })
        return p

    def _sample_operands(self, rng, shape_1, shape_2, output_shape, qmin, qmax, np_dtype, gap):
        """Draw spread operands with forced ties."""
        input_1 = rng.integers(qmin, qmax + 1, size=shape_1, dtype=np.int32)
        input_2 = rng.integers(qmin, qmax + 1, size=shape_2, dtype=np.int32)
        # A scalar at the median splits outputs.
        if input_1.size == 1:
            input_1[...] = np.median(input_2)
        elif input_2.size == 1:
            input_2[...] = np.median(input_1)
        # Per three outputs: tie, near, free.
        if input_2.size >= input_1.size:
            _pin_near(rng, input_1, input_2, output_shape, qmin, qmax, gap)
        else:
            _pin_near(rng, input_2, input_1, output_shape, qmin, qmax, gap)
        return input_1.astype(np_dtype), input_2.astype(np_dtype)

    def generate_c_files(self, output_dir) -> None:
        from helia_core_tester.generation.reference import quant as ref_quant
        from helia_core_tester.generation.reference.bindings import output_shape_for
        from helia_core_tester.generation.reference.call import ReferenceCall
        from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

        name = self.desc["name"]

        activation_dtype = self.desc.get("activation_dtype", "S8")
        dtype_info = _DTYPE_INFO.get(activation_dtype)
        if dtype_info is None:
            raise NotImplementedError(f"Unsupported Comparison dtype: {activation_dtype}")
        _, c_type, np_in_dtype, qmin, qmax, kernel_suffix = dtype_info

        op = str(self.desc.get("operation", "equal")).lower()
        if op not in _OP_MAP:
            raise ValueError(f"Unsupported comparison operation: {op}")
        _, op_enum, wrapper_prefix = _OP_MAP[op]
        kernel_fn = f"{wrapper_prefix}_{kernel_suffix}"

        input_shape_1 = tuple(self.desc["input_1_shape"])
        input_shape_2 = tuple(self.desc["input_2_shape"])
        output_shape = output_shape_for("comparison", input_shape_1, input_shape_2)

        builder = TemplateContextBuilder()

        def operand_dims(shape):
            # Broadcast axes align on the right, including rank-two feature tensors
            # whose final dimension is the channel dimension.
            if activation_dtype == "FP32":
                if len(shape) > 4:
                    raise ValueError("FP32 GREATER supports at most four dimensions")
                shape = (1,) * (4 - len(shape)) + tuple(shape)
            return builder.nhwc_to_cmsis_dims(shape)

        input_1_dims = operand_dims(input_shape_1)
        input_2_dims = operand_dims(input_shape_2)
        output_dims = operand_dims(output_shape)

        if activation_dtype in ("S32", "FP32"):
            from helia_core_tester.generation.reference.abi import comparison_code

            # Unquantized: the kernel compares the raw values.
            params = {}
            rng = self._seeded_rng()
            if activation_dtype == "FP32":
                if op != "greater":
                    raise ValueError("FP32 comparison requires the direct GREATER entry")
                input_1_q = rng.standard_normal(input_shape_1).astype(np.float32)
                input_2_q = rng.standard_normal(input_shape_2).astype(np.float32)
                # The first two broadcast positions must include a tie and a true
                # predicate even when one side is a scalar, for every seed.
                input_1_q.flat[0] = input_2_q.flat[0] = 0
                if input_1_q.size > 1:
                    input_1_q.flat[1] = 1
                if input_2_q.size > 1:
                    input_2_q.flat[1] = -1
            else:
                from helia_core_tester.generation.ops._shared.int32_data import sample_int32

                input_1_q = sample_int32(rng, input_shape_1)
                input_2_q = sample_int32(rng, input_shape_2, phase=1)
                if input_1_q.size == 1:
                    input_1_q[...] = 0
                elif input_2_q.size == 1:
                    input_2_q[...] = 0
                elif input_2_q.size >= input_1_q.size:
                    _pin_near(rng, input_1_q, input_2_q, output_shape, qmin, qmax, 1)
                else:
                    _pin_near(rng, input_2_q, input_1_q, output_shape, qmin, qmax, 1)
            expected = self.reference_golden(ReferenceCall(
                f"comparison_{kernel_suffix}", {"operation": comparison_code(op_enum)},
                {"input1": np.ascontiguousarray(input_1_q), "input2": np.ascontiguousarray(input_2_q)},
                {"output": output_shape},
            ))
        else:
            ref_params = self._quant_params(activation_dtype, op_enum)
            params = {"left_shift": ref_params["left_shift"]}
            for i in (1, 2):
                params[f"input_{i}_offset"] = ref_params[f"input{i}_offset"]
                params[f"input_{i}_mult"] = ref_params[f"input{i}_multiplier"]
                params[f"input_{i}_shift"] = ref_params[f"input{i}_shift"]
            entry = f"comparison_{ref_quant.kind(activation_dtype)}"

            def call_for(input_1_q, input_2_q):
                return ReferenceCall(entry, ref_params,
                                     {"input1": np.ascontiguousarray(input_1_q), "input2": np.ascontiguousarray(input_2_q)},
                                     {"output": output_shape})

            rng = self._seeded_rng()
            # Redraw until the output mixes.
            for _ in range(16):
                input_1_q, input_2_q = self._sample_operands(
                    rng, input_shape_1, input_shape_2, output_shape, qmin, qmax, np_in_dtype, _near_step(params)
                )
                if np.unique(call_for(input_1_q, input_2_q).output()).size > 1:
                    break
            expected = self.reference_golden(call_for(input_1_q, input_2_q))

        context = {
            "name": name,
            "input_1_dims": input_1_dims,
            "input_2_dims": input_2_dims,
            "output_dims": output_dims,
            "input_1_data_array": builder.format_array_as_c_literal(input_1_q),
            "input_2_data_array": builder.format_array_as_c_literal(input_2_q),
            "expected_output_array": builder.format_array_as_c_literal(expected),
            "input_dtype": c_type,
            "kernel_fn": kernel_fn,
            "output_size": int(np.prod(output_shape)),
            **params,
        }

        cmake_context = {
            "name": name,
            "operator": self.desc.get("operator", "Comparison"),
            "operator_name": "comparison",
        }
        self._write_op_outputs(
            Path(output_dir),
            "comparison",
            "ComparisonFunctions/comparison/comparison.h.j2",
            "ComparisonFunctions/comparison/comparison.c.j2",
            context,
            cmake_context,
        )


from helia_core_tester.generation.harness import ArgumentPool, ArrayLiteral, HarnessInput  # noqa: E402
from helia_core_tester.generation.harness.model import Declaration  # noqa: E402
from helia_core_tester.generation.harness.registry import harness_pool  # noqa: E402
from helia_core_tester.generation.harness.simple import dims_declaration  # noqa: E402


@harness_pool("ComparisonFunctions/comparison/comparison.c.j2", label="Comparison")
def comparison_argument_pool(context):
    """Comparison kernels write bools and take a context they never use; the case passes NULL."""
    n = context["name"]
    dims = ("input_1_dims", "input_2_dims", "output_dims")
    header = [dims_declaration(f"{n}_{d}", context[d]) for d in dims]
    header += [
        Declaration(f"{n}_input_1", context["input_dtype"], ArrayLiteral(context["input_1_data_array"]), array=True),
        Declaration(f"{n}_input_2", context["input_dtype"], ArrayLiteral(context["input_2_data_array"]), array=True),
        Declaration(f"{n}_expected_output", "bool", ArrayLiteral(context["expected_output_array"]), array=True),
    ]
    values = {d: f"&{n}_{d}" for d in dims}
    values["ctx"] = "NULL"
    for key in ("input_1_offset", "input_1_mult", "input_1_shift", "input_2_offset", "input_2_mult", "input_2_shift",
                "left_shift", "operation"):
        if key in context:
            values[key] = str(context[key])
    return ArgumentPool(
        name=n, values=values, header=header, owns_ctx=True, benchmark=False, scratch_buffer=False,
        output_count=f"({context['output_size']})", output_ctype="bool",
        inputs=(HarnessInput("input_1_data", "input_1", f"{n}_input_1"),
                HarnessInput("input_2_data", "input_2", f"{n}_input_2")),
    )
