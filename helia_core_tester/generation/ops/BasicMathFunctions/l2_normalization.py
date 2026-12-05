"""Last-dimension FP32 L2 normalization (arm_nn_l2_normalization_f32) with a C reference golden: x / max(||x||,
1e-6f), rounded once."""

import math
from pathlib import Path
from typing import Any, Dict

import numpy as np

from helia_core_tester.generation.harness.model import ArgumentPool, ArrayLiteral, Declaration, HarnessInput
from helia_core_tester.generation.harness.registry import harness_pool
from helia_core_tester.generation.ops._shared import kernel_faithful as kf
from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

_U32 = 2.0 ** -24


def l2_relative_bound(width: int) -> float:
    """The kernel's float32 sum of `width` squares (any order, every term positive) is within width u of the
    exact sum, so its square root is within width/2 u + u; the reciprocal and the scaling add u each, and the
    golden's own rounding u: (width / 2 + 4) u relative."""
    if width < 1:
        raise ValueError(f"row width must be positive, got {width}")
    return (width / 2 + 4) * _U32


def l2_input(pattern: str, shape, rng: np.random.Generator) -> np.ndarray:
    rows = math.prod(shape[:-1])
    if pattern == "signed":
        return rng.standard_normal(shape).astype(np.float32)
    if pattern == "nonnegative":
        return rng.uniform(0, 1, shape).astype(np.float32)
    if pattern == "epsilon":
        # Each row has at most one nonzero component: zero, below, at and above the 1e-6 floor.
        data = np.zeros((rows, shape[-1]), dtype=np.float32)
        data[:, -1] = np.resize(np.array([0.0, -2.5e-7, 1e-6, -2e-6], dtype=np.float32), rows)
        return data.reshape(shape)
    raise ValueError(f"Unknown L2 normalization input pattern {pattern!r}")


class OpL2Normalization(OperationBase):
    def uses_reference(self) -> bool:
        return True

    def validate_descriptor(self) -> None:
        declared = self.desc.get("tensor_dtypes") or {}
        if (str(declared.get("input", "")).upper(), str(declared.get("output", "")).upper()) != ("FP32", "FP32"):
            raise ValueError("L2 normalization requires FP32 input and output")
        shape = self.desc.get("input_shape")
        if not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 4 or any(int(d) <= 0 for d in shape):
            raise ValueError("L2 normalization requires 1 to 4 positive dimensions")
        if math.prod(shape) > (2 ** 31 - 1) // np.dtype(np.float32).itemsize:
            raise ValueError("L2 normalization tensor bytes must fit INT32_MAX")
        if self.activation_name() != "NONE":
            raise ValueError("L2 normalization requires activation NONE")

    def generate_c_files(self, output_dir: Path) -> None:
        self.validate_descriptor()
        name = self.desc["name"]
        shape = tuple(int(d) for d in self.desc["input_shape"])
        data = l2_input(self.desc.get("hint", {}).get("pattern", "signed"), shape, np.random.default_rng(self.seed))
        exact = ReferenceCall("l2_normalization_f32", {"unused": 0}, {"input": data}, {"output": shape})
        bound = l2_relative_bound(shape[-1])
        target = kf.float_route(self)
        if target is not None:
            # The kernel's own float32 arithmetic on this target, bit for bit; the exact quotient stays the
            # oracle within the bound any summation order allows.
            call = kf.l2_normalization_f32_cmsis_call(data, target)
            expected = self.reference_golden(call)
            kf.check_relative_to_exact(name, expected, exact.output(), bound)
            comparison = kf.comparison_context(self, np.float32)
        else:
            expected = self.reference_golden(exact)
            comparison = kf.comparison_context(self, np.float32, rtol_extra=bound)
        if kf.descriptor_tightening(self.desc) is None:
            # Every output is x / ||x||, so an error scales with it: the absolute default would admit a 1e-5
            # error on a component of 0.1.
            comparison = {**comparison, "validation_atol": 0.0}
        builder = TemplateContextBuilder()
        context: Dict[str, Any] = {
            "name": name, "kernel_fn": "arm_nn_l2_normalization_f32", "input_dtype": "float32_t",
            "output_dtype": "float32_t", "output_size": data.size, "rows": data.size // shape[-1],
            "width": shape[-1], "input_data_array": builder.format_array_as_c_literal(data.ravel()),
            "expected_output_array": builder.format_array_as_c_literal(np.asarray(expected).ravel()),
            "validation_mode": "float",
            **comparison,
        }
        self._write_op_outputs(output_dir, "l2_normalization", "",
                               "BasicMathFunctions/l2_normalization/l2_normalization.c.j2", context,
                               {"name": name, "operator": self.desc["operator"], "operator_name": "l2_normalization"})


@harness_pool("BasicMathFunctions/l2_normalization/l2_normalization.c.j2", label="L2Normalization")
def l2_normalization_argument_pool(context: Dict[str, Any]) -> ArgumentPool:
    n, ctype = context["name"], context["output_dtype"]
    header = (Declaration(f"{n}_input", ctype, ArrayLiteral(context["input_data_array"]), array=True,
                          comment="Input data (for testing)"),
              Declaration(f"{n}_expected_output", ctype, ArrayLiteral(context["expected_output_array"]), array=True,
                          comment="Expected output (golden)"))
    return ArgumentPool(
        name=n, values={"num_rows": str(context["rows"]), "row_size": str(context["width"])}, header=header,
        inputs=(HarnessInput("input", "input", f"{n}_input", ctype),), output_param="output",
        output_count=str(context["output_size"]), output_ctype=ctype, output_poison=True, benchmark=False,
        scratch_buffer=False,
    )
