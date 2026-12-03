"""Contiguous Boolean mask casts (arm_nn_cast_bool_s32/f32) and counts (arm_nn_count_true) with C reference
goldens."""

from pathlib import Path
from typing import Any, Dict

import numpy as np

from helia_core_tester.generation.harness.model import ArgumentPool, ArrayLiteral, Declaration, GuardedBuffer, \
    HarnessInput
from helia_core_tester.generation.harness.registry import harness_pool
from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder


def bool_mask_input(pattern: str, count: int, rng: np.random.Generator) -> np.ndarray:
    if pattern == "mixed":
        # Nonperiodic lanes and a set final lane expose dropped tails and reordered stores.
        data = rng.integers(0, 2, count, dtype=np.uint8).astype(bool)
        data[0] = False
        data[-1] = True
        return data
    if pattern in ("all_true", "all_false"):
        return np.full(count, pattern == "all_true", dtype=bool)
    raise ValueError(f"Unknown Boolean mask pattern {pattern!r}")


class OpBoolMask(OperationBase):
    def uses_reference(self) -> bool:
        return True

    def _output_dtype(self) -> str:
        declared = self.desc.get("tensor_dtypes") or {}
        outputs = ("S32",) if self.desc["operator"] == "CountTrue" else ("FP32", "S32")
        out = str(declared.get("output", "")).upper()
        if str(declared.get("input", "")).upper() != "BOOL" or out not in outputs:
            raise ValueError(f"{self.desc['operator']} requires BOOL input and {' or '.join(outputs)} output")
        return out

    def validate_descriptor(self) -> None:
        self._output_dtype()
        shape = self.desc.get("input_shape")
        if (not isinstance(shape, (list, tuple)) or len(shape) != 1
                or not 0 < int(shape[0]) <= (2 ** 31 - 1) // 4):
            raise ValueError("Expected one positive row with a CAST intermediate fitting INT32_MAX bytes")
        if self.activation_name() != "NONE":
            raise ValueError("Boolean masks require activation NONE")

    def generate_c_files(self, output_dir: Path) -> None:
        self.validate_descriptor()
        name = self.desc["name"]
        count = int(self.desc["input_shape"][0])
        data = bool_mask_input(self.desc.get("hint", {}).get("pattern", "mixed"), count,
                               np.random.default_rng(self.seed))
        reduction = self.desc["operator"] == "CountTrue"
        floating = self._output_dtype() == "FP32"
        entry = "count_true" if reduction else f"cast_bool_{'f32' if floating else 's32'}"
        expected = self.reference_golden(ReferenceCall(entry, {"unused": 0}, {"input": data.astype(np.uint8)},
                                                       {"output": (1,) if reduction else (count,)}))
        literal = TemplateContextBuilder.format_array_as_c_literal
        context: Dict[str, Any] = {
            "name": name, "kernel_fn": f"arm_nn_{entry}", "output_dtype": "float32_t" if floating else "int32_t",
            "count": count, "output_count": int(np.asarray(expected).size), "input_data_array": literal(data),
            "expected_output_array": literal(np.asarray(expected).reshape(-1)),
            "validation_mode": "float" if floating else "exact_int",
        }
        if floating:
            # Compared as object representations: false must be +0.0f.
            context.update(validation_atol=0.0, validation_rtol=0.0)
        self._write_op_outputs(output_dir, "bool_mask", "", "ComparisonFunctions/bool_mask/bool_mask.c.j2", context,
                               {"name": name, "operator": self.desc["operator"], "operator_name": "bool_mask"})


@harness_pool("ComparisonFunctions/bool_mask/bool_mask.c.j2", label="BoolMask")
def bool_mask_argument_pool(context: Dict[str, Any]) -> ArgumentPool:
    """The golden compared byte for byte, then the kernel's argument refusals, each leaving the output as it was."""
    n, ctype, fn = context["name"], context["output_dtype"], context["kernel_fn"]
    count, out_count = int(context["count"]), int(context["output_count"])
    if count < 1 or out_count < 1:
        raise ValueError(f"{n}: a Boolean mask case needs at least one element")
    if ctype == "float32_t":
        # Object representations, so a float false must be positive zero.
        validate = f"    HELIA_VALIDATE_FLOAT_REPRESENTATION({n}_output, {n}_expected_output, {out_count}, 20, failures);"
    else:
        validate = (f"    HELIA_VALIDATE_OUTPUTS(EXACT_INT, {n}_output, {n}_expected_output, {out_count}, 0, 0.0f, 0.0f, 20,"
                    " failures);")
    lines = [
        f"    HELIA_GUARD_ARM({n}_output, true /* the kernel must write every element */);",
        f"    int32_t status = {n}_run({n}_input, {n}_output);",
        "    int failures = 0;",
        f'    HELIA_GUARD_CHECK({n}_output, "{n} output", failures);',
        f'    HELIA_VALIDATE_STATUS("{n}", status);',
        validate,
        "    /* The refusals below must leave the output as the run wrote it, whatever the golden says. */",
        f"    static {ctype} {n}_after_run[{out_count}];",
        f"    memcpy({n}_after_run, {n}_output, sizeof({n}_after_run));",
        f"    failures += {fn}(NULL, {n}_output, 1) != ARM_CMSIS_NN_ARG_ERROR;",
        f"    failures += {fn}({n}_input, NULL, 1) != ARM_CMSIS_NN_ARG_ERROR;",
        f"    failures += {fn}({n}_input, {n}_output, 0) != ARM_CMSIS_NN_ARG_ERROR;",
        f"    failures += {fn}({n}_input, {n}_output, -1) != ARM_CMSIS_NN_ARG_ERROR;",
        f'    HELIA_GUARD_CHECK({n}_output, "{n} output after refusals", failures);',
        f"    failures += memcmp({n}_output, {n}_after_run, sizeof({n}_after_run)) != 0;",
    ]
    header = (Declaration(f"{n}_input", "bool", ArrayLiteral(context["input_data_array"]), array=True,
                          comment="Boolean mask"),
              Declaration(f"{n}_expected_output", ctype, ArrayLiteral(context["expected_output_array"]), array=True,
                          comment="Expected output (golden)"))
    return ArgumentPool(
        name=n, values={"count": str(count)}, header=header,
        guarded=(GuardedBuffer(f"{n}_output", ctype, str(out_count)),),
        inputs=(HarnessInput("input", "input", f"{n}_input", "bool"),), output_param="output", output_ctype=ctype,
        includes=("<stdbool.h>", "<string.h>"), test_body="\n".join(lines), benchmark=False, scratch_buffer=False,
    )
