"""SinCos (arm_nn_sincos_f32/f16): one angle tensor, sine and cosine outputs, C reference goldens (each output the
binary64 result rounded once)."""

import math
from pathlib import Path
from typing import Any, Dict

import numpy as np

from helia_core_tester.generation.harness.model import ArgumentPool, ArrayLiteral, Declaration, GuardedBuffer, \
    HarnessInput
from helia_core_tester.generation.harness.registry import harness_pool
from helia_core_tester.generation.ops._shared import kernel_faithful as kf
from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.generation.reference.call import ReferenceCall
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

OUTPUTS = ("sine", "cosine")
# Angles that reach every argument-reduction branch, signed zeros, the binary16 limits, and large angles that the
# kernel hands to libm.
_MIXED_F16 = [0., -0., -0.75, np.pi / 2, -np.pi, 2., 65504., 2 ** -14, 256., 177.5, -355., -65504., 3 * np.pi / 2,
              -31.5, 1., -0.125, 0.375]
_MIXED_F32 = [0., -0., -0.75, np.pi / 2, -np.pi, 2., 1e10, 1e-20, 256.,
              float(np.nextafter(np.float32(256), np.float32(np.inf))), -256., -1e7, 3 * np.pi / 2, -31.5, 1.,
              -0.125, 0.375]


def _dtype(desc) -> str:
    declared = desc.get("tensor_dtypes") or {}
    dtype = str(declared.get("input", "")).upper()
    if dtype not in ("FP32", "FP16") or str(declared.get("output", "")).upper() != dtype:
        raise ValueError("SinCos requires matching FP32 or FP16 input and outputs")
    return dtype


def sincos_angles(pattern: str, count: int, half: bool) -> np.ndarray:
    dtype = np.float16 if half else np.float32
    if pattern == "encoder":
        # One representative position with logarithmically spaced frequencies.
        return (191 * np.geomspace(1.0, 1e-4, count)).astype(dtype)
    if pattern == "mixed":
        return np.resize(np.array(_MIXED_F16 if half else _MIXED_F32, dtype=dtype), count)
    raise ValueError(f"Unknown SinCos input pattern {pattern!r}")


class OpSinCos(OperationBase):
    def uses_reference(self) -> bool:
        return True

    def validate_descriptor(self) -> None:
        dtype = _dtype(self.desc)
        shape = self.desc.get("input_shape")
        element_bytes = 2 if dtype == "FP16" else 4
        if (not isinstance(shape, (list, tuple)) or not shape or min(int(d) for d in shape) <= 0
                or math.prod(shape) > (2 ** 31 - 1) // element_bytes):
            raise ValueError("SinCos requires positive dimensions and tensor bytes fitting INT32_MAX")
        if self.activation_name() != "NONE":
            raise ValueError("SinCos requires activation NONE")

    def generate_c_files(self, output_dir: Path) -> None:
        self.validate_descriptor()
        name = self.desc["name"]
        shape = tuple(int(d) for d in self.desc["input_shape"])
        count = math.prod(shape)
        half = _dtype(self.desc) == "FP16"
        dtype = np.float16 if half else np.float32
        angles = sincos_angles(self.desc.get("hint", {}).get("pattern", "encoder"), count, half).reshape(shape)
        golden = self.reference_golden(ReferenceCall(f"sincos_{'f16' if half else 'f32'}", {"unused": 0},
                                                     {"input": angles}, {o: shape for o in OUTPUTS}))
        literal = TemplateContextBuilder.format_array_as_c_literal
        context: Dict[str, Any] = {
            "name": name, "block_size": count, "output_dtype": "float16_t" if half else "float32_t",
            "kernel_fn": "arm_nn_sincos_f16" if half else "arm_nn_sincos_f32", "input_data_array": literal(angles),
            "validation_mode": "float",
        }
        for output in OUTPUTS:
            context[f"expected_{output}_array"] = literal(np.asarray(golden[output], dtype=dtype))
        if half:
            # Both outputs are held to one binary16 ULP of the correctly rounded result.
            context["max_ulp"] = 1
        else:
            context.update(kf.comparison_context(self, np.float32))
        self._write_op_outputs(output_dir, "sincos", "", "BasicMathFunctions/sincos/sincos.c.j2", context,
                               {"name": name, "operator": "SinCos", "operator_name": "sincos"})


_ULP_CHECK = """\
    for (int i = 0; i < {count}; ++i) {{
        uint16_t actual, expected;
        memcpy(&actual, &{n}_{output}[i], sizeof(actual));
        memcpy(&expected, &{n}_expected_{output}[i], sizeof(expected));
        /* Expected negative values map to positive magnitudes for the ULP helper; a sign mismatch leaves the
         * actual sign set and fails the comparison. */
        const uint16_t sign = expected & 0x8000u;
        HELIA_VALIDATE_FLOAT_BITS(actual ^ sign, expected ^ sign, 0x7c00u, {max_ulp}, i, 20, failures);
    }}"""

_CLOSE_CHECK = """\
    HELIA_VALIDATE_OUTPUTS(FLOAT, {n}_{output}, {n}_expected_{output}, {count}, 0,
                           {{{{ validation_atol }}}}f, {{{{ validation_rtol }}}}f, 20, failures);"""


@harness_pool("BasicMathFunctions/sincos/sincos.c.j2", label="SinCos")
def sincos_argument_pool(context: Dict[str, Any]) -> ArgumentPool:
    """Two guarded outputs; the kernel's `sine` is the run's output and `cosine` a file-scope buffer."""
    n, ctype, count = context["name"], context["output_dtype"], int(context["block_size"])
    if count < 1:
        raise ValueError(f"{n}: a SinCos case needs at least one element")
    lines = [f"    HELIA_GUARD_ARM({n}_{o}, true /* the kernel must write every element */);" for o in OUTPUTS]
    lines += [f"    int32_t status = {n}_run({n}_input, {n}_sine);", "    int failures = 0;"]
    lines += [f'    HELIA_GUARD_CHECK({n}_{o}, "{n} {o}", failures);' for o in OUTPUTS]
    lines.append(f'    HELIA_VALIDATE_STATUS("{n}", status);')
    for output in OUTPUTS:
        if "max_ulp" in context:
            lines.append(_ULP_CHECK.format(n=n, output=output, count=count, max_ulp=int(context["max_ulp"])))
        else:
            lines.append(_CLOSE_CHECK.format(n=n, output=output, count=count))
    lines += [
        "    /* Relative tolerance treats both signs of zero as equal: check the sine bits at zero angles. */",
        f"    for (int i = 0; i < {count}; ++i) {{",
        f"        if ({n}_input[i] == 0.0f && memcmp(&{n}_sine[i], &{n}_input[i], sizeof({ctype})) != 0) {{",
        "            ++failures;",
        "        }",
        "    }",
    ]
    header = [Declaration(f"{n}_input", ctype, ArrayLiteral(context["input_data_array"]), array=True,
                          comment="Angles in radians")]
    header += [Declaration(f"{n}_expected_{o}", ctype, ArrayLiteral(context[f"expected_{o}_array"]), array=True,
                           comment=f"Expected {o} (golden)") for o in OUTPUTS]
    return ArgumentPool(
        name=n, values={"cosine": f"{n}_cosine", "block_size": str(count)}, header=header,
        guarded=tuple(GuardedBuffer(f"{n}_{o}", ctype, str(count)) for o in OUTPUTS),
        inputs=(HarnessInput("input", "input", f"{n}_input", ctype),), output_param="sine", output_ctype=ctype,
        includes=("<string.h>",), test_body="\n".join(lines), benchmark=False, scratch_buffer=False,
    )
