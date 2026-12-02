"""Direct int8 and float bilinear resize cases with C reference goldens (TFLite's ResizeBilinearInteger for
int8; the kernel's sampling with an exact four-tap sum for float)."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

_SUFFIX = {"S8": "s8", "FP16": "f16", "FP32": "f32"}
_STORAGE = {"S8": np.int8, "FP16": np.float16, "FP32": np.float32}


class OpResizeBilinear(OperationBase):
    def uses_reference(self) -> bool:
        return True

    def _storage_dtype(self) -> str:
        name = self.desc.get("name", "<unnamed>")
        declared = self.desc.get("tensor_dtypes") or {}
        dtype = str(declared.get("input") or self.desc.get("activation_dtype", "S8")).upper()
        if dtype not in _SUFFIX or str(declared.get("output", dtype)).upper() != dtype:
            raise ValueError(f"{name}: ResizeBilinear direct kernels require S8, FP16 or FP32 with matching output")
        return dtype

    def _kernel(self) -> str:
        dtype = self._storage_dtype()
        entry = f"arm_resize_bilinear_{_SUFFIX[dtype]}"
        kernel = (self.desc.get("hint") or {}).get("kernel", entry)
        if kernel != entry and not (dtype == "S8" and kernel == "arm_resize_bilinear_s8_pow2"):
            raise ValueError(f"{self.desc.get('name', '<unnamed>')}: unsupported bilinear entry for {dtype}: {kernel!r}")
        return kernel

    def validate_descriptor(self) -> None:
        name = self.desc.get("name", "<unnamed>")
        self._kernel()
        shape, size = self.desc.get("input_shape"), self.desc.get("size")
        if not isinstance(shape, (list, tuple)) or len(shape) != 4 or any(int(d) < 1 for d in shape):
            raise ValueError(f"{name}: ResizeBilinear input_shape must be four positive dims, got {shape!r}")
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(int(d) < 1 for d in size):
            raise ValueError(f"{name}: ResizeBilinear size must be two positive dims, got {size!r}")
        if self.desc.get("align_corners") and self.desc.get("half_pixel_centers"):
            raise ValueError(f"{name}: align_corners and half_pixel_centers cannot both be set")

    def generate_c_files(self, output_dir: Path) -> None:
        from helia_core_tester.generation.reference.call import ReferenceCall

        self.validate_descriptor()
        name = self.desc["name"]
        dtype = self._storage_dtype()
        kernel = self._kernel()
        align_corners = int(bool(self.desc.get("align_corners", False)))
        half_pixel_centers = int(bool(self.desc.get("half_pixel_centers", False)))
        input_shape = tuple(int(d) for d in self.desc["input_shape"])
        output_shape = (input_shape[0], int(self.desc["size"][0]), int(self.desc["size"][1]), input_shape[3])
        rng = np.random.default_rng(self.seed)
        params = {"align_corners": align_corners, "half_pixel_centers": half_pixel_centers}
        comparison = {"validation_mode": "exact_int", "validation_tolerance": 0}
        if dtype == "S8":
            inputs = rng.integers(-128, 128, input_shape, dtype=np.int8)
        else:
            from helia_core_tester.generation.ops._shared import kernel_faithful as kf

            inputs = rng.uniform(-2, 2, input_shape).astype(_STORAGE[dtype])
            # sum|terms| per output: the weights are non-negative, so the reference on |input|.
            magnitude = ReferenceCall(f"resize_bilinear_{_SUFFIX[dtype]}", params, {"input": np.abs(inputs)},
                                      {"output": output_shape}).output()
            # Four taps, plus the two roundings that form each binary32 weight.
            comparison = {"validation_mode": "float",
                          **kf.comparison_context(self, _STORAGE[dtype], *kf.linear_bound(magnitude, 6, _STORAGE[dtype]))}
        expected = self.reference_golden(ReferenceCall(
            f"resize_bilinear_{_SUFFIX[dtype]}", params, {"input": inputs}, {"output": output_shape}))
        c_type = {"S8": "int8_t", "FP16": "float16_t", "FP32": "float32_t"}[dtype]
        builder = TemplateContextBuilder()
        context = {
            "name": name,
            "kernel_fn": kernel,
            "input_dims": builder.nhwc_to_cmsis_dims(input_shape),
            "output_dims": builder.nhwc_to_cmsis_dims(output_shape),
            "input_dtype": c_type,
            "output_dtype": c_type,
            "input_data_array": builder.format_array_as_c_literal(inputs),
            "expected_output_array": builder.format_array_as_c_literal(expected),
            "output_size": int(expected.size),
            "align_corners": align_corners,
            "half_pixel_centers": half_pixel_centers,
            **comparison,
        }
        template = "ReshapeFunctions/resize_bilinear/resize_bilinear"
        self._write_op_outputs(
            output_dir,
            "resize_bilinear",
            template + ".h.j2",
            template + ".c.j2",
            context,
            {"name": name, "operator": "ResizeBilinear", "operator_name": "resize_bilinear"},
        )


from helia_core_tester.generation.harness.model import Declaration  # noqa: E402
from helia_core_tester.generation.harness.registry import harness_pool  # noqa: E402
from helia_core_tester.generation.harness.simple import tensor_case_pool  # noqa: E402


@harness_pool("ReshapeFunctions/resize_bilinear/resize_bilinear.c.j2", label="ResizeBilinear")
def resize_bilinear_argument_pool(context):
    """arm_resize_bilinear_<s8|s8_pow2|f16|f32>(params, input_dims, input, output_dims, output): no scratch."""
    n = context["name"]
    source = (Declaration(f"{n}_params", "cmsis_nn_resize_params",
                          {"align_corners": str(context["align_corners"]),
                           "half_pixel_centers": str(context["half_pixel_centers"])}, storage="static"),)
    pool = tensor_case_pool(context, {"resize_params": f"&{n}_params"}, output_count=f"({context['output_size']})")
    return replace(pool, source=source)
