"""Last-dimension FP32 L2 normalization with a LiteRT reference golden."""

import math
from pathlib import Path

import numpy as np

from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.generation.utils.litert_builder import build_unary_same_shape_op, litert
from helia_core_tester.generation.utils.litert_utils import load_builtin_reference, run_inference_with_litert
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder


class OpL2Normalization(OperationBase):
    def needs_keras_model(self) -> bool:
        return False

    def build_keras_model(self):
        raise NotImplementedError("L2 normalization uses the LiteRT builtin.")

    def validate_descriptor(self) -> None:
        if (self.tensor_dtype("input"), self.tensor_dtype("output")) != ("FP32", "FP32"):
            raise ValueError("L2 normalization requires FP32 input and output")
        shape = self.desc["input_shape"]
        if not 1 <= len(shape) <= 4 or any(dim <= 0 for dim in shape):
            raise ValueError("LiteRT Micro L2 normalization requires 1 to 4 positive dimensions")
        if math.prod(shape) > (2**31 - 1) // np.dtype(np.float32).itemsize:
            raise ValueError("L2 normalization tensor bytes must fit INT32_MAX")
        if self.activation_name() != "NONE":
            raise ValueError("LiteRT Micro L2 normalization requires activation NONE")

    def convert_to_tflite(self, model, out_path: str, rep_seed: int) -> None:
        self._write_tflite_bytes(out_path, build_unary_same_shape_op(
            op_name="L2_NORMALIZATION", input_shape=self.desc["input_shape"], dtype="float32",
            options=litert.L2NormOptionsT(), options_type=litert.BuiltinOptions.L2NormOptions,
        ))

    def generate_c_files(self, output_dir: Path) -> None:
        name = self.desc["name"]
        shape = self.desc["input_shape"]
        rows = math.prod(shape[:-1])
        pattern = self.desc.get("hint", {}).get("pattern", "signed")
        rng = np.random.default_rng(self.seed)
        if pattern == "signed":
            data = rng.standard_normal(shape).astype(np.float32)
        elif pattern == "nonnegative":
            data = rng.uniform(0, 1, shape).astype(np.float32)
        elif pattern == "epsilon":
            # Each last-dimension row has at most one nonzero component.
            data = np.zeros((rows, shape[-1]), dtype=np.float32)
            data[:, -1] = np.resize([0.0, -2.5e-7, 1e-6, -2e-6], rows)
            data = data.reshape(shape)
        else:
            raise ValueError(f"Unknown L2 normalization input pattern {pattern!r}")
        interpreter = load_builtin_reference(str(output_dir / f"{name}.tflite"))
        expected = run_inference_with_litert(interpreter, data)
        builder = TemplateContextBuilder()
        context = {
            "name": name, "kernel_fn": "arm_nn_l2_normalization_f32",
            "output_dtype": "float", "block_size": data.size, "rows": rows, "width": shape[-1],
            "input_array": builder.format_array_as_c_literal(data.ravel()),
            "expected_output_array": builder.format_array_as_c_literal(expected.ravel()),
            "validation_mode": "float",
        }
        suffix = "l2_normalization"
        template = f"BasicMathFunctions/{suffix}/{suffix}"
        self._write_op_outputs(output_dir, suffix, template + ".h.j2", template + ".c.j2", context,
                               {"name": name, "operator": self.desc["operator"], "operator_name": suffix})
