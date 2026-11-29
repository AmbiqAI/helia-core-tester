"""Generate contiguous Boolean mask casts and counts against LiteRT builtins."""

from pathlib import Path

import flatbuffers
import numpy as np

from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.generation.utils.litert_builder import build_unary_same_shape_op, litert
from helia_core_tester.generation.utils.litert_utils import load_builtin_reference, run_inference_with_litert
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder


def _append_sum(cast_model: bytes) -> bytes:
    """Reduce the INT32 result of CAST along the only axis of the row."""
    model = litert.ModelT.InitFromObj(litert.Model.GetRootAsModel(cast_model, 0))
    graph = model.subgraphs[0]

    axis_buffer = litert.BufferT()
    axis_buffer.data = np.array([0], dtype="<i4").tobytes()
    axis = litert.TensorT()
    axis.name, axis.type, axis.shape = "axis", litert.TensorType.INT32, [1]
    axis.buffer = len(model.buffers)
    model.buffers.append(axis_buffer)
    total = litert.TensorT()
    total.name, total.type, total.shape = "count", litert.TensorType.INT32, []

    cast_output = int(graph.outputs[0])
    axis_index = len(graph.tensors)
    total_index = axis_index + 1
    graph.tensors.extend([axis, total])
    code = litert.OperatorCodeT()
    code.builtinCode = litert.BuiltinOperator.SUM
    reduce = litert.OperatorT()
    reduce.opcodeIndex = len(model.operatorCodes)
    reduce.inputs, reduce.outputs = [cast_output, axis_index], [total_index]
    reduce.builtinOptionsType = litert.BuiltinOptions.ReducerOptions
    reduce.builtinOptions = litert.ReducerOptionsT()
    model.operatorCodes.append(code)
    graph.operators.append(reduce)
    graph.outputs = [total_index]

    builder = flatbuffers.Builder(1024)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    return bytes(builder.Output())


class OpBoolMask(OperationBase):
    def needs_keras_model(self) -> bool:
        return False

    def build_keras_model(self):
        raise NotImplementedError("Boolean masks use LiteRT builtins.")

    def validate_descriptor(self) -> None:
        outputs = ("S32",) if self.desc["operator"] == "CountTrue" else ("FP32", "S32")
        if self.tensor_dtype("input") != "BOOL" or self.tensor_dtype("output") not in outputs:
            raise ValueError(f"{self.desc['operator']} requires BOOL input and {' or '.join(outputs)} output")
        shape = self.desc["input_shape"]
        if len(shape) != 1 or not 0 < shape[0] <= (2**31 - 1) // 4:
            raise ValueError("Expected one positive row with a CAST intermediate fitting INT32_MAX bytes")
        if self.activation_name() != "NONE":
            raise ValueError("Boolean masks require activation NONE")

    def convert_to_tflite(self, model, out_path: str, rep_seed: int) -> None:
        floating = self.tensor_dtype("output") == "FP32"
        options = litert.CastOptionsT()
        options.inDataType = litert.TensorType.BOOL
        options.outDataType = litert.TensorType.FLOAT32 if floating else litert.TensorType.INT32
        data = build_unary_same_shape_op(
            op_name="CAST", input_shape=self.desc["input_shape"], dtype="bool",
            output_dtype="float32" if floating else "int32", options=options,
            options_type=litert.BuiltinOptions.CastOptions,
        )
        if self.desc["operator"] == "CountTrue":
            data = _append_sum(data)
        self._write_tflite_bytes(out_path, data)

    def generate_c_files(self, output_dir: Path) -> None:
        name = self.desc["name"]
        count, = self.desc["input_shape"]
        pattern = self.desc.get("hint", {}).get("pattern", "mixed")
        if pattern == "mixed":
            # Nonperiodic lanes and a set final lane expose dropped tails and reordered stores.
            data = np.random.default_rng(self.seed).integers(0, 2, count, dtype=np.uint8).astype(bool)
            data[0] = False
            data[-1] = True
        elif pattern in ("all_true", "all_false"):
            data = np.full(count, pattern == "all_true", dtype=bool)
        else:
            raise ValueError(f"Unknown Boolean mask pattern {pattern!r}")

        interpreter = load_builtin_reference(str(output_dir / f"{name}.tflite"))
        expected = run_inference_with_litert(interpreter, data).reshape(-1)
        reduction = self.desc["operator"] == "CountTrue"
        floating = self.tensor_dtype("output") == "FP32"
        symbol = "arm_nn_count_true" if reduction else f"arm_nn_cast_bool_{'f32' if floating else 's32'}"
        literal = TemplateContextBuilder.format_array_as_c_literal
        context = {
            "name": name, "kernel_fn": symbol, "output_dtype": "float32_t" if floating else "int32_t",
            "count": count, "output_count": expected.size,
            "input_array_str": literal(data), "expected_array_str": literal(expected),
            "validation_mode": "float" if floating else "exact_int",
        }
        template = "ComparisonFunctions/bool_mask/bool_mask"
        self._write_op_outputs(output_dir, "bool_mask", template + ".h.j2", template + ".c.j2", context,
                               {"name": name, "operator": self.desc["operator"], "operator_name": "bool_mask"})
