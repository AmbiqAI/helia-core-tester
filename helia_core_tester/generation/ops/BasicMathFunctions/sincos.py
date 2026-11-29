"""Generate two independent LiteRT outputs for a direct paired FP32 or FP16 call."""

import math
from pathlib import Path

import flatbuffers
import numpy as np

from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.generation.utils.litert_builder import build_unary_same_shape_op, litert
from helia_core_tester.generation.utils.litert_utils import load_builtin_reference
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder


class OpSinCos(OperationBase):
    def needs_keras_model(self) -> bool:
        return False

    def build_keras_model(self):
        raise NotImplementedError("SinCos uses LiteRT builtins.")

    def validate_descriptor(self) -> None:
        dtype = self.tensor_dtype("input")
        if dtype not in ("FP32", "FP16") or self.tensor_dtype("output") != dtype:
            raise ValueError("SinCos requires matching FP32 or FP16 input and outputs")
        shape = self.desc["input_shape"]
        element_bytes = 2 if dtype == "FP16" else 4
        if not shape or min(shape) <= 0 or math.prod(shape) > (2**31 - 1) // element_bytes:
            raise ValueError("SinCos requires positive dimensions and tensor bytes fitting INT32_MAX")
        if self.activation_name() != "NONE":
            raise ValueError("SinCos requires activation NONE")

    def convert_to_tflite(self, model, out_path: str, rep_seed: int) -> None:
        # Keep both reference operators in the exported model, sharing tensor 0.
        def unary(name):
            data = build_unary_same_shape_op(op_name=name, input_shape=self.desc["input_shape"], dtype="float32")
            return litert.ModelT.InitFromObj(litert.Model.GetRootAsModel(data, 0))

        graph = unary("SIN")
        cosine = unary("COS")
        subgraph = graph.subgraphs[0]
        cos_op = cosine.subgraphs[0].operators[0]
        cos_op.opcodeIndex = 1
        cos_op.outputs = [2]
        graph.operatorCodes.append(cosine.operatorCodes[0])
        subgraph.operators.append(cos_op)
        subgraph.tensors.append(cosine.subgraphs[0].tensors[1])
        subgraph.tensors[1].name = "sine"
        subgraph.tensors[2].name = "cosine"
        subgraph.outputs = [1, 2]
        builder = flatbuffers.Builder(1024)
        builder.Finish(graph.Pack(builder), file_identifier=b"TFL3")
        self._write_tflite_bytes(out_path, bytes(builder.Output()))

    def generate_c_files(self, output_dir: Path) -> None:
        name = self.desc["name"]
        shape = self.desc["input_shape"]
        count = math.prod(shape)
        pattern = self.desc.get("hint", {}).get("pattern", "encoder")
        half = self.tensor_dtype("input") == "FP16"
        dtype = np.float16 if half else np.float32
        if pattern == "encoder":
            # One representative position with logarithmically spaced frequencies.
            values = (191 * np.geomspace(1.0, 1e-4, count)).astype(dtype)
        elif pattern == "mixed":
            if half:
                angles = [0., -0., -0.75, np.pi/2, -np.pi, 2., 65504., 2**-14, 256.,
                          177.5, -355., -65504., 3*np.pi/2, -31.5, 1., -0.125, 0.375]
            else:
                angles = [0., -0., -0.75, np.pi/2, -np.pi, 2., 1e10, 1e-20, 256.,
                          np.nextafter(np.float32(256), np.float32(np.inf)), -256.,
                          -1e7, 3*np.pi/2, -31.5, 1., -0.125, 0.375]
            values = np.resize(np.array(angles, dtype=dtype), count)
        else:
            raise ValueError(f"Unknown SinCos input pattern {pattern!r}")
        reference = load_builtin_reference(str(output_dir / f"{name}.tflite"))
        reference.set_tensor(reference.get_input_details()[0]["index"], values.astype(np.float32).reshape(shape))
        reference.invoke()
        literal = TemplateContextBuilder.format_array_as_c_literal
        context = {"name": name, "block_size": count, "output_dtype": "float16_t" if half else "float",
                   "kernel_fn": "arm_nn_sincos_f16" if half else "arm_nn_sincos_f32",
                   "input_array_str": literal(values), "validation_mode": "float"}
        if half:
            context["max_ulp"] = 1
        for output in reference.get_output_details():
            context[output["name"] + "_array_str"] = literal(reference.get_tensor(output["index"]).astype(dtype))
        template = "BasicMathFunctions/sincos/sincos"
        self._write_op_outputs(output_dir, "sincos", template + ".h.j2", template + ".c.j2", context,
                               {"name": name, "operator": "SinCos", "operator_name": "sincos"})
