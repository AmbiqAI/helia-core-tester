"""Canonical operator catalog for grouped CMSIS-NN parity layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Literal, Optional


ParityKind = Literal["cmsis", "extension"]


@dataclass(frozen=True)
class OperatorSpec:
    operator: str
    family: str
    parity_kind: ParityKind
    module_path: str
    class_name: str
    descriptor_relpaths: tuple[str, ...]
    template_relpath: Optional[str]
    artifact_family_dir: str
    rationale: Optional[str] = None

    @property
    def descriptor_relpath(self) -> Optional[str]:
        if not self.descriptor_relpaths:
            return None
        return self.descriptor_relpaths[0]

    @property
    def descriptor_stem(self) -> Optional[str]:
        if self.descriptor_relpath is None:
            return None
        return Path(self.descriptor_relpath).stem


def _spec(
    operator: str,
    family: str,
    module_basename: str,
    class_name: str,
    descriptor_relpath: Optional[str] = None,
    template_relpath: Optional[str] = None,
    *,
    descriptor_relpaths: Optional[tuple[str, ...]] = None,
    parity_kind: ParityKind = "cmsis",
    rationale: Optional[str] = None,
) -> OperatorSpec:
    return OperatorSpec(
        operator=operator,
        family=family,
        parity_kind=parity_kind,
        module_path=f"helia_core_tester.generation.ops.{family}.{module_basename}",
        class_name=class_name,
        descriptor_relpaths=descriptor_relpaths or ((descriptor_relpath,) if descriptor_relpath else ()),
        template_relpath=template_relpath,
        artifact_family_dir=family,
        rationale=rationale,
    )


OPERATOR_SPECS: Dict[str, OperatorSpec] = {

    "HardSwishCompat": _spec(
        "HardSwishCompat",
        "ActivationFunctions",
        "hard_swish_compat",
        "OpHardSwishCompat",
        "ActivationFunctions/hard_swish_compat.yaml",
        None,
    ),
    "PReLU": _spec(
        "PReLU",
        "ActivationFunctions",
        "prelu",
        "OpPReLU",
        descriptor_relpaths=("ActivationFunctions/prelu.yaml", "ActivationFunctions/prelu_float.yaml"),
        template_relpath=None,
    ),
    "PReLUScalar": _spec(
        "PReLUScalar",
        "ActivationFunctions",
        "prelu_scalar",
        "OpPReLUScalar",
        "ActivationFunctions/prelu_scalar.yaml",
        None,
    ),
    "Clamp": _spec("Clamp", "ActivationFunctions", "clamp", "OpClamp", "ActivationFunctions/clamp.yaml", None),
    "NNActivationS16": _spec(
        "NNActivationS16",
        "ActivationFunctions",
        "nn_activation_s16",
        "OpNNActivationS16",
        None,
        None,
    ),
    "Relu": _spec("Relu", "ActivationFunctions", "relu", "OpRelu", "ActivationFunctions/relu.yaml", None),
    "Relu6": _spec("Relu6", "ActivationFunctions", "relu6", "OpRelu6", "ActivationFunctions/relu6.yaml", None),
    "LeakyRelu": _spec("LeakyRelu", "ActivationFunctions", "leaky_relu", "OpLeakyRelu", "ActivationFunctions/leaky_relu.yaml", None),
    "Tanh": _spec("Tanh", "ActivationFunctions", "tanh", "OpTanh", "ActivationFunctions/tanh.yaml", None),
    "Logistic": _spec("Logistic", "ActivationFunctions", "logistic", "OpLogistic", "ActivationFunctions/logistic.yaml", None),
    "Gelu": _spec(
        "Gelu",
        "ActivationFunctions",
        "gelu",
        "OpGelu",
        descriptor_relpaths=("ActivationFunctions/gelu_float.yaml", "ActivationFunctions/gelu_float16.yaml"),
        template_relpath=None,
    ),
    "HardSwishPrecise": _spec(
        "HardSwishPrecise",
        "ActivationFunctions",
        "hard_swish_precise",
        "OpHardSwishPrecise",
        descriptor_relpaths=(
            "ActivationFunctions/hard_swish_precise.yaml",
            "ActivationFunctions/hard_swish_float.yaml",
        ),
        template_relpath=None,
    ),
    "Abs": _spec(
        "Abs",
        "BasicMathFunctions",
        "abs",
        "OpAbs",
        descriptor_relpaths=("BasicMathFunctions/abs.yaml", "BasicMathFunctions/abs_float.yaml"),
        template_relpath=None,
    ),
    "Add": _spec(
        "Add",
        "BasicMathFunctions",
        "add",
        "OpAdd",
        descriptor_relpaths=("BasicMathFunctions/add.yaml", "BasicMathFunctions/add_float.yaml"),
        template_relpath=None,
    ),
    "Sub": _spec(
        "Sub",
        "BasicMathFunctions",
        "sub",
        "OpSub",
        descriptor_relpaths=("BasicMathFunctions/sub.yaml", "BasicMathFunctions/sub_float.yaml"),
        template_relpath=None,
    ),
    "Div": _spec(
        "Div", "BasicMathFunctions", "div", "OpDiv",
        "BasicMathFunctions/div_float.yaml", None,
    ),
    "Mul": _spec(
        "Mul",
        "BasicMathFunctions",
        "mul",
        "OpMul",
        descriptor_relpaths=("BasicMathFunctions/mul.yaml", "BasicMathFunctions/mul_float.yaml"),
        template_relpath=None,
    ),
    "Fill": _spec(
        "Fill",
        "BasicMathFunctions",
        "fill",
        "OpFill",
        "BasicMathFunctions/fill_float.yaml",
        None,
        rationale=(
            "arm_nn_fill_f32/f16 (ns-cmsis-nn#475) ship under Source/BasicMathFunctions; "
            "Fill was a tester-only extension with no generated templates before them."
        ),
    ),
    "ChunkedEquivalence": _spec(
        "ChunkedEquivalence",
        "BasicMathFunctions",
        "chunked_equivalence",
        "OpChunkedEquivalence",
        "BasicMathFunctions/chunked_equivalence.yaml",
        None,
        rationale=(
            "Block-size invariance property cases (issue #81): one full-length elementwise "
            "call is the bit-exact reference for chunked calls over the same data, so "
            "packed-vs-tail defects like ns-cmsis-nn#343 are caught without golden data."
        ),
    ),
    "Maximum": _spec(
        "Maximum",
        "BasicMathFunctions",
        "minmax",
        "OpMinMax",
        descriptor_relpaths=("BasicMathFunctions/maximum.yaml", "BasicMathFunctions/maximum_float.yaml"),
        template_relpath=None,
    ),
    "Minimum": _spec(
        "Minimum",
        "BasicMathFunctions",
        "minmax",
        "OpMinMax",
        descriptor_relpaths=("BasicMathFunctions/minimum.yaml", "BasicMathFunctions/minimum_float.yaml"),
        template_relpath=None,
    ),
    "Mean": _spec(
        "Mean",
        "BasicMathFunctions",
        "mean",
        "OpMean",
        descriptor_relpaths=("BasicMathFunctions/mean.yaml", "BasicMathFunctions/mean_float.yaml"),
        template_relpath=None,
    ),
    "ReduceMax": _spec(
        "ReduceMax", "BasicMathFunctions", "reduce_max", "OpReduceMax",
        descriptor_relpaths=("BasicMathFunctions/reduce_max.yaml", "BasicMathFunctions/reduce_max_float.yaml"),
        template_relpath=None,
    ),
    "ReduceSum": _spec(
        "ReduceSum",
        "BasicMathFunctions",
        "reduce_sum",
        "OpReduceSum",
        "BasicMathFunctions/reduce_sum_float.yaml",
        None,
    ),
    "ReduceMin": _spec(
        "ReduceMin", "BasicMathFunctions", "reduce_min", "OpReduceMin",
        descriptor_relpaths=("BasicMathFunctions/reduce_min.yaml", "BasicMathFunctions/reduce_min_float.yaml"),
        template_relpath=None,
    ),
    "ArgMax": _spec(
        "ArgMax", "BasicMathFunctions", "argmax", "OpArgMax",
        descriptor_relpaths=("BasicMathFunctions/argmax.yaml", "BasicMathFunctions/argmax_float.yaml"),
        template_relpath=None,
    ),
    "ArgMin": _spec(
        "ArgMin", "BasicMathFunctions", "argmin", "OpArgMin",
        descriptor_relpaths=("BasicMathFunctions/argmin.yaml", "BasicMathFunctions/argmin_float.yaml"),
        template_relpath=None,
    ),
    "CastBool": _spec(
        "CastBool", "ComparisonFunctions", "bool_mask", "OpBoolMask", template_relpath=None,
        descriptor_relpaths=("ComparisonFunctions/cast_bool.yaml", "ComparisonFunctions/cast_bool_float.yaml"),
    ),
    "CountTrue": _spec(
        "CountTrue", "ComparisonFunctions", "bool_mask", "OpBoolMask", template_relpath=None,
        descriptor_relpaths=("ComparisonFunctions/count_true.yaml",),
    ),
    "SinCos": _spec("SinCos", "BasicMathFunctions", "sincos", "OpSinCos", template_relpath=None,
                    descriptor_relpaths=("BasicMathFunctions/sincos_float.yaml",)),
    "L2Normalization": _spec("L2Normalization", "BasicMathFunctions", "l2_normalization", "OpL2Normalization",
                             template_relpath=None, descriptor_relpaths=("BasicMathFunctions/l2_norm_float.yaml",)),
    "Sqrt": _spec("Sqrt", "BasicMathFunctions", "sqrt", "OpSqrt", template_relpath=None, descriptor_relpaths=("BasicMathFunctions/sqrt.yaml", "BasicMathFunctions/sqrt_float.yaml")),
    "Rsqrt": _spec("Rsqrt", "BasicMathFunctions", "rsqrt", "OpRsqrt", template_relpath=None, descriptor_relpaths=("BasicMathFunctions/rsqrt.yaml", "BasicMathFunctions/rsqrt_float.yaml")),
    "Comparison": _spec("Comparison", "ComparisonFunctions", "comparison", "OpComparison", template_relpath=None, descriptor_relpaths=("ComparisonFunctions/comparison.yaml", "ComparisonFunctions/comparison_float.yaml")),
    "Concatenation": _spec(
        "Concatenation",
        "ConcatenationFunctions",
        "concatenation",
        "OpConcatenation",
        descriptor_relpaths=("ConcatenationFunctions/concatenation.yaml", "ConcatenationFunctions/concatenation_float.yaml"),
        template_relpath=None,
    ),
    "Split": _spec(
        "Split",
        "ConcatenationFunctions",
        "split",
        "OpSplit",
        descriptor_relpaths=("ConcatenationFunctions/split.yaml", "ConcatenationFunctions/split_float.yaml"),
        template_relpath=None,
    ),
    "Pack": _spec(
        "Pack",
        "ConcatenationFunctions",
        "pack",
        "OpPack",
        "ConcatenationFunctions/pack_float.yaml",
        None,
    ),
    "Unpack": _spec(
        "Unpack",
        "ConcatenationFunctions",
        "unpack",
        "OpUnpack",
        "ConcatenationFunctions/unpack_float.yaml",
        None,
    ),
    "Convolve": _spec(
        "Convolve",
        "ConvolutionFunctions",
        "convolve",
        "OpConvolve",
        descriptor_relpaths=("ConvolutionFunctions/convolve.yaml", "ConvolutionFunctions/convolve_float.yaml"),
        template_relpath=None,  # rendered by common/harness
    ),
    "DepthwiseConv": _spec(
        "DepthwiseConv",
        "ConvolutionFunctions",
        "depthwise_conv",
        "OpDepthwiseConv",
        descriptor_relpaths=("ConvolutionFunctions/depthwise_conv.yaml", "ConvolutionFunctions/depthwise_conv_float.yaml"),
        template_relpath=None,  # rendered by common/harness
    ),
    "TransposeConv": _spec(
        "TransposeConv",
        "ConvolutionFunctions",
        "transpose_conv",
        "OpTransposeConv",
        descriptor_relpaths=("ConvolutionFunctions/transpose_conv.yaml", "ConvolutionFunctions/transpose_conv_float.yaml"),
        template_relpath=None,  # rendered by common/harness
    ),
    "FullyConnected": _spec(
        "FullyConnected",
        "FullyConnectedFunctions",
        "fully_connected",
        "OpFullyConnected",
        descriptor_relpaths=("FullyConnectedFunctions/fully_connected.yaml", "FullyConnectedFunctions/fully_connected_float.yaml"),
        template_relpath=None,  # rendered by common/harness
    ),
    "BatchMatMul": _spec(
        "BatchMatMul",
        "FullyConnectedFunctions",
        "batch_matmul",
        "OpBatchMatMul",
        descriptor_relpaths=("FullyConnectedFunctions/batch_matmul.yaml", "FullyConnectedFunctions/batch_matmul_float.yaml"),
        template_relpath=None,  # rendered by common/harness
    ),
    "Gather": _spec(
        "Gather",
        "GatherFunctions",
        "gather",
        "OpGather",
        template_relpath=None,
        descriptor_relpaths=(
            "GatherFunctions/gather.yaml",
            "GatherFunctions/gather_float.yaml",
        ),
    ),
    "GatherND": _spec(
        "GatherND",
        "GatherFunctions",
        "gather_nd",
        "OpGatherND",
        template_relpath=None,
        descriptor_relpaths=(
            "GatherFunctions/gather_nd.yaml",
            "GatherFunctions/gather_nd_float.yaml",
        ),
    ),
    "LSTMUnidirectional": _spec(
        "LSTMUnidirectional",
        "LSTMFunctions",
        "lstm_unidirectional",
        "OpLSTMUnidirectional",
        descriptor_relpaths=("LSTMFunctions/lstm_unidirectional.yaml", "LSTMFunctions/lstm_unidirectional_float.yaml"),
        template_relpath="LSTMFunctions/lstm_unidirectional",
    ),
    "GRUUnidirectional": _spec(
        "GRUUnidirectional",
        "LSTMFunctions",
        "gru_unidirectional",
        "OpGRUUnidirectional",
        descriptor_relpaths=("LSTMFunctions/gru_unidirectional_float.yaml",),
        template_relpath="LSTMFunctions/gru_unidirectional",
    ),
    "Requantize": _spec("Requantize", "NNSupportFunctions", "requantize", "OpRequantize", "NNSupportFunctions/requantize.yaml", None),
    "BatchNorm": _spec(
        "BatchNorm",
        "NNSupportFunctions",
        "batch_norm",
        "OpBatchNorm",
        "NNSupportFunctions/batch_norm_float.yaml",
        None,
    ),
    "Pad": _spec(
        "Pad",
        "PadFunctions",
        "pad",
        "OpPad",
        descriptor_relpaths=("PadFunctions/pad.yaml", "PadFunctions/pad_float.yaml"),
        template_relpath=None,
    ),
    "AvgPool": _spec(
        "AvgPool",
        "PoolingFunctions",
        "avg_pool",
        "OpAvgPool",
        descriptor_relpaths=("PoolingFunctions/avg_pool.yaml", "PoolingFunctions/avg_pool_float.yaml"),
        template_relpath=None,
    ),
    "MaxPool": _spec(
        "MaxPool",
        "PoolingFunctions",
        "max_pool",
        "OpMaxPool",
        descriptor_relpaths=("PoolingFunctions/max_pool.yaml", "PoolingFunctions/max_pool_float.yaml"),
        template_relpath=None,
    ),
    "Quantize": _spec(
        "Quantize",
        "QuantizationFunctions",
        "quantize",
        "OpQuantize",
        descriptor_relpaths=("QuantizationFunctions/quantize.yaml", "QuantizationFunctions/quantize_float.yaml"),
        template_relpath=None,
    ),
    "Dequantize": _spec(
        "Dequantize",
        "QuantizationFunctions",
        "dequantize",
        "OpDequantize",
        descriptor_relpaths=("QuantizationFunctions/dequantize.yaml", "QuantizationFunctions/dequantize_float.yaml"),
        template_relpath=None,
    ),
    "Reshape": _spec(
        "Reshape",
        "ReshapeFunctions",
        "reshape",
        "OpReshape",
        descriptor_relpaths=("ReshapeFunctions/reshape.yaml", "ReshapeFunctions/reshape_float.yaml"),
        template_relpath=None,
    ),
    "ResizeBilinear": _spec(
        "ResizeBilinear", "ReshapeFunctions", "resize_bilinear", "OpResizeBilinear",
        descriptor_relpaths=("ReshapeFunctions/resize_bilinear.yaml", "ReshapeFunctions/resize_bilinear_float.yaml"),
        template_relpath=None,
    ),
    "ResizeNearestNeighbor": _spec(
        "ResizeNearestNeighbor",
        "ReshapeFunctions",
        "resize_nearest_neighbor",
        "OpResizeNearestNeighbor",
        "ReshapeFunctions/resize_nearest_neighbor.yaml",
        None,
    ),
    "SquaredDifference": _spec(
        "SquaredDifference",
        "BasicMathFunctions",
        "squared_difference",
        "OpSquaredDifference",
        descriptor_relpaths=(
            "BasicMathFunctions/squared_difference.yaml",
            "BasicMathFunctions/squared_difference_float.yaml",
            "BasicMathFunctions/squared_difference_broadcast_float.yaml",
        ),
        template_relpath=None,
    ),
    "SpaceToDepth": _spec("SpaceToDepth", "ReshapeFunctions", "space_to_depth", "OpSpaceToDepth", "ReshapeFunctions/space_to_depth.yaml", None),
    "DepthToSpace": _spec("DepthToSpace", "ReshapeFunctions", "depth_to_space", "OpDepthToSpace", "ReshapeFunctions/depth_to_space.yaml", None),
    "SpaceToBatchND": _spec("SpaceToBatchND", "ReshapeFunctions", "space_to_batch_nd", "OpSpaceToBatchND", "ReshapeFunctions/space_to_batch_nd.yaml", None),
    "BatchToSpaceND": _spec("BatchToSpaceND", "ReshapeFunctions", "batch_to_space_nd", "OpBatchToSpaceND", "ReshapeFunctions/batch_to_space_nd.yaml", None),
    "SVDF": _spec(
        "SVDF",
        "SVDFunctions",
        "svdf",
        "OpSVDF",
        descriptor_relpaths=("SVDFunctions/svdf.yaml", "SVDFunctions/svdf_float.yaml"),
        template_relpath="SVDFunctions/svdf",
    ),
    "Softmax": _spec(
        "Softmax",
        "SoftmaxFunctions",
        "softmax",
        "OpSoftmax",
        descriptor_relpaths=("SoftmaxFunctions/softmax.yaml", "SoftmaxFunctions/softmax_float.yaml"),
        template_relpath=None,
    ),
    "StridedSlice": _spec(
        "StridedSlice",
        "StridedSliceFunctions",
        "strided_slice",
        "OpStridedSlice",
        descriptor_relpaths=("StridedSliceFunctions/strided_slice.yaml", "StridedSliceFunctions/strided_slice_float.yaml"),
        template_relpath=None,
    ),
    "Transpose": _spec(
        "Transpose",
        "TransposeFunctions",
        "transpose",
        "OpTranspose",
        descriptor_relpaths=("TransposeFunctions/transpose.yaml", "TransposeFunctions/transpose_float.yaml"),
        template_relpath=None,
    ),
    "NNActivationFloat": _spec(
        "NNActivationFloat",
        "ActivationFunctions",
        "nn_activation_float",
        "OpNNActivationFloat",
        "ActivationFunctions/nn_activation_float.yaml",
        None,
    ),
    "Squeeze": _spec(
        "Squeeze",
        "TesterExtensions",
        "squeeze",
        "OpSqueeze",
        "TesterExtensions/squeeze.yaml",
        None,
        parity_kind="extension",
        rationale="Tester-only op retained for existing standalone generation coverage.",
    ),
    "Tile": _spec("Tile", "TileFunctions", "tile", "OpTile", "TileFunctions/tile.yaml", None),
    "BroadcastTo": _spec("BroadcastTo", "BroadcastFunctions", "broadcast_to", "OpBroadcastTo", "BroadcastFunctions/broadcast_to.yaml", None),
    "ScatterNd": _spec("ScatterNd", "ScatterFunctions", "scatter_nd", "OpScatterNd", "ScatterFunctions/scatter_nd.yaml", None),
    "MirrorPad": _spec("MirrorPad", "PadFunctions", "mirror_pad", "OpMirrorPad", "PadFunctions/mirror_pad.yaml", None),
    "SelectV2": _spec("SelectV2", "SelectFunctions", "select_v2", "OpSelectV2", template_relpath=None, descriptor_relpaths=("SelectFunctions/select_v2.yaml", "SelectFunctions/select_v2_float.yaml")),
    "Where": _spec("Where", "SelectFunctions", "where", "OpWhere", "SelectFunctions/where.yaml", None),
    "ReverseSequence": _spec("ReverseSequence", "ReverseSequenceFunctions", "reverse_sequence", "OpReverseSequence", "ReverseSequenceFunctions/reverse_sequence.yaml", None),
    "DynamicUpdateSlice": _spec("DynamicUpdateSlice", "DynamicUpdateSliceFunctions", "dynamic_update_slice", "OpDynamicUpdateSlice", "DynamicUpdateSliceFunctions/dynamic_update_slice.yaml", None),
}


def get_operator_spec(operator: str) -> OperatorSpec:
    try:
        return OPERATOR_SPECS[operator]
    except KeyError as exc:
        raise KeyError(f"Unknown operator: {operator}") from exc


def iter_operator_specs() -> Iterable[OperatorSpec]:
    return OPERATOR_SPECS.values()


def template_candidates(operator: str, template_path: str) -> Iterable[str]:
    spec = get_operator_spec(operator)
    seen: set[str] = set()
    if template_path not in seen:
        seen.add(template_path)
        yield template_path
    if template_path.startswith("common/"):
        return
    if spec.template_relpath:
        filename = Path(template_path).name
        candidate = f"{spec.template_relpath}/{filename}"
        if candidate not in seen:
            yield candidate


def validate_catalog_paths(repo_root: Path) -> list[str]:
    errors: list[str] = []
    repo_root = Path(repo_root)
    ops_root = repo_root / "helia_core_tester" / "generation" / "ops"
    descriptors_root = repo_root / "assets" / "descriptors"
    templates_root = repo_root / "assets" / "templates"

    for spec in iter_operator_specs():
        module_relpath = Path(*spec.module_path.split(".")[-2:]).with_suffix(".py")
        if not (ops_root / module_relpath).exists():
            errors.append(f"Missing module for {spec.operator}: {module_relpath}")
        for descriptor_relpath in spec.descriptor_relpaths:
            if not (descriptors_root / descriptor_relpath).exists():
                errors.append(f"Missing descriptor for {spec.operator}: {descriptor_relpath}")
        if spec.template_relpath is not None and not (templates_root / spec.template_relpath).exists():
            errors.append(f"Missing template directory for {spec.operator}: {spec.template_relpath}")

    return errors


__all__ = [
    "OPERATOR_SPECS",
    "OperatorSpec",
    "ParityKind",
    "get_operator_spec",
    "iter_operator_specs",
    "template_candidates",
    "validate_catalog_paths",
]
