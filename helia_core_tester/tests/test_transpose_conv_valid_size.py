"""A VALID TransposeConv has Keras's output size, h * stride + max(kernel - stride, 0): a kernel shorter than its
stride keeps the trailing bias-only rows and columns that main's converter-built cases tested."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest

from helia_core_tester.core.discovery import find_descriptors_dir
from helia_core_tester.generation.io.descriptors import load_all_descriptors
from helia_core_tester.generation.ops import get_op_map

SEED = 500
_DIMS = re.compile(r"_output_dims = \{\s*\.n = (\d+),\s*\.h = (\d+),\s*\.w = (\d+),\s*\.c = (\d+)")


@pytest.fixture(scope="module")
def valid_cases() -> dict[str, dict]:
    return {d["name"]: d for d in load_all_descriptors(str(find_descriptors_dir()))
            if d.get("operator") == "TransposeConv" and str(d.get("padding", "valid")).lower() == "valid"}


def _output_hw(desc: dict, tmp_path: Path) -> tuple[int, int]:
    op = get_op_map()[desc["operator"]](copy.deepcopy(desc), SEED, target_cpu="cortex-m55")
    out = tmp_path / desc["name"]
    out.mkdir()
    op.generate_c_files(out)
    found = _DIMS.findall("\n".join(p.read_text() for p in out.rglob("*.h")))
    assert len(found) == 1, found
    return int(found[0][1]), int(found[0][2])


def _strides(desc: dict) -> tuple[int, int]:
    s = desc.get("strides", [1, 1])
    return (int(s), int(s)) if isinstance(s, int) else (int(s[0]), int(s[1]))


@pytest.mark.parametrize("name, hw", [
    ("transpose_conv_kernel_below_stride_valid_s16", (9, 20)),
    ("transpose_conv_valid_kernel2x2_stride3x1_no_bias_s8", (9, 4)),
    ("transpose_conv_reverse_valid_kernel1x1_stride2x2_no_bias_s8", (2, 4)),
])
def test_kernel_below_stride_keeps_the_bias_only_tail(valid_cases, tmp_path: Path, name: str, hw) -> None:
    assert _output_hw(valid_cases[name], tmp_path) == hw


def test_every_valid_case_has_the_keras_size(valid_cases, tmp_path: Path) -> None:
    below = 0
    for desc in valid_cases.values():
        _, h, w, _ = desc["input_shape"]
        kh, kw = desc["filter_shape"][:2]
        sh, sw = _strides(desc)
        below += kh < sh or kw < sw
        assert _output_hw(desc, tmp_path) == (h * sh + max(kh - sh, 0), w * sw + max(kw - sw, 0)), desc["name"]
    assert below >= 3
