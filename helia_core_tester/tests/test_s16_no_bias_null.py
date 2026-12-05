"""A bias-less s16 FullyConnected or TransposeConv case calls the kernel with a NULL bias, as main did, so a
kernel that dereferences the bias unconditionally fails; its golden still runs on an all-zero bias."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pytest

from helia_core_tester.core.discovery import find_descriptors_dir
from helia_core_tester.generation.io.descriptors import load_all_descriptors
from helia_core_tester.generation.ops import get_op_map

SEED = 500
_OPS = ("FullyConnected", "TransposeConv")
_BIAS_ARG = re.compile(r"^\s*(\S+), /\* bias_data \*/", re.M)


def _s16(desc: dict) -> bool:
    return str(desc.get("activation_dtype", desc.get("dtype", ""))).upper() == "S16" or desc["name"].endswith("_s16")


@pytest.fixture(scope="module")
def descriptors() -> list[dict]:
    return [d for d in load_all_descriptors(str(find_descriptors_dir()))
            if d.get("operator") in _OPS and _s16(d)]


def _generate(desc: dict, tmp_path: Path):
    op = get_op_map()[desc["operator"]](copy.deepcopy(desc), SEED, target_cpu="cortex-m55")
    out = tmp_path / desc["name"]
    out.mkdir()
    op.generate_c_files(out)
    sources = "\n".join(p.read_text() for p in sorted(out.rglob("*.[ch]")))
    return op.reference, sources


def test_every_operator_has_a_bias_less_s16_case(descriptors) -> None:
    covered = {d["operator"] for d in descriptors if d.get("use_bias") is False}
    assert covered == set(_OPS)


def test_bias_less_s16_cases_pass_null_and_compute_on_zeros(descriptors, tmp_path: Path) -> None:
    cases = [d for d in descriptors if d.get("use_bias") is False]
    for desc in cases:
        call, sources = _generate(desc, tmp_path)
        assert _BIAS_ARG.findall(sources) == ["NULL"], desc["name"]
        assert f"{desc['name']}_biases = NULL" in sources, desc["name"]
        bias = call.inputs["bias"]
        out_c = call.output_shapes["output"][-1]
        assert bias.shape == (out_c,) and bias.dtype == np.int64 and not bias.any(), desc["name"]


def test_s16_cases_with_a_bias_still_pass_the_array(descriptors, tmp_path: Path) -> None:
    desc = next(d for d in descriptors if d.get("use_bias", True) is not False)
    _, sources = _generate(desc, tmp_path)
    assert _BIAS_ARG.findall(sources) == [f"{desc['name']}_biases"]
