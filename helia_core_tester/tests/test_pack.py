"""A library's own pack: the profile block, its modules, its descriptors and the cases they render."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from typer.testing import CliRunner

from helia_core_tester.contract import ir as contract_ir
from helia_core_tester.core import harness as harness_mod
from helia_core_tester.core.library import LibraryProfileError, load_profile, require_supported
from helia_core_tester.generation.reference import host_kernels as hk
from helia_core_tester.pack import API_VERSION, CaseSpec, PackError, Registry, api_version_problem
from helia_core_tester.pack import cli as pack_cli
from helia_core_tester.pack import loader as pack_loader
from helia_core_tester.pack.descriptors import load_case_descriptors, load_pack_descriptors

_HARNESS = (
    "harness:\n  includes: [dsp.h]\n  header_includes: [dsp.h]\n"
    "  status:\n    type: dsp_status\n    success: DSP_OK\n    argument_error: DSP_ARG\n"
    "    codes: {DSP_OK: 0, DSP_ARG: -1, DSP_LEN: -2}\n"
)
_FUNCTIONS = [
    ("arm_add_q15", [("in", "pSrcA", "const q15_t *"), ("in", "pSrcB", "const q15_t *"),
                     ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_add_f32", [("in", "pSrcA", "const float32_t *"), ("in", "pSrcB", "const float32_t *"),
                     ("out", "pDst", "float32_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_offset_q15", [("in", "pSrc", "const q15_t *"), ("in", "offset", "q15_t"),
                        ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_max_q15", [("in", "pSrc", "const q15_t *"), ("in", "blockSize", "uint32_t"),
                     ("out", "pResult", "q15_t *"), ("out", "pIndex", "uint32_t *")]),
    ("arm_add_f64", [("in", "pSrcA", "const float64_t *"), ("in", "pSrcB", "const float64_t *"),
                     ("out", "pDst", "float64_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_state_q15", [("in", "pSrc", "const q15_t *"), ("in,out", "pState", "q15_t *"),
                       ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_mix_f32", [("in", "pSrc", "const uint64_t *"), ("out", "pDst", "float32_t *"),
                     ("in", "blockSize", "uint32_t")]),
    ("arm_sized_q15", [("in", "pSrc", "const q15_t *"), ("out", "pDst", "q15_t *"), ("in", "blockSize", "size_t")]),
    ("arm_gather_q15", [("in", "pSrc", "const q15_t *"), ("in", "pIndex", "const int32_t *"),
                        ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_rows_q15", [("in", "pRows", "const q15_t * const *"), ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_mix16_f32", [("in", "pSrcA", "const float32_t *"), ("in", "pSrcB", "const float16_t *"),
                       ("out", "pDst", "float32_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_ret_f32", [("in", "pSrcA", "const float32_t *"), ("out", "pDst", "float32_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_ret_q15", [("in", "pSrcA", "const q15_t *"), ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_power_q31", [("in", "pSrc", "const q31_t *"), ("in", "blockSize", "uint32_t"), ("out", "pResult", "q63_t *")]),
    ("arm_select_u8", [("in", "pSrc", "const uint8_t *"), ("in", "pMask", "const uint32_t *"),
                       ("in", "fill", "uint32_t"), ("out", "pDst", "uint8_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_shift_q63", [("in", "pSrc", "const q63_t *"), ("in", "bias", "q63_t"), ("in", "scale", "float64_t"),
                       ("out", "pDst", "q63_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_none_q15", [("in", "pSrc", "const q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_sin_f32", [("in", "x", "float32_t")]),
    ("arm_ptr_f32", [("in", "x", "float32_t")]),
    ("arm_entropy_f64", [("in", "pSrcA", "const float64_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_status_state_q15", [("in", "pSrc", "const q15_t *"), ("in,out", "pState", "q15_t *"),
                              ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_circ_q15", [("in", "pSrc", "const q15_t *"), ("in,out", "pBuf", "q15_t *"), ("in,out", "pOffset", "uint16_t *"),
                      ("in", "blockSize", "uint32_t")]),
    ("arm_max_f32", [("in", "pSrc", "const float32_t *"), ("in", "blockSize", "uint32_t"),
                     ("out", "pResult", "float32_t *"), ("out", "pIndex", "uint32_t *")]),
    ("arm_minmax_q15", [("in", "pSrc", "const q15_t *"), ("in", "blockSize", "uint32_t"),
                        ("out", "pMin", "q15_t *"), ("out", "pMax", "q15_t *")]),
    ("arm_fill_q15", [("in", "blockSize", "uint32_t"), ("out", "pLow", "q15_t *"), ("out", "pHigh", "q15_t *")]),
]
_TYPES = [
    ("arm_matrix_instance_f32", [("numRows", "uint16_t"), ("numCols", "uint16_t"), ("pData", "float32_t *")]),
    ("arm_fir_instance_q15", [("numTaps", "uint16_t"), ("pState", "q15_t *"), ("pCoeffs", "const q15_t *")]),
    ("arm_window_instance_f32", [("pTable", "const float32_t *"), ("lut", "float32_t", "[4]")]),
    ("arm_mixed_instance_f32", [("pA", "const float32_t *"), ("pB", "const float16_t *")]),
]
_FUNCTIONS += [
    ("arm_mat_init_f32", [("in,out", "S", "arm_matrix_instance_f32 *"), ("in", "nRows", "uint16_t"),
                          ("in", "nColumns", "uint16_t"), ("in", "pData", "float32_t *")]),
    ("arm_mat_add_f32", [("in", "pSrcA", "const arm_matrix_instance_f32 *"),
                         ("in", "pSrcB", "const arm_matrix_instance_f32 *"), ("out", "pDst", "arm_matrix_instance_f32 *")]),
    ("arm_fir_init_q15", [("in,out", "S", "arm_fir_instance_q15 *"), ("in", "numTaps", "uint16_t"),
                          ("in", "pCoeffs", "const q15_t *"), ("out", "pState", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_fir_q15", [("in", "S", "const arm_fir_instance_q15 *"), ("in", "pSrc", "const q15_t *"),
                     ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_win_f32", [("in", "S", "const arm_window_instance_f32 *"), ("out", "pDst", "float32_t *")]),
    ("arm_mat_init_data_f32", [("in,out", "S", "arm_matrix_instance_f32 *"), ("in", "nRows", "uint16_t"),
                               ("in", "nColumns", "uint16_t"), ("in", "data", "float32_t *")]),
    ("arm_mat_init_q15data_f32", [("in,out", "S", "arm_matrix_instance_f32 *"), ("in", "nRows", "uint16_t"),
                                  ("in", "nColumns", "uint16_t"), ("in", "pData", "q15_t *")]),
    ("arm_mat_init_rows_f32", [("in,out", "S", "arm_matrix_instance_f32 *"), ("in", "nRows", "uint16_t"),
                               ("in", "nColumns", "uint16_t"), ("in", "pData", "float32_t * *")]),
    ("arm_mat_acc_f32", [("in,out", "pAcc", "arm_matrix_instance_f32 *"), ("in", "pSrc", "const float32_t *"),
                         ("out", "pDst", "float32_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_mixed_f32", [("in", "S", "const arm_mixed_instance_f32 *"), ("out", "pDst", "float32_t *"),
                       ("in", "blockSize", "uint32_t")]),
]
_ENUMS = [
    ("arm_sort_alg", [("ARM_SORT_BUBBLE", 1), ("ARM_SORT_QUICK", 4)]),
    ("arm_sort_dir", [("ARM_SORT_DESCENDING", 0), ("ARM_SORT_ASCENDING", 1)]),
    ("arm_dtw_window", [("ARM_DTW_SAKOE_CHIBA_WINDOW", 1), ("ARM_DTW_SLANTED_BAND_WINDOW", 3)]),
]
_TYPES += [("arm_sort_instance_q15", [("alg", "arm_sort_alg"), ("dir", "arm_sort_dir"), ("depth", "int")])]
_FUNCTIONS += [
    ("arm_order_q15", [("in", "pSrc", "const q15_t *"), ("in", "dir", "arm_sort_dir"), ("out", "pDst", "q15_t *"),
                       ("in", "blockSize", "uint32_t")]),
    ("arm_levinson_q15", [("in", "pSrc", "const q15_t *"), ("out", "pDst", "q15_t *"), ("in", "nbCoefs", "int")]),
    ("arm_band_q15", [("in", "pSrc", "const q15_t *"), ("in", "kind", "const arm_dtw_window"),
                      ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_sort_q15", [("in", "S", "const arm_sort_instance_q15 *"), ("in", "pSrc", "const q15_t *"),
                      ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
    ("arm_count_q15", [("in", "pSrc", "const int *"), ("out", "pDst", "q15_t *"), ("in", "blockSize", "uint32_t")]),
]
_FUNCTIONS += [
    ("arm_root_q15", [("in", "in", "q15_t"), ("out", "pOut", "q15_t *")]),
    ("arm_divide_q15", [("in", "numerator", "q15_t"), ("in", "denominator", "q15_t"), ("out", "quotient", "q15_t *"),
                        ("out", "shift", "int16_t *")]),
    ("arm_clash_q15", [("in", "pOut_first_call", "const q15_t *"), ("out", "pOut", "q15_t *")]),
]
# Return types other than void.
_RETURNS = {"arm_status_state_q15": "dsp_status",
            "arm_ret_f32": "float32_t", "arm_ret_q15": "dsp_status", "arm_minmax_q15": "dsp_status",
            "arm_mat_add_f32": "dsp_status", "arm_fir_init_q15": "dsp_status",
            "arm_sin_f32": "float32_t", "arm_ptr_f32": "float32_t *", "arm_entropy_f64": "float64_t",
            "arm_root_q15": "dsp_status", "arm_divide_q15": "dsp_status", "arm_clash_q15": "dsp_status"}

_BINARY = '''
import numpy as np
from helia_core_tester.pack import CaseSpec

HCT_PACK_API = "1.0"


def binary(case):
    n = int(case.values.get("n", 9))
    dtype = np.int16 if case.param("pSrcA").element == "q15_t" else np.float32
    a = np.arange(n, dtype=dtype)
    b = (np.arange(n, dtype=dtype) * 3)
    golden = case.values.get("golden")
    return CaseSpec(arrays={"pSrcA": a, "pSrcB": b}, output="pDst", output_count=n,
                    scalars={"blockSize": n}, golden=None if golden is None else (a + b).astype(dtype))


def register(pack):
    pack.generator("basic.binary", binary, entries=["arm_add_q15", "arm_add_f32", "arm_add_f64", "arm_mix16_f32",
                                                    "arm_ret_f32", "arm_ret_q15", "arm_none_q15",
                                                    "arm_minmax_q15", "arm_max_q15"])
'''


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch):
    for key in (harness_mod.PROFILE_ENV, "CMSIS_NN_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(harness_mod, "_REGISTERED", {})

    def clear() -> None:
        harness_mod._library_of_root.cache_clear()
        harness_mod._profile_file.cache_clear()
        pack_loader._CACHE.clear()
        contract_ir._CACHE.clear()

    clear()
    yield
    clear()


def _library(root: Path, *, pack: Optional[str] = None, modules: dict | None = None,
             descriptors: dict | None = None, library: str = "cmsis-dsp",
             contract_library: Optional[str] = None) -> Path:
    """A small DSP-like library: a header, its contract export and a profile below Testing/hct."""
    (root / "Include").mkdir(parents=True, exist_ok=True)
    header, records, types, enums = [], [], [], []
    for enum_name, enumerators in _ENUMS:
        header.append("typedef enum {" + ", ".join(f"{n} = {v}" for n, v in enumerators) + f"}} {enum_name};")
        enums.append({"name": enum_name, "header": "Include/dsp.h",
                      "enumerators": [{"name": n, "value": v} for n, v in enumerators]})
    for type_name, fields in _TYPES:
        header.append("typedef struct {" + " ".join(f"{t} {n}{e[0] if e else ''};" for n, t, *e in fields)
                      + f"}} {type_name};")
        types.append({"name": type_name, "header": "Include/dsp.h",
                      "fields": [{"name": n, "type": t, **({"extent": e[0]} if e else {})} for n, t, *e in fields]})
    for name, params in _FUNCTIONS:
        returns = _RETURNS.get(name, "void")
        header.append(f"{returns} {name}({', '.join(f'{t} {n}' for _, n, t in params)});")
        records.append({"name": name, "header": "Include/dsp.h", "line": len(header), "guards": [],
                        "returns": returns,
                        "params": [{"direction": d, "name": n, "type": t} for d, n, t in params]})
    (root / "Include" / "dsp.h").write_text("\n".join(header) + "\n")
    pack_dir = root / "Testing" / "hct"
    (pack_dir / "descriptors").mkdir(parents=True, exist_ok=True)
    (pack_dir / "kernel_contracts.json").write_text(json.dumps(
        {"schema": "hct/kernel-contracts/1", "library": contract_library or library, "functions": records,
         "types": types, "enums": enums}))
    for name, text in (modules if modules is not None else {"basic": _BINARY}).items():
        (pack_dir / f"{name}.py").write_text(text)
    for rel, text in (descriptors or {}).items():
        target = pack_dir / "descriptors" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    block = pack if pack is not None else (
        "pack:\n  api: \"1.0\"\n  descriptors: descriptors\n  modules: ["
        + ", ".join(modules if modules is not None else {"basic": _BINARY}) + "]\n")
    (pack_dir / "hct-library.yaml").write_text(
        f"schema: hct/library-profile/1\nlibrary: {library}\nsource_root: ../..\n"
        "contracts:\n  signatures: kernel_contracts.json\n" + _HARNESS + block)
    return pack_dir / "hct-library.yaml"


def _use(monkeypatch: pytest.MonkeyPatch, profile: Path) -> None:
    monkeypatch.setenv(harness_mod.PROFILE_ENV, str(profile))
    monkeypatch.setenv("CMSIS_NN_ROOT", str(load_profile(profile).source_root))


def _doc(name: str, entry: str = "arm_add_q15", **fields) -> str:
    lines = [f"schema: hct/descriptor/1", f"name: {name}", f"entry: {entry}"]
    lines += [f"{key}: {json.dumps(value)}" for key, value in fields.items()]
    return "\n".join(lines) + "\n"


def _cases(monkeypatch, tmp_path, descriptors: dict, **kwargs):
    profile = _library(tmp_path, descriptors=descriptors, **kwargs)
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    return load_case_descriptors(load_all_descriptors)


# --- the API version ---------------------------------------------------------------------------

@pytest.mark.parametrize("value, ok", [("1.0", True), ("1.4", True), ("1.5", True),
                                       (f"1.{API_VERSION[1]}", True), ("1.6", False), ("1.9", False),
                                       ("2.0", False), ("0.9", False), ("1", False), (1.0, False), (None, False)])
def test_api_version(value, ok) -> None:
    assert (api_version_problem(value) is None) == ok


# --- the profile block -------------------------------------------------------------------------

def test_the_profile_names_the_pack(tmp_path) -> None:
    profile = load_profile(_library(tmp_path))
    assert profile.pack.api == "1.0"
    assert profile.pack.root == (tmp_path / "Testing" / "hct").resolve()
    assert profile.pack.descriptors == profile.pack.root / "descriptors"
    assert profile.pack.modules == ("basic",)
    assert require_supported(profile) is profile


@pytest.mark.parametrize("block, said", [
    ('pack:\n  api: "2.0"\n  descriptors: descriptors\n', "not supported"),
    ('pack:\n  api: "1.9"\n  descriptors: descriptors\n', "not supported"),
    ('pack:\n  api: "one"\n  descriptors: descriptors\n', "does not match"),
    ('pack:\n  api: "1.0"\n', "'descriptors' is a required property"),
    ('pack:\n  api: "1.0"\n  descriptors: missing\n', "is not a directory"),
    ('pack:\n  api: "1.0"\n  descriptors: /abs\n', "relative POSIX path"),
    ('pack:\n  api: "1.0"\n  descriptors: ../../../outside\n', "must not contain '..'"),
    ('pack:\n  api: "1.0"\n  path: nowhere\n  descriptors: descriptors\n', "is not a directory"),
    ('pack:\n  api: "1.0"\n  descriptors: descriptors\n  modules: [absent]\n', "'absent' has no"),
    ('pack:\n  api: "1.0"\n  descriptors: descriptors\n  modules: ["bad-name"]\n', "does not match"),
    ('pack:\n  api: "1.0"\n  descriptors: descriptors\n  extra: 1\n', "Additional properties"),
])
def test_the_profile_refuses_a_bad_pack_block(tmp_path, block, said) -> None:
    with pytest.raises(LibraryProfileError, match=said):
        load_profile(_library(tmp_path, pack=block))


def test_a_pack_path_that_escapes_through_a_symlink_is_refused(tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    lib = tmp_path / "lib"
    profile = _library(lib, pack='pack:\n  api: "1.0"\n  descriptors: link\n')
    (profile.parent / "link").symlink_to(outside)
    with pytest.raises(LibraryProfileError, match="outside source_root"):
        load_profile(profile)


@pytest.mark.parametrize("drop", ["pack", "harness", "contracts"])
def test_another_library_runs_only_from_a_whole_pack(tmp_path, drop) -> None:
    profile = _library(tmp_path)
    text = profile.read_text()
    if drop == "pack":
        text = text[:text.index("pack:")]
    elif drop == "harness":
        text = text[:text.index("harness:")] + text[text.index("pack:"):]
    else:
        text = text.replace("contracts:\n  signatures: kernel_contracts.json\n", "")
    profile.write_text(text)
    with pytest.raises(LibraryProfileError, match=f"must name {drop}"):
        require_supported(load_profile(profile))


# --- modules -------------------------------------------------------------------------------------

def _load(tmp_path, modules: dict) -> pack_loader.LoadedPack:
    return pack_loader.load_pack(load_profile(_library(tmp_path, modules=modules)))


@pytest.mark.parametrize("text, said", [
    ("raise RuntimeError('boom')\n", "import failed: RuntimeError: boom"),
    ("HCT_PACK_API = '1.0'\n", "defines no register"),
    ("def register(pack):\n    pass\n", "HCT_PACK_API: API version None"),
    ("HCT_PACK_API = '2.0'\ndef register(pack):\n    pass\n", "HCT_PACK_API: API version 2.0 is not supported"),
    ("HCT_PACK_API = '1.0'\ndef register(pack):\n    raise ValueError('nope')\n", "register\\(\\) failed: ValueError"),
    ("HCT_PACK_API = '1.0'\ndef register(pack):\n    pack.generator('a', len, entries=[])\n", "claims no entries"),
    ("HCT_PACK_API = '1.0'\ndef register(pack):\n    pack.generator('a', len, entries='arm_*')\n",
     "must be a list"),
    ("HCT_PACK_API = '1.0'\ndef register(pack):\n    pack.generator('a b', len, entries=['x'])\n",
     "not a dotted identifier"),
    ("HCT_PACK_API = '1.0'\ndef register(pack):\n    pack.generator('a', 3, entries=['x'])\n", "not callable"),
    ("HCT_PACK_API = '1.0'\ndef register(pack):\n    pack.generator('a', len, entries=['x;y'])\n",
     "not a C identifier"),
    ("HCT_PACK_API = '1.0'\ndef register(pack):\n    pack.generator('a', len, entries=['x'])\n"
     "    pack.generator('a', len, entries=['y'])\n", "already registered"),
])
def test_a_bad_module_is_refused(tmp_path, text, said) -> None:
    with pytest.raises(PackError, match=said):
        _load(tmp_path, {"m": text})


def test_the_registry_is_frozen_once_loaded(tmp_path) -> None:
    pack = _load(tmp_path, {"basic": _BINARY})
    with pytest.raises(PackError, match="frozen"):
        pack.registry.generator("late", len, entries=["x"])


def test_modules_import_each_other_and_cannot_shadow_the_standard_library(tmp_path) -> None:
    helper = "VALUE = 7\n"
    shadow = "raise RuntimeError('the pack shadowed json')\n"
    main = ("import json\nfrom . import helper\nHCT_PACK_API = '1.0'\n"
            "def register(pack):\n    pack.generator(f'g{helper.VALUE}', len, entries=['arm_*'])\n")
    profile = _library(tmp_path, modules={"main": main})
    (profile.parent / "helper.py").write_text(helper)
    (profile.parent / "json.py").write_text(shadow)
    pack = pack_loader.load_pack(load_profile(profile))
    assert "g7" in pack.registry.generators
    assert profile.parent / "helper.py" in pack.files
    import json as stdlib_json

    assert stdlib_json.dumps([1]) == "[1]"


def test_generator_lookup_needs_one_claim(tmp_path) -> None:
    registry = Registry()
    registry.generator("a", len, entries=["arm_add_*"])
    registry.generator("b", len, entries=["arm_add_q15"])
    with pytest.raises(PackError, match="claimed by a, b"):
        registry.generator_for("arm_add_q15", None, "case")
    assert registry.generator_for("arm_add_q15", "b", "case").key == "b"
    assert registry.generator_for("arm_add_f32", None, "case").key == "a"
    with pytest.raises(PackError, match="no generator claims arm_mult_q15"):
        registry.generator_for("arm_mult_q15", None, "case")
    with pytest.raises(PackError, match="does not claim arm_mult_q15"):
        registry.generator_for("arm_mult_q15", "a", "case")
    with pytest.raises(PackError, match="no generator 'c'"):
        registry.generator_for("arm_add_q15", "c", "case")


def test_a_pack_file_change_changes_its_digest(tmp_path) -> None:
    profile = load_profile(_library(tmp_path))
    before = pack_loader.files_digest(pack_loader.load_pack(profile))
    (tmp_path / "Testing" / "hct" / "rules.py").write_text("X = 1\n")
    after = pack_loader.files_digest(pack_loader.load_pack(profile))
    assert before != after
    assert pack_loader.files_digest(None) == ""


# --- descriptors ---------------------------------------------------------------------------------

def test_descriptors_load_as_cases(monkeypatch, tmp_path) -> None:
    cases, pack = _cases(monkeypatch, tmp_path, {
        "BasicMath/add.yaml": _doc("add_q15", params={"n": 9}) + "---\n" + _doc("add_f32", entry="arm_add_f32")})
    assert pack is not None
    by_name = {c["name"]: c for c in cases}
    assert by_name["add_q15"]["operator"] == "basic.binary"
    assert by_name["add_q15"]["suite"] == "int"
    assert by_name["add_q15"]["resolved_tensor_dtypes"] == {"input": "S16", "output": "S16"}
    assert by_name["add_q15"]["resolved_comparison"] == {"mode": "exact_int"}
    assert by_name["add_q15"]["_family"] == "BasicMath" and by_name["add_q15"]["_pack"]
    assert by_name["add_f32"]["suite"] == "float"
    assert by_name["add_f32"]["resolved_comparison"]["mode"] == "float"


def test_an_empty_pack_has_no_cases(monkeypatch, tmp_path) -> None:
    cases, pack = _cases(monkeypatch, tmp_path, {})
    assert cases == [] and pack is not None


@pytest.mark.parametrize("files, said", [
    ({"BasicMath/a.yaml": "schema: hct/descriptor/2\nname: a\nentry: arm_add_q15\n"}, "is not hct/descriptor/1"),
    ({"BasicMath/a.yaml": _doc("a") + "bogus: 1\n"}, "Additional properties"),
    ({"BasicMath/a.yaml": _doc("Bad-Name")}, "does not match"),
    ({"BasicMath/a.yaml": _doc("a", entry="arm_nope_q15")}, "arm_nope_q15 is not in the library's contract"),
    ({"BasicMath/a.yaml": _doc("a", entry="arm_offset_q15")}, "no generator claims arm_offset_q15"),
    ({"BasicMath/a.yaml": _doc("a", generator="other")}, "no generator 'other'"),
    ({"BasicMath/a.yaml": _doc("a"), "Other/b.yaml": _doc("a")}, "case a is also defined in"),
    ({"a.yaml": _doc("a")}, "must be <Family>/<stem>.yaml"),
    ({"BasicMath/a.yaml": _doc("a", entry="arm_none_q15")}, "has no output or in,out pointer"),
    ({"BasicMath/a.yaml": _doc("a", entry="arm_minmax_q15", expected_status="DSP_ARG")},
     "a case with several outputs checks success only"),
    ({"BasicMath/a.yaml": _doc("a", comparison={"tolerance": 2})}, "needs a comparison reason"),
    ({"BasicMath/a.yaml": _doc("a", comparison={"atol": 0.1})}, "apply to float outputs"),
    ({"BasicMath/a.yaml": _doc("a", entry="arm_add_f32", comparison={"atol": 0.1})}, "wider than the FP32 default"),
    ({"BasicMath/a.yaml": _doc("a", entry="arm_add_f32", comparison={"tolerance": 1, "reason": "x"})},
     "applies to integer outputs"),
    ({"BasicMath/a.yaml": _doc("a", expected_status="DSP_NOPE")}, "DSP_NOPE is not one of the profile's codes"),
    ({"BasicMath/a.yaml": "name: a\noperator: Add\n"}, "operator descriptors are ns-cmsis-nn's"),
    ({"BasicMath/a.yaml": _doc("b") + "---\nname: a\noperator: Add\n"}, "document 2 is not hct/descriptor/1"),
    ({"BasicMath/a.yaml": "a: [\n"}, "not valid YAML"),
    ({"BasicMath/a.yaml": "name: a\nname: b\n"}, "not valid YAML"),
])
def test_a_bad_descriptor_is_refused(monkeypatch, tmp_path, files, said) -> None:
    with pytest.raises(PackError, match=said):
        _cases(monkeypatch, tmp_path, files)


def test_every_problem_is_reported_together(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="2 problem") as caught:
        _cases(monkeypatch, tmp_path, {"A/a.yaml": _doc("a", entry="arm_nope"),
                                       "B/b.yaml": _doc("b", expected_status="DSP_NOPE")})
    assert "arm_nope" in str(caught.value) and "DSP_NOPE" in str(caught.value)


def test_a_tightened_float_bound_and_a_reasoned_integer_tolerance_are_kept(monkeypatch, tmp_path) -> None:
    cases, _ = _cases(monkeypatch, tmp_path, {"B/a.yaml": _doc("a", comparison={"tolerance": 1, "reason": "rounding"})
                                              + "---\n" + _doc("f", entry="arm_add_f32") + "comparison: {atol: 1.0e-7}\n"})
    by_name = {c["name"]: c for c in cases}
    assert by_name["a"]["resolved_comparison"] == {"mode": "tolerant_int", "tolerance": 1}
    assert by_name["f"]["resolved_comparison"]["atol"] == 1e-7


def test_another_library_cannot_use_hcts_operator_descriptors(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="operator descriptors are ns-cmsis-nn's"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": "name: a\noperator: Add\n"}, modules={})


def test_another_library_without_a_pack_has_no_tests(monkeypatch, tmp_path) -> None:
    profile = _library(tmp_path)
    profile.write_text(profile.read_text()[:profile.read_text().index("pack:")])
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    with pytest.raises(PackError, match="names no pack"):
        load_case_descriptors(load_all_descriptors)


# --- rendering -----------------------------------------------------------------------------------

def _render(monkeypatch, tmp_path, module: str = _BINARY, golden: str = "record", **doc_fields):
    from helia_core_tester.generation.test_ops import generate_test

    entry = doc_fields.pop("entry", "arm_add_q15")
    cases, _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("case_a", entry=entry, **doc_fields)},
                      modules={"basic": module})
    out = tmp_path / "out"
    kwargs = {"golden": "record", "kernel_numerics": "bounded"} if golden == "record" else {}
    generate_test(cases[0], str(out), seed=5, cpu="cortex-m55", **kwargs)
    case_dir = out / "BasicMath" / "case_a"
    return case_dir, (case_dir / "case_a_pack.c").read_text(), (case_dir / "includes" / "case_a_pack.h").read_text()


def test_a_case_renders_the_entry_call_from_the_contract(monkeypatch, tmp_path) -> None:
    case_dir, source, header = _render(monkeypatch, tmp_path, params={"n": 9})
    assert "arm_add_q15(" in source and "9u /* blockSize */" in source
    assert "EXACT_INT" in source and "case_a_expected_output" in source
    assert "static const q15_t case_a_pSrcA[]" in header
    assert "__builtin_types_compatible_p(__typeof__(arm_add_q15)" in source
    assert not (case_dir / "case_a.reference.json").exists()
    assert hk.classify_case(case_dir, "cortex-m55", "m0").status == hk.STATUS_BLOCKING
    assert (case_dir / "case_a.golden_placeholder").is_file()


def test_a_case_with_its_own_golden_needs_no_record(monkeypatch, tmp_path) -> None:
    case_dir, _, header = _render(monkeypatch, tmp_path, golden="hct_ref", params={"n": 9, "golden": True})
    assert "0, 4, 8, 12" in header
    assert not (case_dir / "case_a.golden_placeholder").exists()


def test_a_case_without_a_golden_needs_record_mode(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="--golden record"):
        _render(monkeypatch, tmp_path, golden="hct_ref")


def test_a_zero_length_case_keeps_one_element_and_poisons_it(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, params={"n": 0})
    assert "0u /* blockSize */" in source
    assert "true /* poisoned" in source or "must not be written" in source or "poison" in source


def _module(body: str) -> str:
    return ("import numpy as np\nfrom helia_core_tester.pack import CaseSpec\nHCT_PACK_API = '1.0'\n"
            f"def build(case):\n{body}\n"
            "def register(pack):\n    pack.generator('basic.binary', build, entries=['arm_*'])\n")


_A = "    a = np.zeros(4, dtype=np.int16)\n"


@pytest.mark.parametrize("body, said", [
    (_A + "    return CaseSpec(arrays={'pSrcA': a}, output='pDst', output_count=4, scalars={'blockSize': 4})",
     "must be exactly the input and in,out pointers"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a, 'x': a}, output='pDst', output_count=4, "
     "scalars={'blockSize': 4})", "must be exactly the input and in,out pointers"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a.astype(np.int32), 'pSrcB': a}, output='pDst', output_count=4, "
     "scalars={'blockSize': 4})", "gave int32"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, scalars={})",
     "must be exactly"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, "
     "scalars={'blockSize': -1})", "outside uint32_t"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, "
     "scalars={'blockSize': 4.0})", "takes an integer"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, "
     "scalars={'blockSize': True})", "takes an integer"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pSrcA', output_count=4, "
     "scalars={'blockSize': 4})", "must be exactly arm_add_q15's output pointers"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=-1, "
     "scalars={'blockSize': 4})", "not a non-negative integer"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, "
     "scalars={'blockSize': 4}, golden=np.zeros(3, dtype=np.int16))", "golden has 3 elements"),
    (_A + "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, "
     "scalars={'blockSize': 4}, golden=np.zeros(4, dtype=np.int32))", "golden is int32"),
    ("    raise ValueError('bad draw')", "generator basic.binary \\(basic\\) failed: ValueError: bad draw"),
    ("    return {'arrays': {}}", "returned dict, not a CaseSpec"),
])
def test_a_bad_case_spec_is_refused_before_anything_is_written(monkeypatch, tmp_path, body, said) -> None:
    with pytest.raises(PackError, match=said):
        _render(monkeypatch, tmp_path, module=_module(body))
    assert not (tmp_path / "out" / "BasicMath" / "case_a" / "case_a_pack.c").exists()


@pytest.mark.parametrize("value, said", [(float("nan"), "non-finite"), (1e40, "overflows"), ("x", "takes a number")])
def test_a_bad_float_scalar_is_refused(value, said) -> None:
    from helia_core_tester.generation.pack_case import scalar_literal
    from helia_core_tester.pack import Param

    with pytest.raises(PackError, match=said):
        scalar_literal(Param("alpha", "float32_t", "in", False, "float32_t"), value, "case")
    assert scalar_literal(Param("alpha", "float32_t", "in", False, "float32_t"), 0.5, "case") == "0.5f"
    assert scalar_literal(Param("o", "q15_t", "in", False, "q15_t"), -3, "case") == "-3"


# --- the drift check -----------------------------------------------------------------------------

_SOURCE = _BINARY + '''

def source(contracts):
    return {"BasicMath/add.yaml": [{"schema": "hct/descriptor/1", "name": f"add_{n}", "entry": "arm_add_q15",
                                    "params": {"n": n}} for n in (1, 8, 9)]}


def register(pack):
    pack.generator("basic.binary", binary, entries=["arm_add_q15"])
    pack.descriptor_source(source)
'''


def _cli(*args):
    from helia_core_tester.cli import app

    return CliRunner().invoke(app, ["pack", *args])


def test_check_finds_drift_and_sync_fixes_it(monkeypatch, tmp_path) -> None:
    profile = _library(tmp_path, modules={"basic": _SOURCE}, descriptors={"Old/stale.yaml": _doc("stale")})
    library = str(profile.parent)
    result = _cli("check", "--library", library)
    assert result.exit_code == pack_cli.EXIT_DRIFT
    assert "BasicMath/add.yaml: missing" in result.output and "Old/stale.yaml: not generated" in result.output
    result = _cli("sync", "--library", library)
    assert result.exit_code == 0, result.output
    assert not (profile.parent / "descriptors" / "Old" / "stale.yaml").exists()
    result = _cli("check", "--library", library)
    assert result.exit_code == 0 and "3 case(s) in 1 file(s)" in result.output
    added = profile.parent / "descriptors" / "BasicMath" / "add.yaml"
    added.write_text(added.read_text().replace("n: 9", "n: 10"))
    result = _cli("check", "--library", library)
    assert result.exit_code == pack_cli.EXIT_DRIFT and "BasicMath/add.yaml: changed" in result.output


def test_a_nondeterministic_source_is_refused(tmp_path) -> None:
    text = _SOURCE.replace('for n in (1, 8, 9)]}', 'for n in (1, 8, int(__import__("time").perf_counter_ns()))]}')
    profile = _library(tmp_path, modules={"basic": text})
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "deterministic" in result.output


@pytest.mark.parametrize("rel", ["add.yaml", "../x/add.yaml", "A/b/add.yaml", "A/add.json"])
def test_a_source_must_name_family_files(tmp_path, rel) -> None:
    text = _SOURCE.replace('"BasicMath/add.yaml"', repr(rel))
    profile = _library(tmp_path, modules={"basic": text})
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "<Family>/<stem>.yaml" in result.output


def test_check_reports_a_bad_descriptor(tmp_path) -> None:
    profile = _library(tmp_path, descriptors={"A/a.yaml": _doc("a", entry="arm_nope")})
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_DRIFT and "arm_nope is not in the library's contract" in result.output


def test_check_needs_a_pack(tmp_path) -> None:
    profile = _library(tmp_path)
    profile.write_text(profile.read_text()[:profile.read_text().index("pack:")])
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "must name pack" in result.output


# --- ns-cmsis-nn from a pack directory -----------------------------------------------------------

def test_an_nn_family_loads_from_a_pack_directory_as_it_does_built_in(monkeypatch, tmp_path) -> None:
    import shutil

    from helia_core_tester.core.discovery import find_descriptors_dir
    from helia_core_tester.generation.io.descriptors import load_all_descriptors
    from helia_core_tester.tests.test_host_reference import _fake_tree

    built_in = Path(find_descriptors_dir())
    family = "TileFunctions"
    tree = _fake_tree(tmp_path / "nn")
    pack_dir = tree / "Tests" / "hct"
    shutil.copytree(built_in / family, pack_dir / "descriptors" / family)
    (pack_dir / "hct-library.yaml").write_text(
        "schema: hct/library-profile/1\nlibrary: ns-cmsis-nn\nsource_root: ../..\n"
        "pack:\n  api: \"1.0\"\n  descriptors: descriptors\n")
    _use(monkeypatch, pack_dir / "hct-library.yaml")
    from_pack, pack = load_case_descriptors(load_all_descriptors)
    assert pack is not None and pack.registry.generators == {}
    expected = [d for d in load_all_descriptors(str(built_in)) if d["_source_family"] == family]
    assert from_pack and from_pack == expected


def test_template_contracts_follow_a_change_of_library(monkeypatch, tmp_path) -> None:
    from helia_core_tester.contract import render

    roots = []
    real = render.load_current_contracts

    def counting():
        roots.append(os.environ["CMSIS_NN_ROOT"])
        return real()

    monkeypatch.setattr(render, "load_current_contracts", counting)
    takes = render.contract_globals()["contract_takes"]
    first, second = _library(tmp_path / "a"), _library(tmp_path / "b")
    _use(monkeypatch, first)
    assert takes("arm_add_q15", "pSrcA") and takes("arm_add_q15", "pSrcB")
    _use(monkeypatch, second)
    assert takes("arm_add_q15", "pSrcA")
    _use(monkeypatch, first)
    assert takes("arm_add_q15", "pSrcA")
    assert [Path(r).name for r in roots] == ["a", "b"]


# --- review: check agrees with generation, and nothing leaks a raw exception ---------------------

_CLAIM_ALL = _BINARY.replace('"arm_max_q15"]', '"arm_max_q15", "arm_state_q15", "arm_mix_f32", "arm_sized_q15"]')


@pytest.mark.parametrize("entry, said", [
    ("arm_mix_f32", r"pSrc is const uint64_t \*, which pack cases do not support yet"),
    ("arm_sized_q15", "blockSize is size_t, which pack scalars do not support yet"),
])
def test_check_refuses_what_generation_cannot_call(monkeypatch, tmp_path, entry, said) -> None:
    with pytest.raises(PackError, match=said):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", entry=entry)}, modules={"basic": _CLAIM_ALL})


@pytest.mark.parametrize("comparison, said", [
    ({"atol": float("nan")}, "must be a finite number >= 0"),
    ({"rtol": float("inf")}, "must be a finite number >= 0"),
    ({"atol": -1.0e-9}, "must be a finite number >= 0|less than the minimum"),
])
def test_a_non_finite_or_negative_float_bound_is_refused(monkeypatch, tmp_path, comparison, said) -> None:
    text = _doc("a", entry="arm_add_f32").replace("schema:", "comparison: " + json.dumps(comparison) + "\nschema:")
    text = text.replace("NaN", ".nan").replace("Infinity", ".inf").replace("-1e-09", "-1.0e-9")
    with pytest.raises(PackError, match=said):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": text})


@pytest.mark.parametrize("files, said", [
    ({"BasicMath/a.yaml": 'schema: hct/descriptor/1\nname: "a\\n"\nentry: arm_add_q15\n'}, "must match|does not match"),
    ({"BasicMath/a.yaml": 'schema: hct/descriptor/1\nname: a\nentry: "arm_add_q15\\n"\n'}, "must match|does not match"),
    ({"BasicMath/a.yml": _doc("a")}, "not .yml"),
    ({"BasicMath/a.yaml": "[" * 5000 + "]" * 5000}, "nested too deeply|not valid YAML|is not hct/descriptor/1"),
])
def test_odd_descriptor_files_are_refused(monkeypatch, tmp_path, files, said) -> None:
    with pytest.raises(PackError, match=said):
        _cases(monkeypatch, tmp_path, files)


def test_a_deeply_nested_file_is_a_pack_error(tmp_path, monkeypatch) -> None:
    from helia_core_tester.pack import descriptors as descriptors_mod

    path = tmp_path / "deep.yaml"
    path.write_text("a: 1\n")

    def deep(*_args, **_kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(descriptors_mod.yaml, "load_all", deep)
    with pytest.raises(PackError, match="nested too deeply"):
        descriptors_mod._read_documents(path)


def test_the_digest_covers_the_contract_and_data_files(tmp_path) -> None:
    profile = load_profile(_library(tmp_path))
    digest = lambda: pack_loader.files_digest(pack_loader.load_pack(profile))  # noqa: E731
    first = digest()
    contract = tmp_path / "Testing" / "hct" / "kernel_contracts.json"
    contract.write_text(contract.read_text().replace('"pSrcB"', '"pSrcC"'))
    second = digest()
    (tmp_path / "Testing" / "hct" / "table.csv").write_text("1,2\n")
    assert len({first, second, digest()}) == 3


def test_loading_a_pack_writes_no_bytecode(tmp_path) -> None:
    helper = "HCT_PACK_API = '1.0'\nfrom . import rules\n\n\ndef register(pack):\n    pass\n"
    profile = load_profile(_library(tmp_path, modules={"basic": helper}))
    (tmp_path / "Testing" / "hct" / "rules.py").write_text("X = 1\n")
    pack_loader.load_pack(profile)
    assert not list((tmp_path / "Testing" / "hct").rglob("__pycache__"))


@pytest.mark.parametrize("text, said", [
    ("raise SystemExit(3)\n", "import failed: SystemExit"),
    ("HCT_PACK_API = '1.0'\n\n\ndef register(pack):\n    raise SystemExit(4)\n", "register\\(\\) failed: SystemExit"),
])
def test_a_module_that_exits_is_a_pack_error(tmp_path, text, said) -> None:
    profile = load_profile(_library(tmp_path, modules={"basic": text}))
    with pytest.raises(PackError, match=said):
        pack_loader.load_pack(profile)


def test_a_huge_integer_float_scalar_is_refused() -> None:
    from helia_core_tester.generation.pack_case import scalar_literal
    from helia_core_tester.pack import Param

    with pytest.raises(PackError, match="overflows float32_t"):
        scalar_literal(Param("alpha", "float32_t", "in", False, "float32_t"), 10 ** 400, "case")


@pytest.mark.parametrize("key", ["entry_sizer", "autovectorize_declines"])
def test_a_case_the_manifest_gives_scratch_or_declines_is_refused(monkeypatch, tmp_path, key) -> None:
    from helia_core_tester.generation.pack_case import PackCaseGenerator

    cases, _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("case_a")})
    desc = {**cases[0], key: "arm_add_q15_get_buffer_size" if key == "entry_sizer" else True}
    with pytest.raises(PackError, match=f"gives arm_add_q15 {key}, which pack cases do not support yet"):
        PackCaseGenerator(desc).generate_c_files(tmp_path / "out")


@pytest.mark.parametrize("produced, said", [
    ('{"BasicMath/add.yaml": [{"schema": "hct/descriptor/1", "name": "a", "entry": "arm_add_q15", '
     '"params": {"n": __import__("numpy").int64(3)}}]}', "YAML cannot write"),
    ('{"BasicMath/add.yaml": {"schema": "hct/descriptor/1"}}', "must map to a list of descriptor mappings"),
])
def test_a_source_with_values_yaml_cannot_write_is_refused(tmp_path, produced, said) -> None:
    text = _BINARY + f"\n\ndef source(contracts):\n    return {produced}\n\n\n" \
        "def register(pack):\n    pack.generator('basic.binary', binary, entries=['arm_add_q15'])\n" \
        "    pack.descriptor_source(source)\n"
    profile = _library(tmp_path, modules={"basic": text})
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and said in result.output, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_check_reports_an_unreadable_committed_descriptor(tmp_path) -> None:
    profile = _library(tmp_path)
    bad = profile.parent / "descriptors" / "A" / "a.yaml"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"name: \xff\n")
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "not UTF-8 text" in result.output
    assert isinstance(result.exception, SystemExit)


def test_check_reports_a_broken_contract(tmp_path) -> None:
    profile = _library(tmp_path)
    (profile.parent / "kernel_contracts.json").write_text("{not json")
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "kernel_contracts.json" in result.output, result.output
    assert isinstance(result.exception, SystemExit)


def test_check_accepts_an_nn_pack_of_operator_descriptors(monkeypatch, tmp_path) -> None:
    import shutil

    from helia_core_tester.core.discovery import find_descriptors_dir
    from helia_core_tester.tests.test_host_reference import _fake_tree

    tree = _fake_tree(tmp_path / "nn")
    pack_dir = tree / "Tests" / "hct"
    shutil.copytree(Path(find_descriptors_dir()) / "TileFunctions", pack_dir / "descriptors" / "TileFunctions")
    (pack_dir / "hct-library.yaml").write_text(
        "schema: hct/library-profile/1\nlibrary: ns-cmsis-nn\nsource_root: ../..\n"
        "pack:\n  api: \"1.0\"\n  descriptors: descriptors\n")
    result = _cli("check", "--library", str(pack_dir))
    assert result.exit_code == 0, result.output


# --- FVP reporting -------------------------------------------------------------------------------

def test_the_fvp_report_counts_a_pack_librarys_cases(monkeypatch, tmp_path) -> None:
    from helia_core_tester.fvp.reporting import descriptor_tracker
    from helia_core_tester.reporting.models import TestStatus

    profile = _library(tmp_path / "lib", descriptors={"BasicMath/add.yaml": _doc("add_q15", params={"n": 9})})
    _use(monkeypatch, profile)
    tracker = descriptor_tracker()
    cases = tracker.load_all_descriptors()
    assert set(cases) == {"add_q15"}
    assert tracker.get_descriptor_path("add_q15") == profile.parent / "descriptors" / "BasicMath" / "add.yaml"
    build, generated = tmp_path / "build", tmp_path / "gen"
    assert tracker.elf_path_for("add_q15", build) == build / "tests" / "BasicMath" / "add_q15.elf"
    includes = generated / "BasicMath" / "add_q15" / "includes"
    includes.mkdir(parents=True)
    assert tracker.determine_descriptor_status("add_q15", None, build, generated)[0] == TestStatus.GENERATION_FAILED
    (includes / "add_q15_pack.h").write_text("")
    assert tracker.determine_descriptor_status("add_q15", None, build, generated)[0] == TestStatus.BUILD_FAILED


def test_the_fvp_report_of_hcts_own_library_is_unchanged(monkeypatch) -> None:
    from helia_core_tester.core.discovery import find_descriptors_dir
    from helia_core_tester.fvp.reporting import descriptor_tracker

    tracker = descriptor_tracker()
    assert tracker.descriptors_dir == find_descriptors_dir()
    assert tracker._loader is not None and len(tracker.load_all_descriptors()) > 0


def test_the_fvp_report_refuses_a_broken_pack_rather_than_counting_nothing(monkeypatch, tmp_path) -> None:
    from helia_core_tester.fvp.reporting import descriptor_tracker

    profile = _library(tmp_path, descriptors={"BasicMath/add.yaml": _doc("add_q15", entry="arm_nope_q15")})
    _use(monkeypatch, profile)
    with pytest.raises(PackError, match="arm_nope_q15 is not in the library's contract"):
        descriptor_tracker().load_all_descriptors()


def test_the_fvp_report_of_an_nn_pack_reads_the_packs_descriptors(monkeypatch, tmp_path) -> None:
    import shutil

    from helia_core_tester.core.discovery import find_descriptors_dir
    from helia_core_tester.fvp.reporting import descriptor_tracker
    from helia_core_tester.tests.test_host_reference import _fake_tree

    family = "TileFunctions"
    pack_dir = _fake_tree(tmp_path / "nn") / "Tests" / "hct"
    shutil.copytree(Path(find_descriptors_dir()) / family, pack_dir / "descriptors" / family)
    (pack_dir / "hct-library.yaml").write_text(
        "schema: hct/library-profile/1\nlibrary: ns-cmsis-nn\nsource_root: ../..\n"
        "pack:\n  api: \"1.0\"\n  descriptors: descriptors\n")
    _use(monkeypatch, pack_dir / "hct-library.yaml")
    tracker = descriptor_tracker()
    cases = tracker.load_all_descriptors()
    assert tracker.descriptors_dir == pack_dir / "descriptors"
    assert cases and {c["_source_family"] for c in cases.values()} == {family}
    name = next(iter(cases))
    assert tracker.get_descriptor_path(name).is_relative_to(pack_dir / "descriptors" / family)


# --- review 2: per-input types, signatures, exits, file names, sync, and one module instance -----

_GATHER = _module(
    "    a = np.arange(4, dtype=np.int16)\n    i = np.arange(4, dtype=np.int32)\n"
    "    return CaseSpec(arrays={'pSrc': a, 'pIndex': i}, output='pDst', output_count=4, scalars={'blockSize': 4})")


def test_each_input_is_passed_as_its_own_type(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_GATHER, entry="arm_gather_q15")
    assert "const q15_t* __restrict arg_pSrc" in source
    assert "const int32_t* __restrict arg_pIndex" in source
    assert "static const int32_t case_a_pIndex[]" in header


def test_a_pointer_to_pointers_is_refused(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="a pointer to pointers"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", entry="arm_rows_q15")},
               modules={"basic": _module("    return None")})


def test_an_array_parameter_is_refused(monkeypatch, tmp_path) -> None:
    profile = _library(tmp_path, descriptors={"BasicMath/a.yaml": _doc("a", entry="arm_offset_q15")},
                       modules={"basic": _module("    return None")})
    contract = profile.parent / "kernel_contracts.json"
    data = json.loads(contract.read_text())
    record = next(r for r in data["functions"] if r["name"] == "arm_offset_q15")
    record["params"][1]["extent"] = "[4]"
    contract.write_text(json.dumps(data))
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    with pytest.raises(PackError, match=r"offset is an array parameter \(q15_t\[4\]\)"):
        load_case_descriptors(load_all_descriptors)


def test_a_generator_that_exits_is_a_pack_error(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="generator basic.binary \\(basic\\) failed: SystemExit"):
        _render(monkeypatch, tmp_path, module=_module("    raise SystemExit(0)"))


def test_a_source_that_exits_does_not_pass_check(tmp_path) -> None:
    text = _SOURCE.replace("def source(contracts):\n", "def source(contracts):\n    raise SystemExit(0)\n")
    profile = _library(tmp_path, modules={"basic": text})
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "descriptor_source failed: SystemExit" in result.output


@pytest.mark.parametrize("rel", ["./BasicMath/add.yaml", "BasicMath//add.yaml"])
def test_a_source_must_spell_its_file_names_plainly(tmp_path, rel) -> None:
    text = _SOURCE.replace('"BasicMath/add.yaml"', repr(rel))
    profile = _library(tmp_path, modules={"basic": text})
    result = _cli("check", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "must be written as 'BasicMath/add.yaml'" in result.output


@pytest.mark.parametrize("link", ["family", "file"])
def test_sync_does_not_write_through_a_symlink(tmp_path, link) -> None:
    profile = _library(tmp_path / "lib", modules={"basic": _SOURCE})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "add.yaml").write_text("keep\n")
    family = profile.parent / "descriptors" / "BasicMath"
    if link == "family":
        family.symlink_to(outside, target_is_directory=True)
    else:
        family.mkdir()
        (family / "add.yaml").symlink_to(outside / "add.yaml")
    result = _cli("sync", "--library", str(profile.parent))
    assert result.exit_code == pack_cli.EXIT_UNAVAILABLE and "is a symlink" in result.output
    assert (outside / "add.yaml").read_text() == "keep\n"


def test_check_refuses_a_status_a_void_entry_cannot_return(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="returns void, so expected_status DSP_ARG can never be observed"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", expected_status="DSP_ARG")})


def test_check_refuses_an_unknown_capability(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="unknown required capabilities \\['mve_fp64'\\]"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", required_capabilities=["mve_fp64"])})


def test_check_refuses_a_decline_the_manifest_gives(monkeypatch, tmp_path) -> None:
    from helia_core_tester.generation import entry as entry_mod

    monkeypatch.setattr(entry_mod, "apply_entry_manifest", lambda desc, contracts=None: {**desc, "autovectorize_declines": True})
    with pytest.raises(PackError, match="manifest gives arm_add_q15 autovectorize_declines"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a")})


def test_a_module_another_module_imported_is_not_run_twice(tmp_path) -> None:
    log = tmp_path / "imports.log"
    second = (f"open({str(log)!r}, 'a').write('second\\n')\nHCT_PACK_API = '1.0'\n"
              "def register(pack):\n    pack.generator('g2', len, entries=['arm_mult_*'])\n")
    first = ("from . import second\nHCT_PACK_API = '1.0'\n"
             "def register(pack):\n    pack.generator('g1', len, entries=['arm_add_*'])\n")
    pack = _load(tmp_path, {"first": first, "second": second})
    assert log.read_text() == "second\n"
    assert set(pack.registry.generators) == {"g1", "g2"}


def test_a_helper_runs_from_its_source_even_beside_stale_bytecode(monkeypatch, tmp_path) -> None:
    import importlib.util
    import py_compile

    profile = _library(tmp_path, modules={"basic": _module(
        "    from . import helper\n    a = np.full(4, helper.VALUE, dtype=np.int16)\n"
        "    return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, scalars={'blockSize': 4})")})
    helper = profile.parent / "helper.py"
    helper.write_text("VALUE = 1\n")
    stamp = helper.stat().st_mtime_ns
    py_compile.compile(str(helper), cfile=importlib.util.cache_from_source(str(helper)), doraise=True)
    helper.write_text("VALUE = 2\n")
    os.utime(helper, ns=(stamp, stamp))
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors
    from helia_core_tester.generation.test_ops import generate_test

    (profile.parent / "descriptors" / "BasicMath").mkdir(parents=True, exist_ok=True)
    (profile.parent / "descriptors" / "BasicMath" / "a.yaml").write_text(_doc("case_a"))
    cases, _ = load_case_descriptors(load_all_descriptors)
    generate_test(cases[0], str(tmp_path / "out"), seed=5, cpu="cortex-m55", golden="record", kernel_numerics="bounded")
    header = (tmp_path / "out" / "BasicMath" / "case_a" / "includes" / "case_a_pack.h").read_text()
    assert "2, 2, 2, 2" in header


def test_an_entry_returning_a_pointer_is_refused(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match=r"arm_ptr_f32 returns float32_t \*; a pack case calls only entries that "
                                        "return void, the profile's status type dsp_status, or a value"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_ptr_f32")}, modules={"basic": _RET})


def test_an_entry_returning_the_status_type_is_accepted(monkeypatch, tmp_path) -> None:
    cases, _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_ret_q15", expected_status="DSP_ARG")})
    assert [case["entry"] for case in cases] == ["arm_ret_q15"]


def test_a_float16_operand_after_the_first_input_counts(monkeypatch, tmp_path) -> None:
    from helia_core_tester.generation import test_ops

    (case,), _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_mix16_f32")})
    dtypes = case["resolved_tensor_dtypes"]
    assert (dtypes["input"], dtypes["output"], dtypes["param:pSrcB"]) == ("FP32", "FP32", "FP16")
    assert "fp16_execution" in test_ops._required_capabilities(case)
    assert not test_ops.should_run_test(case, {"suite": "float", "float_precision": "f32"})
    assert test_ops.should_run_test(case, {"suite": "float", "float_precision": "f16"})


def test_contracts_for_another_library_are_refused(monkeypatch, tmp_path) -> None:
    from helia_core_tester.contract.render import load_current_contracts

    _use(monkeypatch, _library(tmp_path, contract_library="heliadsp"))
    with pytest.raises(contract_ir.ContractError, match="is for library 'heliadsp', but .* is for 'cmsis-dsp'"):
        load_current_contracts()


# --- element types: float64, q63, uint8 and uint32 ------------------------------------------------

_WIDE = _module(
    "    entry = case.entry\n"
    "    if entry == 'arm_add_f64':\n"
    "        a = np.array([0.1, 1.0 / 3.0, -2.5e-300, 1.0e300], dtype=np.float64)\n"
    "        return CaseSpec(arrays={'pSrcA': a, 'pSrcB': a}, output='pDst', output_count=4, scalars={'blockSize': 4},\n"
    "                        golden=a + a)\n"
    "    if entry == 'arm_power_q31':\n"
    "        a = np.array([-2**31, 2**31 - 1], dtype=np.int32)\n"
    "        return CaseSpec(arrays={'pSrc': a}, output='pResult', output_count=2, scalars={'blockSize': 2},\n"
    "                        golden=np.array([-2**63, 2**63 - 1], dtype=np.int64))\n"
    "    if entry == 'arm_select_u8':\n"
    "        a = np.array([0, 255], dtype=np.uint8)\n"
    "        m = np.array([0, 2**32 - 1], dtype=np.uint32)\n"
    "        return CaseSpec(arrays={'pSrc': a, 'pMask': m}, output='pDst', output_count=2,\n"
    "                        scalars={'fill': 2**32 - 1, 'blockSize': 2}, golden=a)\n"
    "    a = np.array([-2**63, 2**63 - 1], dtype=np.int64)\n"
    "    return CaseSpec(arrays={'pSrc': a}, output='pDst', output_count=2,\n"
    "                    scalars={'bias': -2**63, 'scale': 0.1, 'blockSize': 2}, golden=a)")


def test_a_float64_case_keeps_every_digit_and_a_double_tolerance(monkeypatch, tmp_path) -> None:
    (case,), _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_add_f64")}, modules={"basic": _WIDE})
    assert case["suite"] == "float" and case["resolved_tensor_dtypes"]["output"] == "FP64"
    assert case["resolved_comparison"] == {"mode": "float", "atol": 1.0e-7, "rtol": 1.0e-7}
    _, source, header = _render(monkeypatch, tmp_path / "r", module=_WIDE, golden="hct_ref", entry="arm_add_f64")
    assert "static const float64_t case_a_pSrcA[]" in header
    assert "0.1, 0.3333333333333333, -2.5e-300, 1e+300" in header
    assert "HELIA_VALIDATE_OUTPUTS(\n        FLOAT," in source
    assert "1e-07,\n" in source and "1e-07f" not in source


def test_a_float64_case_runs_in_the_float32_leg(monkeypatch, tmp_path) -> None:
    from helia_core_tester.generation import test_ops

    (case,), _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_add_f64")}, modules={"basic": _WIDE})
    assert test_ops.should_run_test(case, {"suite": "float", "float_precision": "f32"})
    assert not test_ops.should_run_test(case, {"suite": "float", "float_precision": "f16"})
    assert not test_ops.should_run_test(case, {"suite": "int"})


def test_a_float64_tolerance_may_only_be_tightened(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="wider than the FP64 default"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_add_f64", comparison={"atol": 0.5})},
               modules={"basic": _WIDE})


def test_a_q63_output_writes_both_extremes_as_valid_c(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_WIDE, golden="hct_ref", entry="arm_power_q31")
    assert "static const q63_t case_a_expected_output[]" in header
    assert "(-9223372036854775807LL - 1), 9223372036854775807" in header
    assert "EXACT_INT" in source


def test_uint8_and_uint32_operands_keep_their_types(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_WIDE, golden="hct_ref", entry="arm_select_u8")
    assert "static const uint8_t case_a_pSrc[]" in header and "static const uint32_t case_a_pMask[]" in header
    assert "0, 4294967295" in header and "4294967295u, /* fill */" in source
    assert "const uint32_t* __restrict arg_pMask" in source


def test_q63_and_float64_scalars(monkeypatch, tmp_path) -> None:
    _, source, _ = _render(monkeypatch, tmp_path, module=_WIDE, golden="hct_ref", entry="arm_shift_q63")
    assert "(-9223372036854775807LL - 1), /* bias */" in source and "0.1, /* scale */" in source


@pytest.mark.parametrize("element, value, said", [
    ("q63_t", 2**63, "outside q63_t"), ("q63_t", -2**63 - 1, "outside q63_t"), ("uint32_t", -1, "outside uint32_t"),
    ("uint8_t", 256, "outside uint8_t"), ("float64_t", float("inf"), "non-finite"), ("float64_t", 10**400, "overflows"),
    ("float64_t", "0.1", "takes a number"), ("q63_t", 1.0, "takes an integer"),
])
def test_a_wide_scalar_out_of_range_is_refused(element, value, said) -> None:
    from helia_core_tester.generation.pack_case import scalar_literal
    from helia_core_tester.pack import Param

    with pytest.raises(PackError, match=said):
        scalar_literal(Param("x", element, "in", False, element), value, "case")


@pytest.mark.parametrize("value, dtype, literal", [
    (-2**63, np.int64, "(-9223372036854775807LL - 1)"), (2**63 - 1, np.int64, "9223372036854775807"),
    (2**64 - 1, np.uint64, "18446744073709551615ULL"), (-2**31, np.int32, "-2147483648"), (7, np.int16, "7"),
    (1.0, np.float64, "1.0"), (5e-324, np.float64, "5e-324"), (float("nan"), np.float64, "NAN"),
    (float("-inf"), np.float64, "-INFINITY"), (0.1, np.float32, "0.1f"),
])
def test_wide_literals(value, dtype, literal) -> None:
    from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

    assert TemplateContextBuilder.format_scalar_as_c_literal(value, dtype) == literal


def test_wide_literals_compile_and_round_trip(tmp_path) -> None:
    import shutil
    import subprocess

    from helia_core_tester.generation.utils.template_context import TemplateContextBuilder as B

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no host C compiler")
    doubles = [0.1, 1.0 / 3.0, 5e-324, -1.7976931348623157e308, 2.0**-1022]
    ints = [-2**63, 2**63 - 1, 0, -1]
    source = tmp_path / "w.c"
    source.write_text(
        "#include <stdio.h>\n#include <stdint.h>\n"
        f"static const double d[] = {{{', '.join(B.format_scalar_as_c_literal(v, np.float64) for v in doubles)}}};\n"
        f"static const int64_t q[] = {{{', '.join(B.format_scalar_as_c_literal(v, np.int64) for v in ints)}}};\n"
        f"static const uint64_t u = {B.format_scalar_as_c_literal(2**64 - 1, np.uint64)};\n"
        "int main(void) {\n"
        "    for (int i = 0; i < 5; ++i) printf(\"%a\\n\", d[i]);\n"
        "    for (int i = 0; i < 4; ++i) printf(\"%lld\\n\", (long long)q[i]);\n"
        "    printf(\"%llu\\n\", (unsigned long long)u);\n    return 0;\n}\n")
    binary = tmp_path / "w"
    subprocess.run([cc, "-std=c99", "-Wall", "-Wextra", "-pedantic", "-Werror", str(source), "-o", str(binary)],
                   check=True, capture_output=True, text=True)
    lines = subprocess.run([str(binary)], check=True, capture_output=True, text=True).stdout.split()
    assert [float.fromhex(line) for line in lines[:5]] == doubles
    assert [int(line) for line in lines[5:9]] == ints and int(lines[9]) == 2**64 - 1


@pytest.mark.parametrize("values, dtype", [
    ([-2**63, 2**63 - 1, 0], "int64"), ([0, 2**64 - 1], "uint64"), ([0, 2**32 - 1], "uint32"),
    ([0.1, 1.0 / 3.0, 5e-324, -1.0e300], "float64"),
])
def test_a_recorded_wide_golden_round_trips_through_its_literal(values, dtype) -> None:
    from helia_core_tester.record import freeze

    array = np.array(values, dtype=dtype)
    body = freeze.format_values(array, dtype)
    parsed = np.array([freeze.parse_literal(t, dtype) for t in freeze._split_values(body)], dtype=dtype)
    assert freeze._round_trips(parsed, array)


# --- several outputs -----------------------------------------------------------------------------

_MAX = _module(
    "    is_float = case.param('pSrc').element == 'float32_t'\n"
    "    dtype = np.float32 if is_float else np.int16\n"
    "    a = np.array([3, -7, 11, 2], dtype=dtype)\n"
    "    form = case.values.get('form', 'outputs')\n"
    "    if form == 'both':\n"
    "        return CaseSpec(arrays={'pSrc': a}, output='pResult', output_count=1, outputs={'pResult': 1},\n"
    "                        scalars={'blockSize': 4})\n"
    "    if form == 'neither':\n"
    "        return CaseSpec(arrays={'pSrc': a}, scalars={'blockSize': 4})\n"
    "    if form == 'one':\n"
    "        return CaseSpec(arrays={'pSrc': a}, outputs={'pResult': 1}, scalars={'blockSize': 4})\n"
    "    if form == 'goldens_alone':\n"
    "        return CaseSpec(arrays={'pSrc': a}, output='pResult', output_count=1, scalars={'blockSize': 4},\n"
    "                        goldens={'pResult': a[2:3]})\n"
    "    goldens = None\n"
    "    if form == 'golden':\n"
    "        goldens = {'pResult': a[2:3], 'pIndex': np.array([2], dtype=np.uint32)}\n"
    "    if form == 'partial':\n"
    "        goldens = {'pResult': a[2:3]}\n"
    "    return CaseSpec(arrays={'pSrc': a}, outputs={'pResult': 1, 'pIndex': 1}, scalars={'blockSize': 4},\n"
    "                    goldens=goldens)")


def test_several_outputs_render_one_slot_each_with_its_own_type(monkeypatch, tmp_path) -> None:
    case_dir, source, header = _render(monkeypatch, tmp_path, module=_MAX, golden="hct_ref", entry="arm_max_q15",
                                       params={"form": "golden"})
    assert "static const q15_t case_a_pResult_expected_output[]" in header
    assert "static const uint32_t case_a_pIndex_expected_output[]" in header
    assert "case_a_pResult_output, /* pResult */" in source and "case_a_pIndex_output /* pIndex */" in source
    assert source.count("HELIA_VALIDATE_OUTPUTS(\n        EXACT_INT,") == 2
    assert "q15_t body[CASE_A_PRESULT_OUTPUT_SIZE];" in source and "uint32_t body[CASE_A_PINDEX_OUTPUT_SIZE];" in source
    assert "__builtin_types_compatible_p(__typeof__(arm_max_q15)" in source
    assert not (case_dir / "case_a.golden_placeholder").exists()


def test_a_float_result_and_an_index_compare_each_by_its_type(monkeypatch, tmp_path) -> None:
    (case,), _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_max_f32")}, modules={"basic": _MAX})
    assert case["suite"] == "float" and case["resolved_tensor_dtypes"]["output"] == "FP32"
    _, source, header = _render(monkeypatch, tmp_path / "r", module=_MAX, golden="hct_ref", entry="arm_max_f32",
                                params={"form": "golden"})
    float_check = source.index("HELIA_VALIDATE_OUTPUTS(\n        FLOAT,\n        case_a_pResult_output")
    int_check = source.index("HELIA_VALIDATE_OUTPUTS(\n        EXACT_INT,\n        case_a_pIndex_output")
    assert "1e-05f" in source[float_check:int_check]
    assert "static const float32_t case_a_pResult_expected_output[]" in header


def test_several_outputs_without_an_input_array_render(monkeypatch, tmp_path) -> None:
    module = _module(
        "    return CaseSpec(arrays={}, outputs={'pLow': 2, 'pHigh': 2}, scalars={'blockSize': 2},\n"
        "                    goldens={'pLow': np.array([1, 2], np.int16), 'pHigh': np.array([3, 4], np.int16)})")
    _, source, header = _render(monkeypatch, tmp_path, module=module, golden="hct_ref", entry="arm_fill_q15")
    assert "static const q15_t case_a_pLow_expected_output[]" in header
    assert source.count("HELIA_VALIDATE_OUTPUTS(\n        EXACT_INT,") == 2


def test_several_recorded_outputs_start_as_placeholders(monkeypatch, tmp_path) -> None:
    case_dir, _, header = _render(monkeypatch, tmp_path, module=_MAX, entry="arm_max_q15")
    assert (case_dir / "case_a.golden_placeholder").is_file()
    assert "case_a_pIndex_expected_output[] = {\n    0\n}" in header


@pytest.mark.parametrize("form, said", [
    ("one", r"outputs \['pResult'\] must be exactly arm_max_q15's output pointers"),
    ("both", "outputs or output/output_count/golden, not both"),
    ("neither", "names its output and output_count, or gives outputs"),
    ("partial", "goldens must give every output"),
    ("goldens_alone", "goldens go with outputs"),
])
def test_a_bad_several_output_spec_is_refused(monkeypatch, tmp_path, form, said) -> None:
    with pytest.raises(PackError, match=said):
        _render(monkeypatch, tmp_path, module=_MAX, golden="hct_ref", entry="arm_max_q15", params={"form": form})
    assert not (tmp_path / "out" / "BasicMath" / "case_a" / "case_a_pack.c").exists()


@pytest.mark.parametrize("slot, said", [
    (dict(mode="EXACT"), "validation mode 'EXACT'"),
    (dict(mode="FLOAT", atol=1e-5), "needs its atol and rtol"),
    (dict(mode="TOLERANT_INT"), "needs its tolerance"),
])
def test_an_output_slot_with_a_bad_comparison_is_refused(slot, said) -> None:
    from helia_core_tester.generation.harness import ArgumentPool, HarnessError, OutputSlot

    pool = ArgumentPool(name="c", values={}, outputs=(OutputSlot("c_x", 1, **slot),), benchmark=False,
                        scratch_buffer=False, inputs=())
    with pytest.raises(HarnessError, match=said):
        pool.validate()


# --- returned values -----------------------------------------------------------------------------

_RET = _module(
    "    entry, form = case.entry, case.values.get('form', 'ok')\n"
    "    if entry == 'arm_sin_f32':\n"
    "        return CaseSpec(arrays={}, output='return', output_count=2 if form == 'two' else 1,\n"
    "                        scalars={'x': 0.5}, golden=None if form == 'record' else np.array([0.4794255], dtype=np.float32))\n"
    "    if entry == 'arm_entropy_f64':\n"
    "        a = np.array([0.25, 0.75], dtype=np.float64)\n"
    "        return CaseSpec(arrays={'pSrcA': a}, output='return', output_count=1, scalars={'blockSize': 2},\n"
    "                        golden=np.array([0.5623351446188083], dtype=np.float64))\n"
    "    a = np.arange(3, dtype=np.float32)\n"
    "    return CaseSpec(arrays={'pSrcA': a}, outputs={'pDst': 3, 'return': 1}, scalars={'blockSize': 3},\n"
    "                    goldens={'pDst': a, 'return': np.array([3.0], dtype=np.float32)})")


def test_a_returned_value_is_stored_and_compared_as_an_output(monkeypatch, tmp_path) -> None:
    (case,), _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_ret_f32")}, modules={"basic": _RET})
    assert case["resolved_tensor_dtypes"]["param:return"] == "FP32"
    _, source, header = _render(monkeypatch, tmp_path / "r", module=_RET, golden="hct_ref", entry="arm_ret_f32")
    assert "case_a_return_output[0] = arm_ret_f32(" in source
    assert "case_a_pDst_output, /* pDst */" in source
    assert "static const float32_t case_a_return_expected_output[]" in header
    assert "HELIA_VALIDATE_OUTPUTS(\n        FLOAT,\n        case_a_return_output" in source


def test_an_entry_of_scalars_alone_runs_with_no_arrays(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_RET, golden="hct_ref", entry="arm_sin_f32")
    assert "int32_t case_a_run(\n    void\n)" in source
    assert "case_a_return_output[0] = arm_sin_f32(\n        0.5f /* x */" in source
    assert "0.47942549f" in header


def test_a_float64_returned_value_compares_as_a_double(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_RET, golden="hct_ref", entry="arm_entropy_f64")
    assert "static const float64_t case_a_return_expected_output[]" in header and "0.5623351446188083" in header
    check = source[source.index("HELIA_VALIDATE_OUTPUTS(\n        FLOAT,\n        case_a_return_output"):]
    assert "1e-07,\n" in check[:400] and "1e-07f" not in check[:400]


def test_a_recorded_returned_value_starts_as_a_placeholder(monkeypatch, tmp_path) -> None:
    case_dir, _, _ = _render(monkeypatch, tmp_path, module=_RET, entry="arm_sin_f32", params={"form": "record"})
    assert (case_dir / "case_a.golden_placeholder").is_file()


def test_a_returned_value_is_one_element(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="returns one float32_t, so output_count of return is 1, not 2"):
        _render(monkeypatch, tmp_path, module=_RET, golden="hct_ref", entry="arm_sin_f32", params={"form": "two"})


def test_a_value_return_cannot_carry_an_expected_status(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="arm_sin_f32 returns float32_t, so expected_status DSP_ARG can never be observed"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_sin_f32", expected_status="DSP_ARG")},
               modules={"basic": _RET})


@pytest.mark.parametrize("fields, said", [
    (dict(benchmark=True), "returned value is stored by the one kernel call"),
    (dict(calls=({},)), "returned value is stored by the one kernel call"),
    (dict(post_call="x = 1;"), "returned value is stored by the one kernel call"),
])
def test_a_returned_value_has_one_plain_call(fields, said) -> None:
    from helia_core_tester.generation.harness import ArgumentPool, HarnessError, OutputSlot

    base = dict(benchmark=False, scratch_buffer=False, inputs=(), outputs=(OutputSlot("c_return", 1),),
                return_into="c_return_output[0]")
    base.update(fields)
    with pytest.raises(HarnessError, match=said):
        ArgumentPool(name="c", values={}, **base).validate()


# --- in,out pointers -----------------------------------------------------------------------------

_STATE = _module(
    "    form = case.values.get('form', 'state')\n"
    "    a = np.arange(4, dtype=np.int16)\n"
    "    state = np.array([5, 6, 7], dtype=np.int16)\n"
    "    if case.entry == 'arm_circ_q15':\n"
    "        return CaseSpec(arrays={'pSrc': a, 'pBuf': np.zeros(8, dtype=np.int16), 'pOffset': np.array([3], dtype=np.uint16)},\n"
    "                        outputs={'pBuf': 8, 'pOffset': 1}, scalars={'blockSize': 4})\n"
    "    if form == 'empty':\n"
    "        state = np.zeros(0, dtype=np.int16)\n"
    "    arrays = {'pSrc': a} if form == 'missing' else {'pSrc': a, 'pState': state}\n"
    "    outputs = {'pDst': 4}\n"
    "    if form in ('compared', 'short'):\n"
    "        outputs['pState'] = 3 if form == 'compared' else 2\n"
    "    if form == 'input':\n"
    "        outputs['pSrc'] = 4\n"
    "    return CaseSpec(arrays=arrays, outputs=outputs, scalars={'blockSize': 4})")


def test_an_in_out_pointer_starts_from_its_contents_and_is_guarded(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_STATE, entry="arm_state_q15")
    assert "static const q15_t case_a_pState[] = {\n    5, 6, 7\n}" in header
    assert "q15_t body[3];" in source and "case_a_pState_buffer" in source
    assert "memcpy(case_a_pState_buffer, case_a_pState, sizeof(case_a_pState));" in source
    assert "HELIA_GUARD_ARM(case_a_pState_buffer, false);" in source
    assert 'HELIA_GUARD_CHECK(case_a_pState_buffer, "arm_state_q15 pState", failures);' in source
    assert "case_a_pState_buffer, /* pState */" in source and "#include <string.h>" in source
    assert "case_a_pState_expected_output" not in header


def test_an_empty_in_out_pointer_must_stay_untouched(monkeypatch, tmp_path) -> None:
    _, source, _ = _render(monkeypatch, tmp_path, module=_STATE, entry="arm_state_q15", params={"form": "empty"})
    assert "q15_t body[1];" in source and "HELIA_GUARD_ARM(case_a_pState_buffer, true);" in source
    assert 'HELIA_GUARD_CHECK_UNTOUCHED(case_a_pState_buffer, "arm_state_q15 pState", failures);' in source
    assert "memcpy(case_a_pState_buffer" not in source


def test_an_in_out_case_cannot_expect_an_error_status(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="has in,out pointers, and a case with in,out pointers checks success only"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_status_state_q15", expected_status="DSP_ARG")},
               modules={"basic": _STATE})


def test_an_in_out_pointer_the_case_compares_is_a_slot(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_STATE, entry="arm_state_q15", params={"form": "compared"})
    assert "memcpy(case_a_pState_output, case_a_pState, sizeof(case_a_pState));" in source
    assert "case_a_pState_output, /* pState */" in source
    assert "static const q15_t case_a_pState_expected_output[]" in header
    assert "HELIA_VALIDATE_OUTPUTS(\n        EXACT_INT,\n        case_a_pState_output" in source


def test_an_entry_whose_results_are_all_in_out_pointers(monkeypatch, tmp_path) -> None:
    (case,), _ = _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_circ_q15")}, modules={"basic": _STATE})
    assert case["suite"] == "int" and case["resolved_tensor_dtypes"]["output"] == "S16"
    _, source, header = _render(monkeypatch, tmp_path / "r", module=_STATE, entry="arm_circ_q15")
    assert "static const uint16_t case_a_pOffset_expected_output[]" in header
    assert "memcpy(case_a_pOffset_output, case_a_pOffset, sizeof(case_a_pOffset));" in source


@pytest.mark.parametrize("form, said", [
    ("missing", r"must be exactly the input and in,out pointers \['pSrc', 'pState'\]"),
    ("short", "in,out pState holds 3 element\\(s\\), but output_count is 2"),
    ("input", r"may add its in,out pointers \(pState\)"),
])
def test_a_bad_in_out_spec_is_refused(monkeypatch, tmp_path, form, said) -> None:
    with pytest.raises(PackError, match=said):
        _render(monkeypatch, tmp_path, module=_STATE, entry="arm_state_q15", params={"form": form})


# --- struct operands -----------------------------------------------------------------------------

_MAT = _module(
    "    from helia_core_tester.pack import Buffer, Instance, Output\n"
    "    form = case.values.get('form', 'init')\n"
    "    a = np.array([1, 2, 3, 4], dtype=np.float32)\n"
    "    def mat(data):\n"
    "        if form == 'fields':\n"
    "            return Instance(args={'numRows': 2, 'numCols': 2, 'pData': data})\n"
    "        return Instance(init='arm_mat_init_f32', args={'nRows': 2, 'nColumns': 2, 'pData': data})\n"
    "    if case.entry == 'arm_fir_q15':\n"
    "        s = Instance(init='arm_fir_init_q15', args={'numTaps': 3, 'pCoeffs': np.array([1, 2, 3], dtype=np.int16),\n"
    "                                                   'pState': Buffer(0 if form == 'empty_state' else 6),\n"
    "                                                   'blockSize': 4})\n"
    "        return CaseSpec(arrays={'pSrc': np.arange(4, dtype=np.int16)}, outputs={'pDst': 4},\n"
    "                        instances={'S': s}, scalars={'blockSize': 4})\n"
    "    if case.entry == 'arm_mat_acc_f32':\n"
    "        return CaseSpec(arrays={'pSrc': a}, outputs={'pDst': 4}, scalars={'blockSize': 4},\n"
    "                        instances={'pAcc': mat(a)})\n"
    "    if case.entry == 'arm_mixed_f32':\n"
    "        return CaseSpec(arrays={}, outputs={'pDst': 4}, scalars={'blockSize': 4},\n"
    "                        instances={'S': Instance(args={'pA': a, 'pB': a.astype(np.float16)})})\n"
    "    if case.entry == 'arm_win_f32':\n"
    "        return CaseSpec(arrays={}, outputs={'pDst': 4}, scalars={},\n"
    "                        instances={'S': Instance(args={'pTable': a, 'lut': 1.0})})\n"
    "    instances = {'pSrcA': mat(a), 'pSrcB': mat(a), 'pDst': mat(Output())}\n"
    "    outputs = {'pDst.pData': 4}\n"
    "    if form == 'missing':\n"
    "        del instances['pSrcB']\n"
    "    if form == 'no_count':\n"
    "        instances['pSrcA'] = mat(Output())\n"
    "    if form == 'stray':\n"
    "        instances['pDst'] = mat(np.zeros(4, dtype=np.float32))\n"
    "    if form == 'unknown':\n"
    "        instances['pSrcA'] = Instance(init='arm_nope_init', args={})\n"
    "    if form == 'args':\n"
    "        instances['pSrcA'] = Instance(init='arm_mat_init_f32', args={'nRows': 2, 'pData': a})\n"
    "    if form == 'dtype':\n"
    "        instances['pSrcA'] = mat(a.astype(np.float64))\n"
    "    if form == 'partial':\n"
    "        instances['pSrcA'] = Instance(args={'numRows': 2, 'pData': a})\n"
    "    if form == 'plain':\n"
    "        instances['pSrcA'] = a\n"
    "    if form == 'renamed':\n"
    "        instances['pDst'] = Instance(init='arm_mat_init_data_f32',\n"
    "                                     args={'nRows': 2, 'nColumns': 2, 'data': Output(field='pData')})\n"
    "    if form == 'renamed_unknown':\n"
    "        instances['pDst'] = Instance(init='arm_mat_init_data_f32',\n"
    "                                     args={'nRows': 2, 'nColumns': 2, 'data': Output(field='pNope')})\n"
    "    if form == 'renamed_fields':\n"
    "        instances['pDst'] = Instance(args={'numRows': 2, 'numCols': 2, 'pData': Output(field='numRows')})\n"
    "    if form == 'mistyped':\n"
    "        instances['pDst'] = Instance(init='arm_mat_init_q15data_f32',\n"
    "                                     args={'nRows': 2, 'nColumns': 2, 'pData': Output()})\n"
    "    if form == 'rows':\n"
    "        instances['pSrcA'] = Instance(init='arm_mat_init_rows_f32', args={'nRows': 2, 'nColumns': 2,\n"
    "                                                                       'pData': Buffer(4)})\n"
    "    if form == 'init_of_other':\n"
    "        instances['pSrcA'] = Instance(init='arm_fir_init_q15', args={})\n"
    "    return CaseSpec(arrays={}, outputs=outputs, scalars={}, instances=instances)")


def test_a_struct_output_is_compared_through_its_data_field(monkeypatch, tmp_path) -> None:
    (case,), _ = _cases(monkeypatch, tmp_path, {"Matrix/a.yaml": _doc("a", "arm_mat_add_f32")}, modules={"basic": _MAT})
    assert case["suite"] == "float" and case["resolved_tensor_dtypes"]["output"] == "FP32"


def test_matrices_are_initialised_by_their_init_function(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_MAT, golden="record", entry="arm_mat_add_f32")
    assert "static float32_t case_a_pSrcA_pData[]" in header
    assert "static arm_matrix_instance_f32 case_a_pSrcA;" in source
    assert "arm_mat_init_f32(&case_a_pSrcA, 2u, 2u, case_a_pSrcA_pData);" in source
    assert "arm_mat_init_f32(&case_a_pDst, 2u, 2u, case_a_pDst_pData_output);" in source
    assert "&case_a_pSrcA, /* pSrcA */" in source and "&case_a_pDst /* pDst */" in source
    assert "HELIA_VALIDATE_OUTPUTS(\n        FLOAT,\n        case_a_pDst_pData_output" in source
    assert "static const float32_t case_a_pDst_pData_expected_output[]" in header


def test_an_empty_instance_buffer_is_poisoned_and_must_stay_untouched(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_MAT, entry="arm_fir_q15",
                                params={"form": "empty_state"})
    assert "HELIA_GUARD_ARM(case_a_S_pState_buffer, true);" in source
    assert 'HELIA_GUARD_CHECK_UNTOUCHED(case_a_S_pState_buffer, "arm_fir_q15 S.pState", failures);' in source
    _, source, _ = _render(monkeypatch, tmp_path / "full", module=_MAT, entry="arm_fir_q15")
    assert "HELIA_GUARD_CHECK_UNTOUCHED(case_a_S_pState_buffer" not in source


def test_an_instance_init_that_returns_a_status_is_checked(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_MAT, entry="arm_fir_q15")
    assert "static const q15_t case_a_S_pCoeffs[]" in header
    assert ("dsp_status case_a_S_status = arm_fir_init_q15(&case_a_S, 3u, case_a_S_pCoeffs, case_a_S_pState_buffer, 4u);"
            in source)
    assert "if (case_a_S_status != DSP_OK) {\n            return (int32_t)case_a_S_status;" in source
    assert "HELIA_GUARD_ARM(case_a_S_pState_buffer, false);" in source
    assert 'HELIA_GUARD_CHECK(case_a_S_pState_buffer, "arm_fir_q15 S.pState", failures);' in source


def test_an_instance_may_be_given_field_by_field(monkeypatch, tmp_path) -> None:
    _, source, _ = _render(monkeypatch, tmp_path, module=_MAT, entry="arm_mat_add_f32", params={"form": "fields"})
    assert ("static arm_matrix_instance_f32 case_a_pSrcA = { .numRows = 2u, .numCols = 2u, .pData = case_a_pSrcA_pData };"
            in source)
    assert ".pData = case_a_pDst_pData_output" in source


@pytest.mark.parametrize("form, said", [
    ("missing", r"instances \['pDst', 'pSrcA'\] must be exactly arm_mat_add_f32's struct operands"),
    ("no_count", "pData is Output\\(\\), so outputs must give 'pSrcA.pData'"),
    ("stray", r"outputs \['pDst.pData'\] name no Output\(\) argument"),
    ("unknown", "init 'arm_nope_init' is not in the library's contract"),
    ("args", r"args \['nRows', 'pData'\] must be exactly arm_mat_init_f32's other parameters"),
    ("dtype", "pData is float32_t \\(float32\\), but the generator gave float64"),
    ("partial", "with no init, args .* must give every field"),
    ("plain", "is ndarray, not an Instance"),
    ("init_of_other", "arm_fir_init_q15 does not take one writable arm_matrix_instance_f32 pointer"),
])
def test_a_bad_instance_is_refused(monkeypatch, tmp_path, form, said) -> None:
    with pytest.raises(PackError, match=said):
        _render(monkeypatch, tmp_path, module=_MAT, entry="arm_mat_add_f32", params={"form": form})


def test_a_field_by_field_instance_cannot_set_an_array_field(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match=r"field lut is float32_t\[4\], which a field-by-field instance cannot set"):
        _render(monkeypatch, tmp_path, module=_MAT, entry="arm_win_f32")


@pytest.mark.parametrize("field_type", ["q15_t *", "const q15_t *"])
def test_field_by_field_pointer_array_is_refused(monkeypatch, tmp_path, field_type) -> None:
    import sys

    this = sys.modules[__name__]
    monkeypatch.setattr(this, "_TYPES", _TYPES + [("pointer_array", [("table", field_type, "[2]")])])
    monkeypatch.setattr(this, "_FUNCTIONS", _FUNCTIONS + [
        ("arm_pointer_array_q15", [("in", "S", "const pointer_array *"), ("out", "pDst", "q15_t *")]),
    ])
    module = _module("    from helia_core_tester.pack import Instance\n"
                     "    return CaseSpec(arrays={}, output='pDst', output_count=1,\n"
                     "                    instances={'S': Instance(args={'table': np.array([1, 2], np.int16)})})")
    with pytest.raises(PackError, match=r"case_a:.*field table.*field-by-field instance cannot set"):
        _render(monkeypatch, tmp_path, module=module, entry="arm_pointer_array_q15")


def test_a_pointer_to_a_struct_the_contract_does_not_define_is_refused(monkeypatch, tmp_path) -> None:
    profile = _library(tmp_path, descriptors={"Matrix/a.yaml": _doc("a", "arm_mat_add_f32")}, modules={"basic": _MAT})
    contract = profile.parent / "kernel_contracts.json"
    data = json.loads(contract.read_text())
    data["types"] = [t for t in data["types"] if t["name"] != "arm_matrix_instance_f32"]
    contract.write_text(json.dumps(data))
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    with pytest.raises(PackError, match=r"pSrcA is const arm_matrix_instance_f32 \*, which pack cases do not support"):
        load_case_descriptors(load_all_descriptors)


@pytest.mark.parametrize("edit, said", [
    (lambda d: d["types"].append(dict(d["types"][0])), "type arm_matrix_instance_f32 appears twice"),
    (lambda d: d["types"][0]["fields"].append({"name": "numRows", "type": "uint16_t"}), "duplicate field names"),
    (lambda d: d["types"].append({"name": "arm_ghost_t", "header": "Include/dsp.h",
                                  "fields": [{"name": "x", "type": "int"}]}), "arm_ghost_t are not defined in"),
    (lambda d: d["types"][0]["fields"][0].update(type="uint16_t (*)("), "is not a C type hct reads"),
])
def test_a_bad_type_in_the_contract_is_refused(monkeypatch, tmp_path, edit, said) -> None:
    profile = _library(tmp_path)
    contract = profile.parent / "kernel_contracts.json"
    data = json.loads(contract.read_text())
    edit(data)
    contract.write_text(json.dumps(data))
    _use(monkeypatch, profile)
    from helia_core_tester.contract.render import load_current_contracts

    with pytest.raises(contract_ir.ContractError, match=said):
        load_current_contracts()


def test_an_output_can_name_the_field_its_init_argument_becomes(monkeypatch, tmp_path) -> None:
    _, source, header = _render(monkeypatch, tmp_path, module=_MAT, golden="record", entry="arm_mat_add_f32",
                                params={"form": "renamed"})
    assert "arm_mat_init_data_f32(&case_a_pDst, 2u, 2u, case_a_pDst_pData_output);" in source
    assert "case_a_pDst_pData_expected_output" in header


@pytest.mark.parametrize("form, said", [
    ("renamed_unknown", "names field 'pNope', which arm_matrix_instance_f32 lacks"),
    ("renamed_fields", "with no init, Output\\(\\) of field pData cannot name field 'numRows'"),
    ("mistyped", r"Output\(\) of pData \(q15_t \*\) must be a writable pointer to the element of field pData"),
    ("rows", r"pData is float32_t \* \*, a pointer to pointers"),
])
def test_an_init_argument_the_struct_cannot_take_is_refused(monkeypatch, tmp_path, form, said) -> None:
    with pytest.raises(PackError, match=said):
        _render(monkeypatch, tmp_path, module=_MAT, golden="record", entry="arm_mat_add_f32", params={"form": form})


def test_an_in_out_struct_beside_a_plain_output_renders(monkeypatch, tmp_path) -> None:
    _, source, _ = _render(monkeypatch, tmp_path, module=_MAT, golden="record", entry="arm_mat_acc_f32")
    assert "arm_mat_init_f32(&case_a_pAcc, 2u, 2u, case_a_pAcc_pData);" in source
    assert "&case_a_pAcc, /* pAcc */" in source and "case_a_pDst_output, /* pDst */" in source


def test_every_float_field_of_a_struct_operand_is_in_the_precision_metadata(monkeypatch, tmp_path) -> None:
    (case,), _ = _cases(monkeypatch, tmp_path, {"Matrix/a.yaml": _doc("a", "arm_mixed_f32")}, modules={"basic": _MAT})
    dtypes = case["resolved_tensor_dtypes"]
    assert dtypes["param:S.pA"] == "FP32" and dtypes["param:S.pB"] == "FP16"


def test_a_struct_case_cannot_expect_an_error_status(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="takes struct operands \\(pSrcA, pSrcB, pDst\\).*not expected_status DSP_ARG"):
        _cases(monkeypatch, tmp_path, {"Matrix/a.yaml": _doc("a", "arm_mat_add_f32", expected_status="DSP_ARG")},
               modules={"basic": _MAT})


# --- int and enum scalars ------------------------------------------------------------------------

_SCALARS = _module(
    "    from helia_core_tester.pack import Instance\n"
    "    a = np.arange(4, dtype=np.int16)\n"
    "    value = case.values.get('value')\n"
    "    if case.entry == 'arm_levinson_q15':\n"
    "        return CaseSpec(arrays={'pSrc': a}, output='pDst', output_count=4, scalars={'nbCoefs': value})\n"
    "    if case.entry == 'arm_band_q15':\n"
    "        return CaseSpec(arrays={'pSrc': a}, output='pDst', output_count=4, scalars={'kind': value, 'blockSize': 4})\n"
    "    if case.entry == 'arm_sort_q15':\n"
    "        s = Instance(args={'alg': value, 'dir': 'ARM_SORT_ASCENDING', 'depth': -2})\n"
    "        return CaseSpec(arrays={'pSrc': a}, outputs={'pDst': 4}, scalars={'blockSize': 4}, instances={'S': s})\n"
    "    return CaseSpec(arrays={'pSrc': a}, output='pDst', output_count=4, scalars={'dir': value, 'blockSize': 4})")


@pytest.mark.parametrize("value, written", [("ARM_SORT_ASCENDING", "ARM_SORT_ASCENDING"), (0, "ARM_SORT_DESCENDING"),
                                            (1, "ARM_SORT_ASCENDING")])
def test_an_enum_scalar_is_written_as_its_enumerator(monkeypatch, tmp_path, value, written) -> None:
    _, source, _ = _render(monkeypatch, tmp_path, module=_SCALARS, entry="arm_order_q15", params={"value": value})
    assert "arm_order_q15(" in source and f"{written}, /* dir */" in source
    exported = {"ARM_SORT_ASCENDING": 1, "ARM_SORT_DESCENDING": 0}[written]
    assert (f'_Static_assert((long long)({written}) == {exported}LL, "{written} is {exported} in the kernel contract export; the export '
            'is stale for Include/dsp.h");') in source


def test_an_enum_scalar_given_as_a_numpy_integer_is_written_as_its_enumerator() -> None:
    from helia_core_tester.contract.ir import EnumDecl
    from helia_core_tester.generation.pack_case import scalar_literal
    from helia_core_tester.pack import Param

    enums = {"arm_sort_dir": EnumDecl("arm_sort_dir", "Include/dsp.h",
                                      (("ARM_SORT_DESCENDING", 0), ("ARM_SORT_ASCENDING", 1)))}
    param = Param("dir", "arm_sort_dir", "in", False, "arm_sort_dir")
    assert scalar_literal(param, np.int64(1), "case", enums) == "ARM_SORT_ASCENDING"


def test_a_const_enum_and_an_int_scalar_are_called(monkeypatch, tmp_path) -> None:
    _, source, _ = _render(monkeypatch, tmp_path, module=_SCALARS, entry="arm_band_q15",
                           params={"value": "ARM_DTW_SLANTED_BAND_WINDOW"})
    assert "ARM_DTW_SLANTED_BAND_WINDOW, /* kind */" in source
    for value in (-5, 2 ** 31 - 1, -2 ** 31):
        _, source, _ = _render(monkeypatch, tmp_path / str(value), module=_SCALARS, entry="arm_levinson_q15",
                               params={"value": value})
        assert f"{value} /* nbCoefs */" in source


def test_an_instance_sets_enum_and_int_fields(monkeypatch, tmp_path) -> None:
    _, source, _ = _render(monkeypatch, tmp_path, module=_SCALARS, entry="arm_sort_q15", params={"value": 4})
    assert ("static arm_sort_instance_q15 case_a_S = { .alg = ARM_SORT_QUICK, .dir = ARM_SORT_ASCENDING, .depth = -2 };"
            in source)
    assert "_Static_assert((long long)(ARM_SORT_ASCENDING) == 1LL," in source
    assert "_Static_assert((long long)(ARM_SORT_QUICK) == 4LL," in source


def test_a_stale_enum_value_fails_to_compile(monkeypatch, tmp_path) -> None:
    import shutil
    import subprocess

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no host C compiler")
    _, source, _ = _render(monkeypatch, tmp_path, module=_SCALARS, entry="arm_sort_q15", params={"value": 4})
    asserts = [line for line in source.splitlines() if line.startswith("_Static_assert((long long)(ARM_")]
    assert len(asserts) == 2
    typedefs = "\n".join(line for line in (tmp_path / "Include" / "dsp.h").read_text().splitlines()
                          if line.startswith("typedef enum"))

    def compiles(header: str) -> subprocess.CompletedProcess:
        unit = tmp_path / "enums.c"
        unit.write_text(header + "\n" + "\n".join(asserts) + "\n")
        return subprocess.run([cc, "-std=c11", "-fsyntax-only", str(unit)], capture_output=True, text=True)

    assert compiles(typedefs).returncode == 0
    stale = compiles(typedefs.replace("ARM_SORT_QUICK = 4", "ARM_SORT_QUICK = 5"))
    assert stale.returncode != 0 and "ARM_SORT_QUICK is 4 in the kernel contract export" in stale.stderr


def test_a_negative_export_does_not_match_an_unsigned_header_value(tmp_path) -> None:
    import shutil
    import subprocess

    from helia_core_tester.contract.ir import EnumDecl
    from helia_core_tester.generation.harness import render_declaration
    from helia_core_tester.generation.pack_case import enum_assertions

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no host C compiler")
    enum = EnumDecl("arm_err_e", "Include/dsp.h", (("ARM_ERR", -1),))
    (assertion,) = [render_declaration(a) for a in enum_assertions({"ARM_ERR": enum})]
    assert assertion.startswith("_Static_assert((long long)(ARM_ERR) == -1LL,")
    unit = tmp_path / "e.c"
    for value, ok in (("-1", True), ("4294967295u", False)):
        unit.write_text(f"typedef enum {{ ARM_ERR = {value} }} arm_err_e;\n{assertion}\n")
        result = subprocess.run([cc, "-std=c11", "-fsyntax-only", str(unit)], capture_output=True, text=True)
        assert (result.returncode == 0) == ok, (value, result.stderr)


def test_a_static_assertion_message_must_be_plain_text() -> None:
    from helia_core_tester.generation.harness import HarnessError, StaticAssert, render_declaration

    assert render_declaration(StaticAssert("A == 1", "A is 1")) == '_Static_assert(A == 1, "A is 1");'
    for message in ('a "b"', "a\\b", "a\nb"):
        with pytest.raises(HarnessError, match="must be plain text"):
            render_declaration(StaticAssert("A == 1", message))


def test_enum_and_int_entries_load_as_cases(monkeypatch, tmp_path) -> None:
    cases, _ = _cases(monkeypatch, tmp_path, {"Support/a.yaml": _doc("a", "arm_order_q15") + "---\n"
                                              + _doc("b", "arm_levinson_q15") + "---\n" + _doc("c", "arm_band_q15")},
                      modules={"basic": _SCALARS})
    assert [case["entry"] for case in cases] == ["arm_order_q15", "arm_levinson_q15", "arm_band_q15"]


@pytest.mark.parametrize("entry, value, said", [
    ("arm_order_q15", "ARM_SORT_SIDEWAYS", r"dir = 'ARM_SORT_SIDEWAYS' is not an enumerator of arm_sort_dir "
                                           r"\(ARM_SORT_DESCENDING, ARM_SORT_ASCENDING\)"),
    ("arm_order_q15", "arm_sort_dir", "is not an enumerator of arm_sort_dir"),
    ("arm_order_q15", 2, r"dir = 2 is not the value of an enumerator of arm_sort_dir"),
    ("arm_order_q15", -1, r"dir = -1 is not the value of an enumerator of arm_sort_dir"),
    ("arm_order_q15", "ARM_SORT_QUICK", "dir is arm_sort_dir, but ARM_SORT_QUICK is an enumerator of arm_sort_alg"),
    ("arm_band_q15", "ARM_SORT_ASCENDING", "kind is arm_dtw_window, but ARM_SORT_ASCENDING is an enumerator of "
                                           "arm_sort_dir"),
    ("arm_order_q15", True, r"dir \(arm_sort_dir\) takes an enumerator name or its integer value, got True"),
    ("arm_order_q15", 1.0, "takes an enumerator name or its integer value, got 1.0"),
    ("arm_levinson_q15", 2 ** 31, r"nbCoefs = 2147483648 is outside int \[-2147483648, 2147483647\]"),
    ("arm_levinson_q15", -2 ** 31 - 1, "nbCoefs = -2147483649 is outside int"),
    ("arm_levinson_q15", True, r"nbCoefs \(int\) takes an integer, got True"),
    ("arm_levinson_q15", False, r"nbCoefs \(int\) takes an integer, got False"),
    ("arm_levinson_q15", 3.0, "takes an integer, got 3.0"),
    ("arm_levinson_q15", "3", "takes an integer, got '3'"),
    ("arm_sort_q15", "ARM_SORT_ASCENDING", "alg is arm_sort_alg, but ARM_SORT_ASCENDING is an enumerator of arm_sort_dir"),
    ("arm_sort_q15", 0, "alg = 0 is not the value of an enumerator of arm_sort_alg"),
])
def test_a_bad_int_or_enum_scalar_is_refused(monkeypatch, tmp_path, entry, value, said) -> None:
    with pytest.raises(PackError, match=said):
        _render(monkeypatch, tmp_path, module=_SCALARS, entry=entry, params={"value": value})
    assert not (tmp_path / "out" / "BasicMath" / "case_a" / "case_a_pack.c").exists()


def test_an_int_pointer_is_still_refused(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match=r"pSrc is const int \*, which pack cases do not support yet"):
        _cases(monkeypatch, tmp_path, {"BasicMath/a.yaml": _doc("a", "arm_count_q15")}, modules={"basic": _SCALARS})


def test_an_enum_the_contract_does_not_export_is_refused(monkeypatch, tmp_path) -> None:
    profile = _library(tmp_path, descriptors={"BasicMath/a.yaml": _doc("a", "arm_order_q15")},
                       modules={"basic": _SCALARS})
    contract = profile.parent / "kernel_contracts.json"
    data = json.loads(contract.read_text())
    data["enums"] = [e for e in data["enums"] if e["name"] != "arm_sort_dir"]
    contract.write_text(json.dumps(data))
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    with pytest.raises(PackError, match="dir is arm_sort_dir, which pack scalars do not support yet"):
        load_case_descriptors(load_all_descriptors)


def test_a_field_by_field_instance_refuses_an_enum_of_another_type(monkeypatch, tmp_path) -> None:
    module = _SCALARS.replace("'dir': 'ARM_SORT_ASCENDING'", "'dir': 'ARM_SORT_BUBBLE'")
    with pytest.raises(PackError, match="instance S .*dir is arm_sort_dir, but ARM_SORT_BUBBLE is an enumerator of "
                                        "arm_sort_alg"):
        _render(monkeypatch, tmp_path, module=module, entry="arm_sort_q15", params={"value": 4})


def _enum_at(name):
    return lambda d: next(e for e in d["enums"] if e["name"] == name)


@pytest.mark.parametrize("edit, said", [
    (lambda d: d["enums"].append(dict(d["enums"][0])), "enum arm_sort_alg appears twice"),
    (lambda d: d["enums"].append({"name": "arm_sort_instance_q15", "header": "Include/dsp.h",
                                  "enumerators": [{"name": "ARM_X", "value": 0}]}),
     "arm_sort_instance_q15 is both a struct type and an enum"),
    (lambda d: _enum_at("arm_sort_dir")(d)["enumerators"].append({"name": "ARM_SORT_QUICK", "value": 9}),
     "enum arm_sort_dir: enumerator ARM_SORT_QUICK is also in enum arm_sort_alg"),
    (lambda d: _enum_at("arm_sort_dir")(d)["enumerators"].append({"name": "ARM_SORT_ASCENDING", "value": 9}),
     "enum arm_sort_dir: enumerator ARM_SORT_ASCENDING is named twice"),
    (lambda d: d["enums"].append({"name": "arm_ghost_e", "header": "Include/dsp.h",
                                  "enumerators": [{"name": "ARM_GHOST", "value": 0}]}),
     "enums arm_ghost_e are not defined in Include/dsp.h"),
    (lambda d: d["enums"].append({"name": "arm_far_e", "header": "../outside.h",
                                  "enumerators": [{"name": "ARM_FAR", "value": 0}]}), "enums/3/header"),
    (lambda d: _enum_at("arm_sort_dir")(d)["enumerators"][0].update(value=1.0), "ARM_SORT_DESCENDING = 1.0 is not an integer"),
    (lambda d: _enum_at("arm_sort_dir")(d)["enumerators"][0].update(value=1.5), "1.5 is not of type 'integer'"),
    (lambda d: _enum_at("arm_sort_dir")(d)["enumerators"][0].update(value=2 ** 31), "is greater than the maximum"),
    (lambda d: _enum_at("arm_sort_dir")(d)["enumerators"][0].update(value=-2 ** 31 - 1), "is less than the minimum"),
    (lambda d: _enum_at("arm_sort_dir")(d)["enumerators"][0].update(value="0"), "'0' is not of type 'integer'"),
    (lambda d: _enum_at("arm_sort_dir")(d).update(enumerators=[]), "should be non-empty"),
    (lambda d: _enum_at("arm_sort_dir")(d).update(extra=1), "Additional properties are not allowed"),
])
def test_a_bad_enum_in_the_contract_is_refused(monkeypatch, tmp_path, edit, said) -> None:
    profile = _library(tmp_path)
    contract = profile.parent / "kernel_contracts.json"
    data = json.loads(contract.read_text())
    edit(data)
    contract.write_text(json.dumps(data))
    _use(monkeypatch, profile)
    from helia_core_tester.contract.render import load_current_contracts

    with pytest.raises(contract_ir.ContractError, match=said):
        load_current_contracts()


def test_the_contract_exposes_its_enums(monkeypatch, tmp_path) -> None:
    _use(monkeypatch, _library(tmp_path))
    from helia_core_tester.contract.render import load_current_contracts

    enum = load_current_contracts().enums["arm_sort_dir"]
    assert enum.header == "Include/dsp.h" and enum.value_of("ARM_SORT_ASCENDING") == 1
    assert enum.name_of(0) == "ARM_SORT_DESCENDING" and enum.name_of(7) is None and enum.value_of("ARM_X") is None


# --- outputs written under an error status -------------------------------------------------------

_STATUS = _module(
    "    v = case.values\n"
    "    if case.entry == 'arm_clash_q15':\n"
    "        return CaseSpec(arrays={'pOut_first_call': np.zeros(1, np.int16)}, output='pOut', output_count=1,\n"
    "                        golden=np.zeros(1, np.int16))\n"
    "    if case.entry == 'arm_root_q15':\n"
    "        g = v.get('golden')\n"
    "        return CaseSpec(arrays={}, output='pOut', output_count=v.get('count', 1), scalars={'in': v.get('x', -5)},\n"
    "                        golden=None if g is None else np.array(g, dtype=np.int16))\n"
    "    g = v.get('golden')\n"
    "    goldens = None if g is None else {'quotient': np.array(g[:1], np.int16), 'shift': np.array(g[1:], np.int16)}\n"
    "    return CaseSpec(arrays={}, outputs={'quotient': 1, 'shift': 1},\n"
    "                    scalars={'numerator': v.get('num', 100), 'denominator': v.get('den', 0)}, goldens=goldens)")
_STATUS_CODES = [("DSP_OK", 0), ("DSP_ARG", -1), ("DSP_LEN", -2)]
_TYPEDEFS = (
    "#include <stddef.h>\n#include <stdint.h>\n"
    "typedef int8_t q7_t; typedef int16_t q15_t; typedef int32_t q31_t; typedef int64_t q63_t;\n"
    "typedef float float32_t; typedef double float64_t; typedef _Float16 float16_t;\n"
)


def _status_library(tmp_path, descriptors: dict, *, exported=_STATUS_CODES) -> Path:
    """The fixture library with its status type a C enum the header defines and, unless `exported` is None, the
    contract exports."""
    profile = _library(tmp_path, descriptors=descriptors, modules={"fast": _STATUS})
    header = tmp_path / "Include" / "dsp.h"
    status = "typedef enum {" + ", ".join(f"{n} = {v}" for n, v in _STATUS_CODES) + "} dsp_status;\n"
    header.write_text("#ifndef DSP_H\n#define DSP_H\n" + _TYPEDEFS + status + header.read_text() + "#endif\n")
    if exported is not None:
        contract = profile.parent / "kernel_contracts.json"
        data = json.loads(contract.read_text())
        data["enums"].append({"name": "dsp_status", "header": "Include/dsp.h",
                              "enumerators": [{"name": n, "value": v} for n, v in exported]})
        contract.write_text(json.dumps(data))
    return profile


def _status_cases(monkeypatch, tmp_path, *docs: str, **kwargs):
    profile = _status_library(tmp_path, {"FastMath/a.yaml": "---\n".join(docs)}, **kwargs)
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    return load_case_descriptors(load_all_descriptors)[0]


def _status_render(monkeypatch, tmp_path, entry: str = "arm_root_q15", golden: str = "hct_ref", **fields):
    from helia_core_tester.generation.test_ops import generate_test

    (case,) = _status_cases(monkeypatch, tmp_path, _doc("case_a", entry, **fields))
    out = tmp_path / "out"
    kwargs = {"golden": "record", "kernel_numerics": "bounded"} if golden == "record" else {}
    generate_test(case, str(out), seed=5, cpu="cortex-m55", **kwargs)
    case_dir = out / "FastMath" / "case_a"
    return case_dir, (case_dir / "case_a_pack.c").read_text(), (case_dir / "includes" / "case_a_pack.h").read_text()


def test_an_error_status_case_loads_with_compared_outputs(monkeypatch, tmp_path) -> None:
    cases = _status_cases(monkeypatch, tmp_path,
                          _doc("a", "arm_root_q15", expected_status="DSP_ARG", status_outputs="compared"),
                          _doc("b", "arm_divide_q15", expected_status="DSP_LEN", status_outputs="compared"),
                          _doc("c", "arm_root_q15", expected_status="DSP_ARG", status_outputs="untouched"),
                          _doc("d", "arm_root_q15", expected_status="DSP_ARG"))
    assert [(c["name"], c.get("status_outputs")) for c in cases] == [
        ("a", "compared"), ("b", "compared"), ("c", "untouched"), ("d", None)]


def test_an_error_status_case_compares_its_output(monkeypatch, tmp_path) -> None:
    case_dir, source, header = _status_render(monkeypatch, tmp_path, expected_status="DSP_ARG",
                                              status_outputs="compared", params={"golden": [0]})
    assert "return arm_root_q15(\n        -5, /* in */\n        case_a_pOut_output /* pOut */" in source
    assert "HELIA_GUARD_ARM(case_a_pOut_output, true /* written under DSP_ARG: poison */);" in source
    assert 'HELIA_VALIDATE_EXPECTED_STATUS(\n        "arm_root_q15",\n        status,\n        DSP_ARG\n    );' in source
    assert "HELIA_VALIDATE_STATUS(" not in source and "HELIA_GUARD_CHECK_UNTOUCHED" not in source
    assert source.index("HELIA_VALIDATE_EXPECTED_STATUS(") < source.index(
        "HELIA_VALIDATE_OUTPUTS(\n        EXACT_INT,\n        case_a_pOut_output")
    assert "static const q15_t case_a_pOut_expected_output[]" in header
    assert not (case_dir / "case_a.golden_placeholder").exists()


def test_both_outputs_of_an_error_status_case_are_compared(monkeypatch, tmp_path) -> None:
    _, source, header = _status_render(monkeypatch, tmp_path, entry="arm_divide_q15", expected_status="DSP_LEN",
                                       status_outputs="compared", params={"golden": [32767, 0]})
    assert source.count("/* written under DSP_LEN: poison */") == 2
    assert "case_a_quotient_output, /* quotient */" in source and "case_a_shift_output /* shift */" in source
    assert source.count("HELIA_VALIDATE_OUTPUTS(\n        EXACT_INT,") == 2
    assert "static const int16_t case_a_shift_expected_output[]" in header and "32767" in header


def test_a_recorded_error_status_case_starts_as_a_placeholder(monkeypatch, tmp_path) -> None:
    case_dir, source, _ = _status_render(monkeypatch, tmp_path, entry="arm_divide_q15", golden="record",
                                         expected_status="DSP_LEN", status_outputs="compared")
    assert (case_dir / "case_a.golden_placeholder").is_file()
    assert "HELIA_VALIDATE_EXPECTED_STATUS(" in source


@pytest.mark.parametrize("fields", [dict(expected_status="DSP_ARG"),
                                    dict(expected_status="DSP_ARG", status_outputs="untouched")])
def test_an_error_status_case_without_compared_outputs_keeps_them_untouched(monkeypatch, tmp_path, fields) -> None:
    _, source, _ = _status_render(monkeypatch, tmp_path, params={"golden": [0]}, **fields)
    assert "HELIA_GUARD_ARM(case_a_output, true /* a declined call must not write it: poison */);" in source
    assert 'HELIA_GUARD_CHECK_UNTOUCHED(case_a_output, "arm_root_q15 output", failures);' in source
    assert "HELIA_VALIDATE_OUTPUTS(" not in source


@pytest.mark.parametrize("entry, fields, said", [
    ("arm_root_q15", dict(expected_status="DSP_NOPE", status_outputs="compared"),
     "expected_status DSP_NOPE is not one of the profile's codes"),
    ("arm_root_q15", dict(expected_status="DSP_ARG", status_outputs="written"), "status_outputs: 'written' is not one of"),
    ("arm_root_q15", dict(status_outputs="compared"),
     "status_outputs compared states what a call returning an error status does to its outputs; this case expects "
     "DSP_OK"),
    ("arm_root_q15", dict(expected_status="DSP_OK", status_outputs="compared"), "this case expects DSP_OK"),
    ("arm_root_q15", dict(expected_status="DSP_OK", status_outputs="untouched"), "this case expects DSP_OK"),
    ("arm_add_q15", dict(expected_status="DSP_ARG", status_outputs="compared"),
     "arm_add_q15 returns void, not the status type dsp_status, so status_outputs compared has no status"),
    ("arm_sin_f32", dict(status_outputs="compared"), "arm_sin_f32 returns float32_t, not the status type dsp_status"),
    ("arm_divide_q15", dict(expected_status="DSP_LEN"),
     "arm_divide_q15 has 2 outputs, .* unless status_outputs is compared"),
    ("arm_divide_q15", dict(expected_status="DSP_LEN", status_outputs="untouched"), "unless status_outputs is compared"),
    ("arm_status_state_q15", dict(expected_status="DSP_ARG", status_outputs="compared"),
     "a case with in,out pointers checks success only"),
    ("arm_mat_add_f32", dict(expected_status="DSP_ARG", status_outputs="compared"),
     "a case with struct operands checks success only"),
])
def test_a_bad_error_status_case_is_refused(monkeypatch, tmp_path, entry, fields, said) -> None:
    profile = _library(tmp_path, descriptors={"FastMath/a.yaml": _doc("a", entry, **fields)}, modules={"fast": _STATUS})
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    with pytest.raises(PackError, match=said):
        load_case_descriptors(load_all_descriptors)


def test_an_expected_status_the_contract_enum_lacks_is_refused(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match=r"expected_status DSP_LEN is not an enumerator of dsp_status in the kernel "
                                        r"contract \(DSP_OK, DSP_ARG\)"):
        _status_cases(monkeypatch, tmp_path, _doc("a", "arm_root_q15", expected_status="DSP_LEN",
                                                  status_outputs="compared"), exported=_STATUS_CODES[:2])


def test_an_alias_success_name_is_not_checked_against_the_status_enum_unless_given(monkeypatch, tmp_path) -> None:
    profile = _status_library(tmp_path, {"FastMath/a.yaml": _doc("a", "arm_root_q15") + "---\n"
                                         + _doc("b", "arm_root_q15", expected_status="DSP_ARG", status_outputs="compared")})
    profile.write_text(profile.read_text().replace("success: DSP_OK", "success: DSP_SUCCESS")
                       .replace("DSP_OK: 0", "DSP_SUCCESS: 0"))
    header = tmp_path / "Include" / "dsp.h"
    header.write_text(header.read_text().replace("#endif\n", "#define DSP_SUCCESS DSP_OK\n#endif\n"))
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors

    cases, _ = load_case_descriptors(load_all_descriptors)
    assert [c["name"] for c in cases] == ["a", "b"] and "expected_status" not in cases[0]
    (profile.parent / "descriptors" / "FastMath" / "a.yaml").write_text(
        _doc("a", "arm_root_q15", expected_status="DSP_SUCCESS"))
    with pytest.raises(PackError, match="expected_status DSP_SUCCESS is not an enumerator of dsp_status"):
        load_case_descriptors(load_all_descriptors)


def test_an_output_cannot_be_both_untouched_and_compared(monkeypatch, tmp_path) -> None:
    with pytest.raises(PackError, match="pOut has output_count 0, so it must stay untouched, but status_outputs "
                                        "compared compares it under DSP_ARG"):
        _status_render(monkeypatch, tmp_path, expected_status="DSP_ARG", status_outputs="compared",
                       params={"golden": [], "count": 0})
    assert not (tmp_path / "out" / "FastMath" / "case_a" / "case_a_pack.c").exists()


def test_generation_refuses_compared_outputs_without_an_error_status(monkeypatch, tmp_path) -> None:
    from helia_core_tester.generation.test_ops import generate_test

    (case,) = _status_cases(monkeypatch, tmp_path, _doc("case_a", "arm_root_q15", expected_status="DSP_ARG",
                                                        status_outputs="compared", params={"golden": [0]}))
    case = {k: v for k, v in case.items() if k != "expected_status"}
    with pytest.raises(PackError, match="status_outputs compared needs an error expected_status"):
        generate_test(case, str(tmp_path / "out"), seed=5, cpu="cortex-m55")


_KERNELS = '''#include "dsp.h"
dsp_status arm_root_q15(q15_t in, q15_t *pOut)
{
    static int calls;
    ++calls;
    if (in < 0) {
#ifdef OVERRUN_FIRST_CALL
        pOut[1] = calls == 1 ? (q15_t)0x1234 : (q15_t)0xA5A5;
#endif
#if defined(WRITE_ON_CALL)
        if (calls == WRITE_ON_CALL) {
            *pOut = 0;
        }
#elif defined(WRITE_THE_CALL_COUNT)
        *pOut = (q15_t)calls;
#elif !defined(SKIP_ERROR_WRITE)
#ifdef ERROR_VALUE
        *pOut = (q15_t)ERROR_VALUE;
#else
        *pOut = 0;
#endif
#endif
        return DSP_ARG;
    }
    *pOut = in;
    return DSP_OK;
}
dsp_status arm_divide_q15(q15_t numerator, q15_t denominator, q15_t *quotient, int16_t *shift)
{
    if (denominator == 0) {
        *quotient = numerator > 0 ? 0x7FFF : (q15_t)0x8000;
        *shift = 0;
        return DSP_LEN;
    }
    *quotient = (q15_t)(numerator / denominator);
    *shift = 0;
    return DSP_OK;
}
'''


def _host_run(tmp_path: Path, case_dir: Path, *flags: str, env: Optional[dict] = None):
    """Compile a generated case with the test runtime and the fixture's kernels on the host, and run it."""
    import shutil
    import subprocess

    from helia_core_tester.core.harness import current_harness, header_dir
    from helia_core_tester.mutation.host_build import HOST_FINISH
    from helia_core_tester.record.runner import RECORD_SOURCE

    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no host C compiler")
    root = hk.tester_root()
    kernels = tmp_path / "kernels.c"
    kernels.write_text(_KERNELS)
    includes = ["-I", str(root / "src"), "-I", str(header_dir(current_harness())), "-I", str(tmp_path / "Include"),
                "-I", str(case_dir), "-I", str(case_dir / "includes")]
    work = tmp_path / ("bin" + "".join(f.strip("-").replace("=", "_") for f in flags))
    work.mkdir(parents=True, exist_ok=True)
    runtime = work / "runtime.o"
    built = subprocess.run([cc, "-std=gnu11", "-c", "-O1", *flags, "-Dhelia_test_finish=helia_test_finish_fvp_unused",
                            *includes, str(root / "src" / "test_runtime" / "helia_test_runtime.c"), "-o", str(runtime)],
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    record = [str(RECORD_SOURCE)] if "-DHCT_RECORD" in flags else []
    binary = work / "case"
    built = subprocess.run([cc, "-std=gnu11", "-O1", *flags, *includes, *map(str, sorted(case_dir.glob("*.c"))),
                            str(runtime), str(HOST_FINISH), str(kernels), *record, "-lm", "-o", str(binary)],
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, env=env)


@pytest.mark.parametrize("entry, status, golden, passes", [
    ("arm_root_q15", "DSP_ARG", [0], True),
    ("arm_root_q15", "DSP_ARG", [7], False),
    ("arm_root_q15", "DSP_LEN", [0], False),
    ("arm_divide_q15", "DSP_LEN", [32767, 0], True),
    ("arm_divide_q15", "DSP_LEN", [32767, 1], False),
    ("arm_divide_q15", "DSP_LEN", [32766, 0], False),
])
def test_a_generated_error_status_case_fails_when_an_output_differs(monkeypatch, tmp_path, entry, status, golden,
                                                                     passes) -> None:
    case_dir, _, _ = _status_render(monkeypatch, tmp_path, entry=entry, expected_status=status,
                                    status_outputs="compared", params={"golden": golden})
    result = _host_run(tmp_path, case_dir)
    assert (result.returncode == 0) == passes, result.stdout + result.stderr


def test_a_generated_error_status_case_fails_when_the_call_leaves_an_output_unwritten(monkeypatch, tmp_path) -> None:
    case_dir, _, _ = _status_render(monkeypatch, tmp_path, expected_status="DSP_ARG", status_outputs="compared",
                                    params={"golden": [0]})
    assert _host_run(tmp_path, case_dir).returncode == 0
    result = _host_run(tmp_path, case_dir, "-DSKIP_ERROR_WRITE")
    assert result.returncode != 0, result.stdout


def test_a_generated_untouched_error_status_case_fails_when_the_call_writes(monkeypatch, tmp_path) -> None:
    case_dir, _, _ = _status_render(monkeypatch, tmp_path, expected_status="DSP_ARG", params={"golden": [0]})
    assert _host_run(tmp_path, case_dir, "-DSKIP_ERROR_WRITE").returncode == 0
    result = _host_run(tmp_path, case_dir)
    assert result.returncode != 0, result.stdout


def test_record_mode_captures_an_error_status_case_and_its_outputs(monkeypatch, tmp_path) -> None:
    import os as _os

    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record.runner import CAPTURE_ENV

    case_dir, _, _ = _status_render(monkeypatch, tmp_path, entry="arm_divide_q15", golden="record",
                                    expected_status="DSP_LEN", status_outputs="compared", params={"num": -9})
    capture = tmp_path / "cap.hctr"
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD", env={**_os.environ, CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = read_capture(capture)
    assert [(s.status, s.expected) for s in recorded.statuses] == [(-2, -2)]
    actual = {t.symbol: np.frombuffer(t.actual, dtype=np.int16).tolist() for t in recorded.tensors}
    assert actual == {"case_a_quotient_expected_output": [-32768], "case_a_shift_expected_output": [0]}


def _record_and_freeze(monkeypatch, tmp_path, *flags: str):
    """Generate a recorded error-status case, record it with the fixture's kernels built with `flags`, and freeze
    the tree from that record."""
    import os as _os

    from helia_core_tester.mutation.host_build import CaseResult, KIND_CASE_FAIL, KIND_PASS
    from helia_core_tester.record import freeze, runner

    case_dir, _, _ = _status_render(monkeypatch, tmp_path, golden="record", expected_status="DSP_ARG",
                                    status_outputs="compared")
    capture = tmp_path / "cap.hctr"
    run = _host_run(tmp_path, case_dir, "-DHCT_RECORD", *flags, env={**_os.environ, runner.CAPTURE_ENV: str(capture)})
    result = CaseResult("case_a", "FastMath", run.returncode == 0, run.stdout.strip().splitlines()[-1],
                        kind=KIND_PASS if run.returncode == 0 else KIND_CASE_FAIL, exit_code=run.returncode)
    record = runner.CaseRecord("FastMath", "case_a", str(case_dir), hk.STATUS_BLOCKING, runner.RECORDED,
                               capture_path=str(capture))
    record = runner.judge(record, result, capture, runner.F16_HOST_TYPE)
    report = runner.RecordReport(str(tmp_path), {}, "key", "cc", runner.F16_HOST_TYPE, [str(tmp_path / "out")],
                                 cases=[record])
    return case_dir, record, lambda: freeze.freeze_tree(report)


def test_a_kernel_that_leaves_its_error_output_unwritten_cannot_be_recorded(monkeypatch, tmp_path) -> None:
    from helia_core_tester.record import runner
    from helia_core_tester.record.freeze import FreezeError

    case_dir, record, freeze_it = _record_and_freeze(monkeypatch, tmp_path, "-DSKIP_ERROR_WRITE")
    assert record.outcome == runner.HARNESS_FAILED
    with pytest.raises(FreezeError, match="could not be recorded"):
        freeze_it()
    replay = _host_run(tmp_path, case_dir, "-DSKIP_ERROR_WRITE")
    assert replay.returncode != 0 and "0x5a after the first call and 0xc3 after the second" in replay.stdout


@pytest.mark.parametrize("flag", ["-DWRITE_ON_CALL=1", "-DWRITE_ON_CALL=2", "-DWRITE_THE_CALL_COUNT"])
def test_an_error_output_must_be_the_same_after_both_calls(monkeypatch, tmp_path, flag) -> None:
    from helia_core_tester.record import runner
    from helia_core_tester.record.freeze import FreezeError

    case_dir, record, freeze_it = _record_and_freeze(monkeypatch, tmp_path, flag)
    assert record.outcome == runner.HARNESS_FAILED
    with pytest.raises(FreezeError, match="could not be recorded"):
        freeze_it()
    replay = _host_run(tmp_path, case_dir, flag)
    assert replay.returncode != 0 and "after the first call" in replay.stdout, replay.stdout


@pytest.mark.parametrize("value, held", [("0", 0), ("0x5A5A", 0x5A5A), ("0xC3C3", -0x3C3D)])
def test_an_error_output_equal_to_a_poison_records_and_replays(monkeypatch, tmp_path, value, held) -> None:
    from helia_core_tester.record import freeze, runner

    case_dir, record, freeze_it = _record_and_freeze(monkeypatch, tmp_path, f"-DERROR_VALUE={value}")
    assert record.outcome == runner.RECORDED, record.detail
    freeze_it()
    assert freeze.find_golden(case_dir, "case_a_pOut_expected_output").values == (str(held),)
    replay = _host_run(tmp_path, case_dir, f"-DERROR_VALUE={value}")
    assert replay.returncode == 0, replay.stdout


def test_an_overrun_on_the_first_call_is_caught_when_the_second_restores_the_canary(monkeypatch, tmp_path) -> None:
    case_dir, _, _ = _status_render(monkeypatch, tmp_path, expected_status="DSP_ARG", status_outputs="compared",
                                    params={"golden": [0]})
    assert _host_run(tmp_path, case_dir).returncode == 0
    result = _host_run(tmp_path, case_dir, "-DOVERRUN_FIRST_CALL")
    assert result.returncode != 0
    assert "GuardBreach[arm_root_q15 case_a_pOut output, first call]: overrun" in result.stdout, result.stdout


def test_an_input_named_as_the_first_call_copy_is_refused(monkeypatch, tmp_path) -> None:
    from helia_core_tester.generation.harness import HarnessError

    with pytest.raises(HarnessError, match="output slot case_a_pOut collides with the declaration case_a_pOut_first_call"):
        _status_render(monkeypatch, tmp_path, entry="arm_clash_q15", expected_status="DSP_ARG",
                       status_outputs="compared")
    assert not (tmp_path / "out" / "FastMath" / "case_a" / "case_a_pack.c").exists()


def test_an_output_slot_reserves_its_first_call_copy() -> None:
    from helia_core_tester.generation.harness import ArgumentPool, Declaration, HarnessError, OutputSlot

    pool = ArgumentPool(name="x", values={}, scratch_buffer=False, benchmark=False, inputs=(),
                        outputs=(OutputSlot("a", 1),), header=(Declaration("a_first_call", "int8_t", "0"),))
    with pytest.raises(HarnessError, match="output slot a collides with the declaration a_first_call"):
        pool.validate()


_PID_15 = _module(
    "    from helia_core_tester.pack import Instance\n"
    "    form = case.values.get('form', '')\n"
    "    state = np.array([3, 4, 5], np.int16)\n"
    "    seed = {'state': state, 'acc': 7, 'counter': 9}\n"
    "    if form == 'bad_seed': seed = {'state': np.array([1], np.int16)}\n"
    "    if form == 'bad_field': seed = {'missing': 1}\n"
    "    if form == 'bad_dtype': seed = {'state': state.astype(np.int32)}\n"
    "    expected = 'DSP_ARG' if form in ('init_error', 'init_error_empty', 'init_void') else None\n"
    "    init = 'arm_pid_init_q15' if form != 'init_void' else 'arm_pid_init_void_q15'\n"
    "    inst = Instance(init=init, args={'fail': int(form in ('init_error', 'init_error_empty'))}, seed=seed, expected_status=expected)\n"
    "    if form == 'fields': inst = Instance(args={'state': state, 'acc': 7, 'counter': 9}, seed=seed)\n"
    "    if form == 'fields_unseeded': inst = Instance(args={'state': state, 'acc': 7, 'counter': 9})\n"
    "    if form == 'init_missing': inst = Instance(args={'state': state, 'acc': 7, 'counter': 9}, expected_status='DSP_ARG')\n"
    "    if form == 'bad_status': inst = Instance(init=init, args={'fail': 0}, expected_status='DSP_OK')\n"
    "    outputs = {'S.state': 3, 'S.acc': 1, 'S.counter': 1}\n"
    "    if case.entry == 'arm_pid_step_q15': outputs['return'] = 1\n"
    "    if form == 'bad_count': outputs['S.acc'] = 2\n"
    "    if form == 'bad_array_count': outputs['S.state'] = 4\n"
    "    if form == 'init_error_empty': outputs = {}\n"
    "    return CaseSpec(arrays={}, instances={'S': inst}, outputs=outputs)\n")

_PID_KERNELS = '''
#include "dsp.h"
#include <stdlib.h>
dsp_status arm_pid_init_q15(pid_instance *s, int fail) {
    s->state[0] = s->state[1] = s->state[2] = s->acc = s->counter = 0;
#ifdef INIT_UNEXPECTED_OK
    fail = 0;
#endif
    return fail ? DSP_ARG : DSP_OK;
}
void arm_pid_init_void_q15(pid_instance *s, int fail) { (void)s; (void)fail; }
void arm_pid_reset_q15(pid_instance *s) {
#ifdef ENTRY_MUST_NOT_RUN
    abort();
#endif
    s->state[0] += 1; s->state[1] += 2; s->state[2] += 3; s->acc += 4; s->counter += 1;
#ifdef BAD_ENTRY
    s->acc += 1;
#endif
}
q15_t arm_pid_step_q15(pid_instance *s) { arm_pid_reset_q15(s); return s->acc; }
'''


def test_struct_only_output_must_match_descriptor_suite(monkeypatch, tmp_path):
    import sys

    this = sys.modules[__name__]
    monkeypatch.setattr(this, "_TYPES", _TYPES + [("mixed_state", [("integer", "q15_t"), ("real", "float32_t")])])
    monkeypatch.setattr(this, "_FUNCTIONS", _FUNCTIONS + [
        ("arm_mixed_state", [("in,out", "S", "mixed_state *")]),
    ])
    module = _module("    from helia_core_tester.pack import Instance\n"
                     "    return CaseSpec(arrays={}, instances={'S': Instance(args={'integer': 1, 'real': 1.0})},\n"
                     "                    outputs={'S.integer': 1})\n")
    with pytest.raises(PackError, match=r"case_a:.*S.integer.*int.*float"):
        _render(monkeypatch, tmp_path, module=module, entry="arm_mixed_state")


def _pid_fixture(monkeypatch, tmp_path, *, entry="arm_pid_reset_q15", **fields):
    from helia_core_tester.generation.test_ops import generate_test

    import sys
    this = sys.modules[__name__]
    monkeypatch.setattr(this, "_TYPES", _TYPES + [("pid_instance", [("state", "q15_t", "[3]"), ("acc", "q15_t"),
                                                                   ("counter", "int")])])
    monkeypatch.setattr(this, "_FUNCTIONS", _FUNCTIONS + [
        ("arm_pid_init_q15", [("in,out", "s", "pid_instance *"), ("in", "fail", "int")]),
        ("arm_pid_init_void_q15", [("in,out", "s", "pid_instance *"), ("in", "fail", "int")]),
        ("arm_pid_reset_q15", [("in,out", "S", "pid_instance *")]),
        ("arm_pid_step_q15", [("in,out", "S", "pid_instance *")]),
    ])
    monkeypatch.setattr(this, "_RETURNS", {**_RETURNS, "arm_pid_init_q15": "dsp_status",
                                          "arm_pid_step_q15": "q15_t"})
    monkeypatch.setattr(this, "_KERNELS", _PID_KERNELS)
    profile = _library(tmp_path, descriptors={"BasicMath/a.yaml": _doc("case_a", entry, **fields)},
                       modules={"basic": _PID_15})
    header = tmp_path / "Include" / "dsp.h"
    header.write_text("#ifndef DSP_H\n#define DSP_H\n" + _TYPEDEFS +
                      "typedef enum { DSP_OK = 0, DSP_ARG = -1, DSP_LEN = -2 } dsp_status;\n" +
                      header.read_text() + "#endif\n")
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors
    (case,), _ = load_case_descriptors(load_all_descriptors)
    generate_test(case, str(tmp_path / "out"), seed=5, cpu="cortex-m55", golden="record",
                  kernel_numerics="bounded")
    return tmp_path / "out" / "BasicMath" / "case_a"


@pytest.mark.parametrize("entry", ["arm_pid_reset_q15", "arm_pid_step_q15"])
def test_struct_value_fields_record_freeze_and_replay(monkeypatch, tmp_path, entry):
    import os
    from helia_core_tester.mutation.host_build import CaseResult, KIND_PASS
    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record import freeze, runner

    case_dir = _pid_fixture(monkeypatch, tmp_path, entry=entry,
                            comparison={"tolerance": 3, "reason": "primary tolerance"})
    source = (case_dir / "case_a_pack.c").read_text()
    assert "HELIA_VALIDATE_OUTPUTS(\n        EXACT_INT,\n        case_a_S_acc_output" in source
    capture = tmp_path / "capture.hctr"
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD", env={**os.environ, runner.CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    tensors = read_capture(capture).tensors
    assert {t.symbol for t in tensors} >= {"case_a_S_state_expected_output", "case_a_S_acc_expected_output",
                                          "case_a_S_counter_expected_output"}
    record = runner.CaseRecord("BasicMath", "case_a", str(case_dir), hk.STATUS_BLOCKING, runner.RECORDED,
                               capture_path=str(capture))
    record = runner.judge(record, CaseResult("case_a", "BasicMath", True, "", kind=KIND_PASS, exit_code=0),
                          capture, runner.F16_HOST_TYPE)
    report = runner.RecordReport(str(tmp_path), {}, "key", "cc", runner.F16_HOST_TYPE, [str(tmp_path / "out")],
                                 cases=[record])
    freeze.freeze_tree(report)
    assert _host_run(tmp_path, case_dir).returncode == 0
    assert _host_run(tmp_path, case_dir, "-DBAD_ENTRY").returncode != 0


@pytest.mark.parametrize("form, message", [
    ("bad_seed", "seed field state needs 3 elements"),
    ("bad_field", "seed field 'missing'"),
    ("bad_dtype", "seed field state needs an array of q15_t"),
    ("bad_count", "scalar field S.acc must have output_count 1"),
    ("bad_array_count", r"output_count 4 of S.state exceeds \[3\]"),
    ("init_void", "returns void, so its status cannot be expected"),
    ("init_missing", "expected_status needs an init function"),
    ("bad_status", "expected_status 'DSP_OK' must be an error status"),
])
def test_bad_struct_15_cases_are_named(monkeypatch, tmp_path, form, message):
    with pytest.raises(PackError, match=f"case_a:.*{message}"):
        _pid_fixture(monkeypatch, tmp_path, params={"form": form})


def test_field_by_field_inline_array_initialisation(monkeypatch, tmp_path):
    import os
    from helia_core_tester.record.runner import CAPTURE_ENV

    case_dir = _pid_fixture(monkeypatch, tmp_path, params={"form": "fields"})
    source = (case_dir / "case_a_pack.c").read_text()
    assert ".state = {     3, 4, 5 }" in source
    assert "memcpy(case_a_S.state, case_a_S_state_seed" in source
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD",
                       env={**os.environ, CAPTURE_ENV: str(tmp_path / "capture.hctr")})
    assert result.returncode == 0, result.stdout + result.stderr


def test_field_by_field_const_array_is_not_reset(monkeypatch, tmp_path):
    import os
    import sys
    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record.freeze import rewrite_golden
    from helia_core_tester.record.runner import CAPTURE_ENV

    this = sys.modules[__name__]
    monkeypatch.setattr(this, "_TYPES", _TYPES + [
        ("array_state", [("fixed", "const q15_t", "[2]"), ("state", "q15_t", "[2]")]),
    ])
    monkeypatch.setattr(this, "_FUNCTIONS", _FUNCTIONS + [
        ("arm_array_state_q15", [("in,out", "S", "array_state *"), ("out", "pDst", "q15_t *")]),
    ])
    monkeypatch.setattr(this, "_KERNELS", '#include "dsp.h"\n'
                        'void arm_array_state_q15(array_state *s, q15_t *out) {\n'
                        '    out[0] = s->fixed[0] + s->state[0]++;\n}\n')
    module = _module("    from helia_core_tester.pack import Instance\n"
                     "    return CaseSpec(arrays={}, output='pDst', output_count=1,\n"
                     "                    instances={'S': Instance(args={'fixed': np.array([3, 4], np.int16),\n"
                     "                                                  'state': np.array([5, 6], np.int16)})})")
    case_dir, source, header = _render(monkeypatch, tmp_path, module=module, entry="arm_array_state_q15")
    assert ".fixed = {     3, 4 }" in source
    assert "memcpy(case_a_S.fixed" not in source
    assert "case_a_S_fixed_initial" not in header
    assert "memcpy(case_a_S.state, case_a_S_state_initial" in source
    header_path = tmp_path / "Include" / "dsp.h"
    header_path.write_text("#ifndef DSP_H\n#define DSP_H\n" + _TYPEDEFS +
                           "typedef enum { DSP_OK = 0, DSP_ARG = -1, DSP_LEN = -2 } dsp_status;\n" +
                           header_path.read_text() + "#endif\n")
    capture = tmp_path / "capture.hctr"
    flags = ("-Werror=discarded-qualifiers",)
    result = _host_run(tmp_path, case_dir, *flags, "-DHCT_RECORD", env={**os.environ, CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    for tensor in read_capture(capture).tensors:
        rewrite_golden(case_dir, tensor)
    path = case_dir / "case_a_pack.c"
    path.write_text(path.read_text().replace("int32_t failures = case_a_test_case_run();",
                                            "int32_t failures = case_a_test_case_run();\n"
                                            "    failures += case_a_test_case_run();"))
    result = _host_run(tmp_path, case_dir, *flags)
    assert result.returncode == 0, result.stdout + result.stderr


def test_field_by_field_scalar_state_is_restored_on_each_call(monkeypatch, tmp_path):
    import os
    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record.freeze import rewrite_golden
    from helia_core_tester.record.runner import CAPTURE_ENV

    case_dir = _pid_fixture(monkeypatch, tmp_path, params={"form": "fields_unseeded"})
    path = case_dir / "case_a_pack.c"
    source = path.read_text()
    assert "case_a_S.acc = 7;" in source
    assert "case_a_S.counter = 9;" in source
    capture = tmp_path / "capture.hctr"
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD", env={**os.environ, CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    for tensor in read_capture(capture).tensors:
        rewrite_golden(case_dir, tensor)
    path.write_text(source.replace("int32_t failures = case_a_test_case_run();",
                                   "int32_t failures = case_a_test_case_run();\n"
                                   "    failures += case_a_test_case_run();"))
    result = _host_run(tmp_path, case_dir)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("form", ["init_error", "init_error_empty"])
@pytest.mark.parametrize("entry", ["arm_pid_reset_q15", "arm_pid_step_q15"])
def test_expected_init_error_is_recorded_without_calling_entry(monkeypatch, tmp_path, form, entry):
    import os
    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record.runner import CAPTURE_ENV

    case_dir = _pid_fixture(monkeypatch, tmp_path, entry=entry, params={"form": form})
    assert f"{entry}(" not in (case_dir / "case_a_pack.c").read_text()
    assert not (case_dir / "case_a.golden_placeholder").exists()
    assert "_expected_output" not in (case_dir / "includes" / "case_a_pack.h").read_text()
    capture = tmp_path / "capture.hctr"
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD", "-DENTRY_MUST_NOT_RUN",
                       env={**os.environ, CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    data = read_capture(capture)
    assert [(s.status, s.expected) for s in data.statuses] == [(-1, -1)]
    assert not data.tensors
    assert _host_run(tmp_path, case_dir, "-DINIT_UNEXPECTED_OK").returncode != 0


def _init_output_fixture(monkeypatch, tmp_path, capacity, *, include_entry=True, init_count=None, second=False):
    import sys

    this = sys.modules[__name__]
    monkeypatch.setattr(this, "_TYPES", _TYPES + [("output_instance", [("data", "q15_t *")])])
    monkeypatch.setattr(this, "_FUNCTIONS", _FUNCTIONS + [
        ("arm_output_init", [("in,out", "S", "output_instance *"), ("out", "buffer", "q15_t *")]),
        ("arm_output_entry", [("in,out", "S", "output_instance *")] +
                             ([("in,out", "T", "output_instance *")] if second else []) +
                             [("out", "pDst", "q15_t *")]),
    ])
    monkeypatch.setattr(this, "_RETURNS", {**_RETURNS, "arm_output_init": "dsp_status"})
    monkeypatch.setattr(this, "_KERNELS", '''
#include "dsp.h"
#include <stdlib.h>
dsp_status arm_output_init(output_instance *s, q15_t *buffer) {
    s->data = buffer;
#ifdef OVERRUN_INIT
    buffer[2] = 9;
#else
    buffer[0] = 9;
#endif
    return DSP_ARG;
}
''' + ("void arm_output_entry(output_instance *s, output_instance *t, q15_t *pDst) "
       "{ (void)s; (void)t; (void)pDst; abort(); }\n" if second else
       "void arm_output_entry(output_instance *s, q15_t *pDst) { (void)s; (void)pDst; abort(); }\n"))
    outputs = {"pDst": 3} if include_entry else {}
    if init_count is not None:
        outputs["S.data"] = init_count
    if second:
        outputs["T.data"] = 2
    module = _module("    from helia_core_tester.pack import Instance, Output\n"
                     "    return CaseSpec(arrays={}, instances={'S': Instance(init='arm_output_init',\n"
                     "                    args={'buffer': Output('data')}, expected_status='DSP_ARG')"
                     + (", 'T': Instance(args={'data': Output()})" if second else "") + "},\n"
                     f"                    outputs={outputs!r},\n"
                     f"                    output_capacities={capacity!r})\n")
    profile = _library(tmp_path, descriptors={"BasicMath/a.yaml": _doc("case_a", "arm_output_entry")},
                       modules={"basic": module})
    header = tmp_path / "Include" / "dsp.h"
    header.write_text("#ifndef DSP_H\n#define DSP_H\n" + _TYPEDEFS +
                      "typedef enum { DSP_OK = 0, DSP_ARG = -1, DSP_LEN = -2 } dsp_status;\n" +
                      header.read_text() + "#endif\n")
    _use(monkeypatch, profile)
    from helia_core_tester.generation.io.descriptors import load_all_descriptors
    from helia_core_tester.generation.test_ops import generate_test
    (case,), _ = load_case_descriptors(load_all_descriptors)
    generate_test(case, str(tmp_path / "out"), seed=5, cpu="cortex-m55", golden="record",
                  kernel_numerics="bounded")
    return tmp_path / "out" / "BasicMath" / "case_a"


@pytest.mark.parametrize("init_count", [None, 2])
def test_failing_init_output_needs_explicit_capacity(monkeypatch, tmp_path, init_count):
    with pytest.raises(PackError, match=r"case_a:.*buffer.*capacity"):
        _init_output_fixture(monkeypatch, tmp_path, {}, init_count=init_count)


@pytest.mark.parametrize("init_count", [None, 2])
def test_failing_init_and_entry_outputs_are_guarded_but_unrecorded(monkeypatch, tmp_path, init_count):
    import os
    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record.runner import CAPTURE_ENV

    case_dir = _init_output_fixture(monkeypatch, tmp_path, {"S.data": 2, "pDst": 4}, init_count=init_count)
    source = (case_dir / "case_a_pack.c").read_text()
    assert "HELIA_GUARD_CHECK(case_a_S_data_output" in source
    assert "HELIA_GUARD_CHECK(case_a_pDst_output" in source
    assert "arm_output_entry(" not in source
    assert "_expected_output" not in (case_dir / "includes" / "case_a_pack.h").read_text()
    capture = tmp_path / "capture.hctr"
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD", env={**os.environ, CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    data = read_capture(capture)
    assert [(s.status, s.expected) for s in data.statuses] == [(-1, -1)]
    assert not data.tensors
    assert _host_run(tmp_path, case_dir, "-DOVERRUN_INIT").returncode != 0


@pytest.mark.parametrize("capacity", [-1, True, 1.5])
def test_failing_init_output_rejects_bad_capacity(monkeypatch, tmp_path, capacity):
    with pytest.raises(PackError, match=r"case_a:.*buffer.*capacity"):
        _init_output_fixture(monkeypatch, tmp_path, {"S.data": capacity})


def test_failing_init_zero_capacity_detects_write(monkeypatch, tmp_path):
    case_dir = _init_output_fixture(monkeypatch, tmp_path, {"S.data": 0}, include_entry=False)
    assert _host_run(tmp_path, case_dir).returncode != 0


def test_failing_init_skips_field_by_field_instance_output(monkeypatch, tmp_path):
    import os
    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record.runner import CAPTURE_ENV

    case_dir = _init_output_fixture(monkeypatch, tmp_path, {"S.data": 2}, second=True)
    source = (case_dir / "case_a_pack.c").read_text()
    assert "HELIA_GUARD_CHECK(case_a_T_data_output" in source
    capture = tmp_path / "capture.hctr"
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD", env={**os.environ, CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    assert not read_capture(capture).tensors


def _capacity_fixture(monkeypatch, tmp_path, *, capacity=None):
    import sys
    this = sys.modules[__name__]
    original = "golden=None if g is None else np.array(g, dtype=np.int16))"
    module = _STATUS.replace(original, "golden=None if g is None else np.array(g, dtype=np.int16), "
                             f"output_capacities={capacity if capacity is not None else {'pOut': 3}!r})")
    assert module != _STATUS
    monkeypatch.setattr(this, "_STATUS", module)
    monkeypatch.setattr(this, "_KERNELS", _KERNELS.replace(
        "        return DSP_ARG;",
        """#ifdef WRITE_TAIL
        pOut[1] = (q15_t)calls;
        pOut[2] = 17;
#endif
#ifdef CAPACITY_OVERRUN
        pOut[3] = 99;
#endif
        return DSP_ARG;"""))
    return _status_render(monkeypatch, tmp_path, expected_status="DSP_ARG", status_outputs="compared",
                          golden="record")


@pytest.mark.parametrize("flags", [(), ("-DWRITE_TAIL",)])
def test_output_capacity_allows_uncompared_tail_under_error(monkeypatch, tmp_path, flags):
    import os
    from helia_core_tester.record.capture import read_capture
    from helia_core_tester.record.freeze import rewrite_golden
    from helia_core_tester.record.runner import CAPTURE_ENV

    case_dir, _, _ = _capacity_fixture(monkeypatch, tmp_path)
    capture = tmp_path / "capture.hctr"
    result = _host_run(tmp_path, case_dir, "-DHCT_RECORD", *flags, env={**os.environ, CAPTURE_ENV: str(capture)})
    assert result.returncode == 0, result.stdout + result.stderr
    tensors = read_capture(capture).tensors
    assert len(tensors) == 1 and tensors[0].actual.tolist() == [0]
    rewrite_golden(case_dir, tensors[0])
    assert _host_run(tmp_path, case_dir, *flags).returncode == 0
    assert _host_run(tmp_path, case_dir, "-DCAPACITY_OVERRUN").returncode != 0


@pytest.mark.parametrize("capacity", [{"pOut": 0}, {"pOut": True}, {"other": 2}, {"pOut": -1}])
def test_bad_output_capacity_is_named(monkeypatch, tmp_path, capacity):
    with pytest.raises(PackError, match="case_a:.*output[ _]capacit"):
        _capacity_fixture(monkeypatch, tmp_path, capacity=capacity)


def test_single_output_capacity_guards_allocation_not_comparison(monkeypatch, tmp_path):
    import sys
    this = sys.modules[__name__]
    original = "golden=None if g is None else np.array(g, dtype=np.int16))"
    monkeypatch.setattr(this, "_STATUS", _STATUS.replace(
        original, "golden=None if g is None else np.array(g, dtype=np.int16), output_capacities={'pOut': 3})"))
    monkeypatch.setattr(this, "_KERNELS", _KERNELS.replace(
        "    *pOut = in;", """    *pOut = in;
    pOut[1] = 4;
    pOut[2] = 5;
#ifdef CAPACITY_OVERRUN
    pOut[3] = 6;
#endif"""))
    case_dir, _, _ = _status_render(monkeypatch, tmp_path, params={"x": 1, "golden": [1]})
    assert _host_run(tmp_path, case_dir).returncode == 0
    assert _host_run(tmp_path, case_dir, "-DCAPACITY_OVERRUN").returncode != 0


def test_struct_pointer_output_capacity_is_allocated_separately(monkeypatch, tmp_path):
    module = _MAT.replace(
        "return CaseSpec(arrays={}, outputs=outputs, scalars={}, instances=instances)",
        "return CaseSpec(arrays={}, outputs=outputs, scalars={}, instances=instances, "
        "output_capacities={'pDst.pData': 6})")
    assert module != _MAT
    _, source, _ = _render(monkeypatch, tmp_path, module=module, entry="arm_mat_add_f32")
    assert "float32_t body[6];" in source
    assert "#define CASE_A_PDST_PDATA_OUTPUT_SIZE (4)" in source


_PACK_BLOCK = "pack:\n  api: \"1.0\"\n  descriptors: descriptors\n  modules: [basic]\n"


def _generate_on(monkeypatch, tmp_path, cpu: str, build: str) -> dict:
    from helia_core_tester.generation import test_ops

    (tmp_path / "CMakeLists.txt").write_text("add_library(dsplib STATIC probe.c)\n")
    profile = _library(tmp_path, pack=_PACK_BLOCK + build, descriptors={
        "BasicMath/a.yaml": _doc("add_f32", "arm_add_f32") + "---\n" + _doc("mix_f16", "arm_mix16_f32")})
    _use(monkeypatch, profile)
    monkeypatch.setattr(test_ops, "find_repo_root", lambda: tmp_path)

    def fake_generate(desc, out_dir, **_):
        case_dir = Path(out_dir) / desc["_family"] / desc["name"]
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "CMakeLists.txt").write_text("")
        (case_dir / f"{desc['name']}.c").write_text("")

    monkeypatch.setattr(test_ops, "generate_test", fake_generate)
    out = tmp_path / "gen" / cpu
    test_ops.test_generation({"cpu": cpu, "suite": "float", "float_precision": "both", "seed": 7,
                              "generated_tests_dir": str(out)})
    return json.loads((out / "manifest.json").read_text())


_REMOVE_F16 = "build:\n  target: dsplib\n  cpu_removed_capabilities: {cortex-m55-dsp: [fp16_execution]}\n"


def test_a_capability_the_profile_removes_skips_its_cases_on_that_cpu(monkeypatch, tmp_path) -> None:
    manifest = _generate_on(monkeypatch, tmp_path, "cortex-m55-dsp", _REMOVE_F16)
    assert [t["name"] for t in manifest["tests"]] == ["add_f32"]
    (skip,) = manifest["skipped"]
    assert (skip["name"], skip["status"]) == ("mix_f16", "skipped_capability")
    assert skip["missing_capabilities"] == ["fp16_execution"]
    assert skip["removed_by_library"] == ["fp16_execution"]


@pytest.mark.parametrize("cpu, build", [
    ("cortex-m55", _REMOVE_F16),
    ("cortex-m55-dsp", "build:\n  target: dsplib\n"),
])
def test_a_cpu_the_profile_does_not_remove_from_keeps_its_cases(monkeypatch, tmp_path, cpu, build) -> None:
    manifest = _generate_on(monkeypatch, tmp_path, cpu, build)
    assert sorted(t["name"] for t in manifest["tests"]) == ["add_f32", "mix_f16"]
    assert manifest["skipped"] == []
