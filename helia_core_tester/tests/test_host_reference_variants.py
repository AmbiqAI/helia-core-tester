"""Host reference variants: a profile's builds for the CPUs whose goldens the plain build cannot give."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from helia_core_tester.core import harness as harness_mod
from helia_core_tester.core import host_reference as hr
from helia_core_tester.core.library import LibraryProfileError, load_profile
from helia_core_tester.generation.reference import host_kernels as hk
from helia_core_tester.record import freeze, parity, runner
from helia_core_tester.tests.test_host_reference import _FAKE_CMAKELISTS, _case, _fake_tree, needs_cmake
from helia_core_tester.tests.test_record_runner import _HEADER, _record_case

_RECIPE = (
    "host_reference:\n  project: Tests/hostref\n  option: NS_CMSIS_NN_HOST_REFERENCE\n"
    "  manifest: ns_cmsis_nn_host_reference.json\n  build_inputs: [Include, Source, Tests/hostref]\n"
)
_VARIANTS = "  variants:\n    lane_order:\n      definitions: {HCT_FAKE_ORDER: lanes}\n      cpus: [cortex-m55]\n"
# 42 from the plain build, 43 from the variant.
_KERNEL = (
    "int32_t hct_kernel(void)\n{\n#ifdef HCT_FAKE_ORDER_SET\n    return 43;\n#else\n"
    "    return HCT_FAKE_REF * 42;\n#endif\n}"
)
_GOOD = {"option": "X", "manifest": "x.json", "build_inputs": ["CMakeLists.txt"]}


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(harness_mod.PROFILE_ENV, raising=False)
    monkeypatch.setattr(harness_mod, "_REGISTERED", {})
    harness_mod._library_of_root.cache_clear()
    harness_mod._profile_file.cache_clear()
    yield
    harness_mod._library_of_root.cache_clear()
    harness_mod._profile_file.cache_clear()


def _tree(tmp_path: Path, variants: str = _VARIANTS, acknowledge: bool = True, claim_when_plain: bool = False) -> Path:
    """A checkout whose host reference project takes HCT_FAKE_ORDER and says so in its manifest."""
    tree = _fake_tree(tmp_path, kernel=_KERNEL)
    (tree / "Include" / "arm_nnfunctions.h").write_text(_HEADER)
    project = tree / "Tests" / "hostref"
    project.mkdir(parents=True)
    taken = 'set(taken "")\n'
    if acknowledge:
        taken += 'if(HCT_FAKE_ORDER)\n  set(taken "\\"HCT_FAKE_ORDER\\": \\"${HCT_FAKE_ORDER}\\"")\nendif()\n'
    if claim_when_plain:
        taken += 'if(NOT HCT_FAKE_ORDER)\n  set(taken "\\"HCT_FAKE_ORDER\\": \\"lanes\\"")\nendif()\n'
    text = (
        _FAKE_CMAKELISTS.replace("${CMAKE_CURRENT_SOURCE_DIR}", "${HCT_ROOT}")
        .replace("@CMAKE_CURRENT_SOURCE_DIR@", "@HCT_ROOT@")
        .replace("project(fake_kernels C)",
                 'project(fake_kernels C)\nget_filename_component(HCT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)\n'
                 + taken)
        .replace("target_compile_definitions(cmsis-nn PUBLIC HCT_FAKE_REF=1)",
                 "target_compile_definitions(cmsis-nn PUBLIC HCT_FAKE_REF=1)\n"
                 "if(HCT_FAKE_ORDER)\n  target_compile_definitions(cmsis-nn PRIVATE HCT_FAKE_ORDER_SET=1)\nendif()")
        .replace('"float16_type": "_Float16",', '"float16_type": "_Float16",\n  "reference_definitions": {@taken@},')
    )
    assert "HCT_FAKE_ORDER_SET" in text and "reference_definitions" in text
    (project / "CMakeLists.txt").write_text(text)
    (tree / "CMakeLists.txt").write_text("project(no_host_reference C)\n")
    (tree / "hct-library.yaml").write_text(
        "schema: hct/library-profile/1\nlibrary: ns-cmsis-nn\n" + _RECIPE + variants, encoding="utf-8")
    return tree


def _recipe(tree: Path) -> hr.HostReferenceRecipe:
    return load_profile(tree / "hct-library.yaml").host_reference


def test_a_profile_names_the_cpus_of_each_variant(tmp_path) -> None:
    recipe = _recipe(_tree(tmp_path, variants=(
        "  variants:\n"
        "    zeta: {definitions: {B: '2', A: '1'}, cpus: [m4]}\n"
        "    lane_order: {definitions: {HCT_FAKE_ORDER: lanes}, cpus: [m55, cortex-m55-dsp]}\n")))
    assert [v.name for v in recipe.variants] == ["lane_order", "zeta"]
    assert recipe.variants[0].cpus == ("cortex-m55", "cortex-m55-dsp")
    assert recipe.variants[1].definitions == (("A", "1"), ("B", "2"))
    assert recipe.variant == "" and recipe.definitions == ()
    assert recipe.variant_for("cortex-m55") == "lane_order"
    assert recipe.variant_for("M55") == "lane_order"
    assert recipe.variant_for("cortex-m55-dsp") == "lane_order"
    assert recipe.variant_for("cortex-m4") == "zeta"
    assert recipe.variant_for("cortex-m0") == ""
    assert recipe.variant_for("not-a-cpu") == ""
    assert recipe.variant_for(None) == ""


def test_a_recipe_without_variants_takes_the_plain_build_for_every_cpu(tmp_path) -> None:
    recipe = _recipe(_tree(tmp_path, variants=""))
    assert recipe.variants == ()
    assert recipe.variant_for("cortex-m55") == ""
    assert recipe.select("") == recipe


def test_select_gives_the_variant_build_and_refuses_an_unknown_one(tmp_path) -> None:
    recipe = _recipe(_tree(tmp_path))
    chosen = recipe.select("lane_order")
    assert (chosen.variant, chosen.definitions) == ("lane_order", (("HCT_FAKE_ORDER", "lanes"),))
    assert chosen.select("") == recipe
    with pytest.raises(hr.HostReferenceError, match=r"no host reference variant 'helium' \(the profile names: lane_order\)"):
        recipe.select("helium")
    with pytest.raises(hr.HostReferenceError, match=r"the profile names: none"):
        hr.parse_recipe("x", dict(_GOOD), "where").select("lane_order")


@pytest.mark.parametrize("variants, said", [
    ([], "must map 1 to 8 variant names"),
    ({}, "must map 1 to 8 variant names"),
    ({f"v{i}": {"definitions": {"A": str(i)}, "cpus": ["m0"]} for i in range(9)}, "must map 1 to 8 variant names"),
    ({"Lane": {"definitions": {"A": "1"}, "cpus": ["m55"]}}, "'Lane' is not a variant name"),
    ({"1a": {"definitions": {"A": "1"}, "cpus": ["m55"]}}, "'1a' is not a variant name"),
    ({3: {"definitions": {"A": "1"}, "cpus": ["m55"]}}, "3 is not a variant name"),
    ({"a": ["m55"]}, "must be a mapping with 'definitions' and 'cpus'"),
    ({"a": {"definitions": {"A": "1"}, "cpus": ["m55"], "extra": 1}}, "unknown field"),
    ({"a": {"cpus": ["m55"]}}, "definitions must map 1 to 16 cache names"),
    ({"a": {"definitions": {}, "cpus": ["m55"]}}, "definitions must map 1 to 16 cache names"),
    ({"a": {"definitions": ["A=1"], "cpus": ["m55"]}}, "definitions must map 1 to 16 cache names"),
    ({"a": {"definitions": {f"A{i}": "1" for i in range(17)}, "cpus": ["m55"]}}, "definitions must map 1 to 16"),
    ({"a": {"definitions": {"a-b": "1"}, "cpus": ["m55"]}}, "'a-b' is not a CMake cache name"),
    ({"a": {"definitions": {"X": "ON"}, "cpus": ["m55"]}}, "X is the recipe's own option"),
    ({"a": {"definitions": {"CMAKE_C_FLAGS": "-Ofast"}, "cpus": ["m55"]}}, "CMAKE_C_FLAGS is CMake's own"),
    ({"a": {"definitions": {"CMAKE_C_COMPILER": "gcc"}, "cpus": ["m55"]}}, "CMAKE_C_COMPILER is CMake's own"),
    ({"a": {"definitions": {"A": 1}, "cpus": ["m55"]}}, "A = 1 must be a string"),
    ({"a": {"definitions": {"A": True}, "cpus": ["m55"]}}, "A = True must be a string"),
    ({"a": {"definitions": {"A": ""}, "cpus": ["m55"]}}, "A = '' must be a string"),
    ({"a": {"definitions": {"A": "1;-DB=2"}, "cpus": ["m55"]}}, "must be a string of 1 to 64"),
    ({"a": {"definitions": {"A": "a b"}, "cpus": ["m55"]}}, "must be a string of 1 to 64"),
    ({"a": {"definitions": {"A": "$ENV{HOME}"}, "cpus": ["m55"]}}, "must be a string of 1 to 64"),
    ({"a": {"definitions": {"A": "x" * 65}, "cpus": ["m55"]}}, "must be a string of 1 to 64"),
    # A YAML block scalar ends in a newline, which '$' alone would accept.
    ({"a": {"definitions": {"A": "lanes\n"}, "cpus": ["m55"]}}, "must be a string of 1 to 64"),
    ({"a": {"definitions": {"A": "x" * 64 + "\n"}, "cpus": ["m55"]}}, "must be a string of 1 to 64"),
    ({"a": {"definitions": {"A\n": "1"}, "cpus": ["m55"]}}, "is not a CMake cache name"),
    ({"a\n": {"definitions": {"A": "1"}, "cpus": ["m55"]}}, "is not a variant name"),
    ({"a": {"definitions": {"A": "1"}}}, "cpus must list at least one CPU"),
    ({"a": {"definitions": {"A": "1"}, "cpus": []}}, "cpus must list at least one CPU"),
    ({"a": {"definitions": {"A": "1"}, "cpus": "m55"}}, "cpus must list at least one CPU"),
    ({"a": {"definitions": {"A": "1"}, "cpus": ["cortex-a53"]}}, "'cortex-a53' is not a CPU hct builds for"),
    ({"a": {"definitions": {"A": "1"}, "cpus": [55]}}, "55 is not a CPU hct builds for"),
    ({"a": {"definitions": {"A": "1"}, "cpus": ["m55", "cortex-m55"]}}, "cortex-m55 is already recorded from this variant"),
    ({"a": {"definitions": {"A": "1"}, "cpus": ["m55"]}, "b": {"definitions": {"A": "2"}, "cpus": ["cortex-m55"]}},
     "cortex-m55 is already recorded from 'a'"),
    ({"a": {"definitions": {"A": "1"}, "cpus": ["m55"]}, "b": {"definitions": {"A": "1"}, "cpus": ["m4"]}},
     "the same definitions as 'a'"),
])
def test_parse_recipe_refuses_a_bad_variants_block(variants, said) -> None:
    with pytest.raises(hr.HostReferenceError, match=said):
        hr.parse_recipe("x", {**_GOOD, "variants": variants}, "where")


@pytest.mark.parametrize("variants, said", [
    ("  variants: {}\n", "host_reference/variants"),
    ("  variants:\n    Lane: {definitions: {A: '1'}, cpus: [m55]}\n", "host_reference/variants"),
    ("  variants:\n    a: {definitions: {A: '1'}}\n", "'cpus' is a required property"),
    ("  variants:\n    a: {cpus: [m55]}\n", "'definitions' is a required property"),
    ("  variants:\n    a: {definitions: {A: 1}, cpus: [m55]}\n", "host_reference/variants/a/definitions/A"),
    ("  variants:\n    a: {definitions: {A: 'x y'}, cpus: [m55]}\n", "host_reference/variants/a/definitions/A"),
    ("  variants:\n    a:\n      definitions:\n        A: |\n          lanes\n      cpus: [m55]\n",
     "must be a string of 1 to 64"),
    ("  variants:\n    a: {definitions: {A: '1'}, cpus: [m55], more: 1}\n", "Additional properties are not allowed"),
    ("  variants:\n    a: {definitions: {A: '1'}, cpus: [cortex-a53]}\n", "is not a CPU hct builds for"),
    ("  variants:\n    a: {definitions: {NS_CMSIS_NN_HOST_REFERENCE: 'OFF'}, cpus: [m55]}\n", "is the recipe's own option"),
])
def test_the_profile_refuses_a_bad_variants_block(tmp_path, variants, said) -> None:
    tree = _tree(tmp_path, variants=variants)
    with pytest.raises(LibraryProfileError, match=said):
        load_profile(tree / "hct-library.yaml")


def test_the_plain_build_keeps_its_key_and_each_variant_has_its_own(tmp_path) -> None:
    with_variants = _recipe(_tree(tmp_path / "a"))
    tree = with_variants and (tmp_path / "a" / "checkout")
    plain_key = hr.host_reference_key(tree, with_variants, "cc", "cmake")
    without = hr.HostReferenceRecipe(**{**with_variants.__dict__, "variants": ()})
    assert hr.host_reference_key(tree, without, "cc", "cmake") == plain_key
    lanes = hr.host_reference_key(tree, with_variants.select("lane_order"), "cc", "cmake")
    other = hr.HostReferenceRecipe(**{**with_variants.__dict__, "variant": "o", "definitions": (("HCT_FAKE_ORDER", "rows"),)})
    assert len({plain_key, lanes, hr.host_reference_key(tree, other, "cc", "cmake")}) == 3


@pytest.mark.parametrize("taken, said", [
    ([], "'reference_definitions' must be an object"),
    ({"A": 1}, "'reference_definitions' must map names to strings"),
    ({"": "1"}, "'reference_definitions' must map names to strings"),
])
def test_a_manifest_with_bad_reference_definitions_is_refused(tmp_path, taken, said) -> None:
    from helia_core_tester.tests.test_host_reference import _manifest

    with pytest.raises(hr.HostReferenceError, match=said):
        hr.load_manifest(_manifest(tmp_path, reference_definitions=taken))


def test_a_manifest_names_the_definitions_it_took(tmp_path) -> None:
    from helia_core_tester.tests.test_host_reference import _manifest

    assert hr.load_manifest(_manifest(tmp_path)).reference_definitions == ()
    ref = hr.load_manifest(_manifest(tmp_path, reference_definitions={"B": "2", "A": "1"}))
    assert ref.reference_definitions == (("A", "1"), ("B", "2"))


@needs_cmake
def test_the_variant_is_its_own_cached_build(tmp_path) -> None:
    tree = _tree(tmp_path)
    recipe = _recipe(tree)
    cache = tmp_path / "cache"
    plain = hr.ensure_host_reference(tree, recipe, cache_root=cache, jobs=2)
    lanes = hr.ensure_host_reference(tree, recipe.select("lane_order"), cache_root=cache, jobs=2)
    assert plain.key != lanes.key and plain.archive != lanes.archive
    assert plain.reference_definitions == ()
    assert lanes.reference_definitions == (("HCT_FAKE_ORDER", "lanes"),)
    assert sorted(p.parent.name for p in cache.glob("*/complete.json")) == sorted([plain.key, lanes.key])
    again = hr.ensure_host_reference(tree, recipe.select("lane_order"), cache_root=cache, jobs=2)
    assert again.archive == lanes.archive


@needs_cmake
def test_a_project_that_ignores_the_definition_is_refused_and_not_cached(tmp_path) -> None:
    tree = _tree(tmp_path, acknowledge=False)
    recipe = _recipe(tree)
    cache = tmp_path / "cache"
    with pytest.raises(hr.HostReferenceError, match=r"variant definitions \(HCT_FAKE_ORDER=lanes\).*says none"):
        hr.ensure_host_reference(tree, recipe.select("lane_order"), cache_root=cache, jobs=2)
    assert not list(cache.glob("*/complete.json"))
    with pytest.raises(hk.HostCheckError, match="host reference build failed.*'reference_definitions' says none"):
        hk.ensure_host_kernels(tree, "m0", cache_root=tmp_path / "hk", variant="lane_order")
    # The plain build of the same project is still good.
    assert hr.ensure_host_reference(tree, recipe, cache_root=cache, jobs=2).reference_definitions == ()


@needs_cmake
def test_a_plain_build_that_claims_a_variant_is_refused(tmp_path) -> None:
    tree = _tree(tmp_path, claim_when_plain=True)
    cache = tmp_path / "cache"
    with pytest.raises(hr.HostReferenceError, match=r"variant definitions \(none\).*says HCT_FAKE_ORDER=lanes"):
        hr.ensure_host_reference(tree, _recipe(tree), cache_root=cache, jobs=2)
    assert not list(cache.glob("*/complete.json"))


def test_host_kernels_refuse_a_variant_they_cannot_build(tmp_path) -> None:
    tree = _tree(tmp_path)
    with pytest.raises(hk.HostCheckError, match="no host reference variant 'helium'"):
        hk.ensure_host_kernels(tree, "m0", cache_root=tmp_path / "hk", variant="helium")
    with pytest.raises(hk.HostCheckError, match="variant 'lane_order' asked of a dsp build"):
        hk.ensure_host_kernels(tree, "dsp", cache_root=tmp_path / "hk", variant="lane_order")


def test_the_variant_of_a_run_is_the_one_its_cpus_share(tmp_path) -> None:
    tree = _tree(tmp_path)
    assert hk.reference_variant_of(tree, ["cortex-m55", "m55"]) == "lane_order"
    assert hk.reference_variant_of(tree, ["cortex-m4", "cortex-m0", None]) == ""
    assert hk.reference_variant_of(tree, []) == ""
    assert hk.reference_variant_of(tree, ["cortex-m55"], mode="dsp") == ""
    with pytest.raises(hk.HostCheckError, match=r"the plain build: cortex-m4; lane_order: cortex-m55"):
        hk.reference_variant_of(tree, ["cortex-m55", "cortex-m4"])
    with pytest.raises(hk.HostCheckError, match=r"the plain build: an unnamed CPU; lane_order: cortex-m55"):
        hk.reference_variant_of(tree, ["cortex-m55", None])
    assert hk.reference_variant_of(_tree(tmp_path / "plain", variants=""), ["cortex-m55", "cortex-m4"]) == ""


@needs_cmake
def test_goldens_are_recorded_from_the_variant_of_the_cases_cpu(tmp_path) -> None:
    tree = _tree(tmp_path)
    m55 = tmp_path / "generated" / "cortex-m55"
    m4 = tmp_path / "generated" / "cortex-m4"
    _record_case(m55, "case_lanes", 43)
    _record_case(m55, "case_plain", 42)
    # Checked per element, so it cannot be recorded and keeps its generated golden.
    _record_case(m55, "case_kept", 42, "    HELIA_VALIDATE_FLOAT_BITS(bits[0], bits[0], 0x7f800000u, 0, 0, 20, failures);\n")
    _record_case(m4, "case_lanes", 43)
    _record_case(m4, "case_plain", 42)

    on_m55 = runner.run_record([m55], tree, cache_root=tmp_path / "hk", work_dir=tmp_path / "work55", jobs=2)
    verdicts = {c.name: c.verdict for c in on_m55.cases if c.outcome == runner.RECORDED}
    assert on_m55.reference_variant == "lane_order" and on_m55.to_json()["reference_variant"] == "lane_order"
    assert verdicts == {"case_lanes": parity.IDENTICAL, "case_plain": parity.MISMATCH}
    assert {c.name: c.outcome for c in on_m55.cases}["case_kept"] == runner.NOT_RECORDABLE

    on_m4 = runner.run_record([m4], tree, cache_root=tmp_path / "hk", work_dir=tmp_path / "work4", jobs=2)
    verdicts = {c.name: c.verdict for c in on_m4.cases}
    assert on_m4.reference_variant == "" and on_m4.to_json()["reference_variant"] == ""
    assert verdicts == {"case_lanes": parity.MISMATCH, "case_plain": parity.IDENTICAL}
    assert on_m4.library_key != on_m55.library_key

    with pytest.raises(hk.HostCheckError, match="the cases take different host reference variants"):
        runner.run_record([m55, m4], tree, cache_root=tmp_path / "hk", work_dir=tmp_path / "work", jobs=2)

    # The sidecar and the freeze report name the variant; the plain build's sidecar is as it was.
    frozen55 = freeze.freeze_tree(on_m55)
    frozen4 = freeze.freeze_tree(on_m4)
    side55 = json.loads((m55 / "Fam" / "case_plain" / "case_plain.golden.json").read_text())
    side4 = json.loads((m4 / "Fam" / "case_lanes" / "case_lanes.golden.json").read_text())
    assert (side55["source"], side55["reference_variant"]) == (freeze.SOURCE_RECORD, "lane_order")
    assert "reference_variant" not in side4
    # A case that kept its generated golden did not take it from the variant, and its sidecar does not say so.
    kept = json.loads((m55 / "Fam" / "case_kept" / "case_kept.golden.json").read_text())
    assert kept["source"] == freeze.SOURCE_GENERATED and "reference_variant" not in kept
    assert frozen55.to_json()["library"]["reference_variant"] == "lane_order"
    assert frozen4.to_json()["library"]["reference_variant"] == ""
    # The rewritten golden is the variant's value, and a second record of it is identical.
    again = runner.run_record([m55], tree, cache_root=tmp_path / "hk", work_dir=tmp_path / "work55b", jobs=2)
    assert {c.name: c.verdict for c in again.cases if c.outcome == runner.RECORDED} == {
        "case_lanes": parity.IDENTICAL, "case_plain": parity.IDENTICAL}


@needs_cmake
def test_host_check_runs_a_cpus_cases_against_its_variant(tmp_path) -> None:
    tree = _tree(tmp_path)
    m55 = tmp_path / "generated" / "cortex-m55"
    m4 = tmp_path / "generated" / "cortex-m4"
    _case(m55, "kernel_lanes", "hct_kernel() == 43")
    _case(m4, "kernel_plain", "hct_kernel() == 42")
    on_m55 = hk.run_host_check([m55], tree, mode="m0", cache_root=tmp_path / "hk", jobs=2)
    assert (on_m55.reference_variant, on_m55.total, on_m55.passed) == ("lane_order", 1, 1)
    assert on_m55.to_json()["reference_variant"] == "lane_order"
    on_m4 = hk.run_host_check([m4], tree, mode="m0", cache_root=tmp_path / "hk", jobs=2)
    assert (on_m4.reference_variant, on_m4.total, on_m4.passed) == ("", 1, 1)
    with pytest.raises(hk.HostCheckError, match="the cases take different host reference variants"):
        hk.run_host_check([m55, m4], tree, mode="m0", cache_root=tmp_path / "hk", jobs=2)
