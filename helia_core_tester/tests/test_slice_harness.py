"""Split and Unpack render through the generic harness (iteration 1b, G15b): a case with several
outputs reached through a pointer array has no `output` local, and the harness guards, checks and
validates each slot, keeping a zero-extent slice untouched."""

from __future__ import annotations

import re

import pytest

from helia_core_tester.generation.harness import ArgumentPool, HarnessError, OutputSlot
from helia_core_tester.generation.ops.ConcatenationFunctions.slices import split_argument_pool, unpack_argument_pool
from helia_core_tester.tests.harness_render import render_pool


def _outputs(sizes):
    return [{"name": f"sp_out_{i}", "expected_output_array": "    1", "size": size} for i, size in enumerate(sizes)]


def split_context(sizes=(4, 4), **overrides) -> dict:
    context = {"name": "sp", "kernel_fn": "arm_split_s8", "input_dims": {"n": 1, "h": 1, "w": 2, "c": 4},
               "input_dims_count": 4, "axis": 3, "num_splits": len(sizes), "split_dims_array": "    2, 2",
               "input_shape_array": "    1, 1, 2, 4", "input_data_array": "    0", "outputs": _outputs(sizes),
               "input_dtype": "int8_t", "output_dtype": "int8_t", "use_batch_harness": False}
    context.update(overrides)
    return context


def _split(context: dict) -> tuple[str, str]:
    return render_pool(context, split_argument_pool(context), stem="split",
                       validation_key="ConcatenationFunctions/split/split.c.j2", label="Split")


def _call(source: str, fn: str) -> list[str]:
    body = re.sub(r"/\*.*?\*/", "", re.search(rf"return {re.escape(fn)}\((.*?)\);", source, flags=re.S).group(1))
    return [a.strip() for a in body.split(",")]


def test_split_reaches_its_outputs_through_a_pointer_array() -> None:
    header, source = _split(split_context())
    assert _call(source, "arm_split_s8") == ["input", "4", "sp_input_shape", "3", "2", "sp_split_dims", "sp_output_ptrs"]
    assert "static int8_t* sp_output_ptrs[] = {\n    sp_out_0_output,\n    sp_out_1_output,\n};" in source
    assert re.search(r"int32_t sp_run\(\n    const int8_t\* __restrict input\n\) \{", source)
    assert "int32_t status = sp_run(sp_input);" in source and "sp_output" not in source.replace("sp_output_ptrs", "")
    for i in (0, 1):
        assert f"#define SP_OUT_{i}_OUTPUT_SIZE (4)" in source
        assert f"static const int8_t sp_out_{i}_expected_output[] = {{\n    1\n}};" in header
        assert f'HELIA_GUARD_ARM(sp_out_{i}_output, false' in source
        assert f'HELIA_GUARD_CHECK(sp_out_{i}_output, "Split sp_out_{i} output", failures);' in source
        assert f"        sp_out_{i}_output,\n        sp_out_{i}_expected_output,\n        SP_OUT_{i}_OUTPUT_SIZE," in source
    assert "HELIA_GUARD_CHECK_UNTOUCHED" not in source and "HELIA_BENCHMARK_MODE" not in source
    assert "static const int32_t sp_split_dims[] = {\n    2, 2\n};" in header and "sp_input_dims" in header


def test_a_zero_extent_slice_keeps_one_element_and_must_stay_untouched() -> None:
    _, source = _split(split_context(sizes=(8, 0)))
    assert "#define SP_OUT_1_OUTPUT_SIZE (0)" in source
    assert "HELIA_GUARD_ARM(sp_out_1_output, true /* zero-extent slice must not be written: poison */);" in source
    assert 'HELIA_GUARD_CHECK_UNTOUCHED(sp_out_1_output, "Split sp_out_1 output", failures);' in source
    assert re.search(r"int8_t body\[1\];[^}]*\} sp_out_1_output_guard;", source)
    assert re.search(r"int8_t body\[SP_OUT_0_OUTPUT_SIZE\];[^}]*\} sp_out_0_output_guard;", source)
    # The empty slot is still validated over zero elements, as the template did.
    assert source.count("HELIA_VALIDATE_OUTPUTS(") == 2


def test_unpack_takes_no_split_dims() -> None:
    context = {"name": "up", "kernel_fn": "arm_unpack_f32", "input_dtype": "float", "output_dtype": "float",
               "input_dims_count": 2, "axis": 0, "num_outputs": 2, "input_shape_array": "    2, 3",
               "input_data_array": "    0.0f", "outputs": [{"name": f"up_out_{i}", "expected_output_array": "    1.0f",
                                                            "size": 3} for i in range(2)],
               "validation_mode": "float", "use_batch_harness": False}
    header, source = render_pool(context, unpack_argument_pool(context), stem="unpack",
                                 validation_key="ConcatenationFunctions/unpack/unpack.c.j2", label="Unpack")
    assert _call(source, "arm_unpack_f32") == ["input", "2", "up_input_shape", "0", "up_output_ptrs"]
    assert "split_dims" not in header and "input_dims" not in header
    assert "static float* up_output_ptrs[] = {" in source


def test_a_slicing_case_needs_a_slice() -> None:
    with pytest.raises(ValueError, match="at least one output slice"):
        split_argument_pool(split_context(sizes=()))


@pytest.mark.parametrize("fields, message", [
    ({"benchmark": True}, "no benchmark, fault or call-list form"),
    ({"calls": ({"axis": "1"},)}, "no benchmark, fault or call-list form"),
    ({"output_poison": True}, "output_poison describes the single output"),
    ({"validation": "    x;"}, "validation describes the single output"),
    ({"outputs": (OutputSlot("a", 1), OutputSlot("a", 2))}, "must be distinct C identifiers"),
    ({"outputs": (OutputSlot("1a", 1),)}, "must be distinct C identifiers"),
    ({"outputs": (OutputSlot("a", -1),)}, "cannot hold a negative element count"),
])
def test_output_slots_are_validated(fields: dict, message: str) -> None:
    pool = ArgumentPool(name="x", values={}, scratch_buffer=False, **{"benchmark": False,
                                                                     "outputs": (OutputSlot("a", 1),), **fields})
    with pytest.raises(HarnessError, match=message):
        pool.validate()


def test_an_output_slot_cannot_collide_with_a_pool_declaration() -> None:
    from helia_core_tester.generation.harness import Declaration

    pool = ArgumentPool(name="x", values={"output_data": "x_ptrs"}, scratch_buffer=False, benchmark=False,
                        outputs=(OutputSlot("a", 1),), header=(Declaration("a_output", "int8_t", "0"),))
    with pytest.raises(HarnessError, match="output slot a collides with the declaration a_output"):
        pool.validate()


@pytest.mark.parametrize("overrides, message", [
    ({"expected_status": "ARM_CMSIS_NN_ARG_ERROR"}, "expected_status ARM_CMSIS_NN_ARG_ERROR is not supported"),
    ({"autovectorize_declines": True}, "do not support an autovectorize decline"),
    ({"nonfinite_mask_array_str": "    1"}, "do not support a nonfinite mask"),
])
def test_output_slots_refuse_contexts_they_cannot_validate(overrides: dict, message: str, tmp_path) -> None:
    from helia_core_tester.generation.ops.ConcatenationFunctions.split import OpSplit

    op = OpSplit({"operator": "Split", "name": "sp", "activation_dtype": "S8",
                  "tensor_dtypes": {"input": "S8", "output": "S8"}}, seed=0, target_cpu="cortex-m55")
    context = split_context(**overrides)
    with pytest.raises(HarnessError, match=message):
        op.render_harness_files(tmp_path, stem="split", context=context, pool=split_argument_pool(context),
                                validation_key="ConcatenationFunctions/split/split.c.j2", label="Split")


def test_output_slots_let_the_pool_supply_the_output_pointer_array() -> None:
    pool = ArgumentPool(name="x", values={"output_data": "x_ptrs"}, scratch_buffer=False, benchmark=False,
                        outputs=(OutputSlot("a", 1),))
    pool.validate()
    with pytest.raises(HarnessError, match="output_data is supplied per call site"):
        ArgumentPool(name="x", values={"output_data": "x_ptrs"}, scratch_buffer=False, benchmark=False).validate()


def _float_slots(**slot) -> tuple[dict, ArgumentPool]:
    import dataclasses

    context = split_context(output_dtype="float64_t", input_dtype="float64_t")
    pool = split_argument_pool(context)
    return context, dataclasses.replace(pool, outputs=tuple(dataclasses.replace(s, **slot) for s in pool.outputs))


def test_a_slot_inheriting_double_keeps_double_tolerances() -> None:
    context, pool = _float_slots(mode="FLOAT", atol=1e-50, rtol=0.0)
    _, source = render_pool(context, pool, stem="split", validation_key="ConcatenationFunctions/split/split.c.j2",
                            label="Split")
    assert source.count("1e-50,") == 2 and "1e-50f" not in source


@pytest.mark.parametrize("mode", ["BOOL", "EXACT_INT", "TOLERANT_INT"])
def test_a_floating_slot_compared_as_integers_or_booleans_is_refused(mode: str) -> None:
    context, pool = _float_slots(mode=mode, tolerance=1 if mode == "TOLERANT_INT" else None)
    with pytest.raises(ValueError, match="output slot 'sp_out_0' .* holds 'float64_t' but is compared with"):
        render_pool(context, pool, stem="split", validation_key="ConcatenationFunctions/split/split.c.j2",
                    label="Split")


def _validations(source: str) -> list[list[str]]:
    import re

    calls = re.findall(r"HELIA_VALIDATE_OUTPUTS\((.*?)\);", source, re.DOTALL)
    return [[arg.strip() for arg in call.split(",")] for call in calls]


def test_an_inheriting_slot_keeps_its_own_bounds() -> None:
    context, pool = _float_slots(mode=None, atol=1e-8, rtol=None)
    _, source = render_pool(context, pool, stem="split", validation_key="ConcatenationFunctions/split/split.c.j2",
                            label="Split")
    calls = _validations(source)
    # atol is the slot's; mode, tolerance and rtol are the case's (FLOAT, 1, 1e-07 for float64).
    assert calls and all(call[0] == "FLOAT" and call[4:7] == ["1", "1e-08", "1e-07"] for call in calls)


def test_integral_float_bounds_render_as_float_literals() -> None:
    import dataclasses

    context = split_context(output_dtype="float32_t", input_dtype="float32_t")
    pool = split_argument_pool(context)
    pool = dataclasses.replace(pool, outputs=tuple(dataclasses.replace(s, mode="FLOAT", atol=0, rtol=1)
                                                   for s in pool.outputs))
    _, source = render_pool(context, pool, stem="split", validation_key="ConcatenationFunctions/split/split.c.j2",
                            label="Split")
    calls = _validations(source)
    assert calls and all(call[5:7] == ["0.0f", "1.0f"] for call in calls)


@pytest.mark.parametrize("slot, message", [
    ({"mode": "TOLERANT_INT", "tolerance": -1}, "tolerance -1 must be a non-negative integer"),
    ({"mode": "TOLERANT_INT", "tolerance": 1.5}, "tolerance 1.5 must be a non-negative integer"),
    ({"mode": "TOLERANT_INT", "tolerance": True}, "tolerance True must be a non-negative integer"),
    ({"mode": "FLOAT", "atol": -1e-6, "rtol": 0.0}, "atol -1e-06 must be a finite non-negative number"),
    ({"mode": "FLOAT", "atol": 0.0, "rtol": float("nan")}, "rtol nan must be a finite non-negative number"),
    ({"mode": "FLOAT", "atol": float("inf"), "rtol": 0.0}, "atol inf must be a finite non-negative number"),
    ({"atol": -0.5}, "atol -0.5 must be a finite non-negative number"),
])
def test_a_slot_bound_must_be_finite_and_non_negative(slot: dict, message: str) -> None:
    pool = ArgumentPool(name="x", values={"output_data": "x_ptrs"}, scratch_buffer=False, benchmark=False,
                        outputs=(OutputSlot("a", 1, **slot),))
    with pytest.raises(HarnessError, match=message):
        pool.validate()
