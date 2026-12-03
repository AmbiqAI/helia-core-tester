"""Render a pack case: a pack generator's CaseSpec through hct's generic harness.

The generator returns arrays and scalars by contract parameter name; every one is checked against
the entry's contract (direction, pointer or value, element type, range) before anything is written,
so a pack cannot pass the kernel what its signature does not declare.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from helia_core_tester.generation.ops._shared.base import OperationBase
from helia_core_tester.pack import Buffer, Case, CaseSpec, Instance, Output, PackError, Param
from helia_core_tester.generation.utils.template_context import TemplateContextBuilder
from helia_core_tester.pack.descriptors import (DOUBLE_ELEMENTS, FLOAT_ELEMENTS, FLOAT_SCALARS, INT_SCALARS, INTEGER_SCALARS,
                                                RETURN_OUTPUT,
                                                case_outputs, element_type, inout_pointers, is_pointer,
                                                signature_problem, struct_field_outputs, struct_type, value_return)

STEM = "pack"
# Beside a case whose golden is a placeholder for the recorded one: there is no hct reference to compare with.
PLACEHOLDER_SUFFIX = ".golden_placeholder"

ELEMENT_NUMPY: Dict[str, Any] = {
    "q7_t": np.int8, "int8_t": np.int8, "uint8_t": np.uint8,
    "q15_t": np.int16, "int16_t": np.int16, "uint16_t": np.uint16,
    "q31_t": np.int32, "int32_t": np.int32, "uint32_t": np.uint32,
    "q63_t": np.int64, "int64_t": np.int64,
    "float32_t": np.float32, "float": np.float32, "float16_t": np.float16,
    "float64_t": np.float64, "double": np.float64,
    "int": np.int32,
}
# By-value types: the element types and `int`, which is never an array element.
SCALAR_NUMPY: Dict[str, Any] = {**ELEMENT_NUMPY, "int": np.int32}


def contract_params(function: Any) -> tuple[Param, ...]:
    return tuple(Param(p.name, p.c_type, p.direction, is_pointer(p.c_type), element_type(p.c_type))
                 for p in function.params)


def enum_literal(param: Param, value: Any, where: str, enums: Mapping[str, Any],
                 used: Optional[Dict[str, Any]] = None) -> str:
    """The enumerator a by-value enum parameter is given, by name or by value; it must be one of its type's.
    `used` collects each enumerator written, with its type, so the case can assert its exported value."""
    enum = enums[param.element]
    if isinstance(value, str):
        if enum.value_of(value) is not None:
            if used is not None:
                used[value] = enum
            return value
        other = next((e.name for e in enums.values() if e.value_of(value) is not None), None)
        if other is not None:
            raise PackError(f"{where}: {param.name} is {enum.name}, but {value} is an enumerator of {other}")
        raise PackError(f"{where}: {param.name} = {value!r} is not an enumerator of {enum.name} "
                        f"({', '.join(name for name, _ in enum.enumerators)})")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise PackError(f"{where}: {param.name} ({enum.name}) takes an enumerator name or its integer value, "
                        f"got {value!r}")
    name = enum.name_of(int(value))
    if name is None:
        raise PackError(f"{where}: {param.name} = {int(value)} is not the value of an enumerator of {enum.name} "
                        f"({', '.join(f'{n} = {v}' for n, v in enum.enumerators)})")
    if used is not None:
        used[name] = enum
    return name


def enum_assertions(used: Mapping[str, Any]) -> list:
    """One compile-time check per enumerator a case writes: its value in the header is the export's."""
    from helia_core_tester.generation.harness import StaticAssert

    # Compared as long long: compared in the enum's own type, an unsigned header value equals a negative export.
    return [StaticAssert(f"(long long)({name}) == {enum.value_of(name)}LL",
                         f"{name} is {enum.value_of(name)} in the kernel contract export; the export is stale for "
                         f"{enum.header}") for name, enum in sorted(used.items())]


def scalar_literal(param: Param, value: Any, where: str, enums: Mapping[str, Any] = {},
                   used: Optional[Dict[str, Any]] = None) -> str:
    """A C literal for a by-value parameter, checked against its type."""
    if param.element in enums and not param.pointer:
        return enum_literal(param, value, where, enums, used)
    if param.element in INTEGER_SCALARS | INT_SCALARS:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise PackError(f"{where}: {param.name} ({param.element}) takes an integer, got {value!r}")
        info = np.iinfo(SCALAR_NUMPY[param.element])
        if not info.min <= int(value) <= info.max:
            raise PackError(f"{where}: {param.name} = {int(value)} is outside {param.element} "
                            f"[{info.min}, {info.max}]")
        if param.element.startswith("uint"):
            return f"{int(value)}u"
        return TemplateContextBuilder.format_scalar_as_c_literal(int(value), SCALAR_NUMPY[param.element])
    if param.element in FLOAT_SCALARS:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
            raise PackError(f"{where}: {param.name} ({param.element}) takes a number, got {value!r}")
        try:
            as_float = float(value)
        except OverflowError:
            raise PackError(f"{where}: {param.name} = {value!r} overflows {param.element}") from None
        if not math.isfinite(as_float):
            raise PackError(f"{where}: {param.name} = {value!r}; a non-finite scalar is not supported")
        dtype = ELEMENT_NUMPY[param.element]
        with np.errstate(over="ignore"):
            stored = dtype(value)
        if not math.isfinite(float(stored)):
            raise PackError(f"{where}: {param.name} = {value!r} overflows {param.element}")
        if param.element in DOUBLE_ELEMENTS:
            return TemplateContextBuilder.format_scalar_as_c_literal(stored, np.float64)
        literal = f"{float(stored)!r}f"
        return f"(float16_t){literal}" if param.element == "float16_t" else literal
    raise PackError(f"{where}: {param.name} is {param.c_type}, which pack scalars do not support yet")


class PackCaseGenerator(OperationBase):
    """One hct/descriptor/1 case, built by the pack generator its descriptor resolves to."""

    pack_case = True

    def __init__(self, desc: Dict[str, Any], seed: int = 1, target_cpu: str = "cortex-m55"):
        super().__init__(desc, seed, target_cpu=target_cpu)
        self.golden = "hct_ref"
        self.golden_pending = False

    def render_template(self, template_path: str, context: Dict[str, Any], return_context: bool = False):
        """A pack case renders hct's common templates only, not an operator's from the catalog."""
        from helia_core_tester.core.discovery import find_tester_templates_dir
        from helia_core_tester.generation.ops._shared.base import template_environment

        if not template_path.startswith("common/") or template_path.endswith(".c.j2"):
            raise PackError(f"{self.desc['name']}: a pack case renders through the generic harness, not "
                            f"{template_path}")
        rendered = template_environment(str(find_tester_templates_dir())).get_template(template_path).render(**context)
        return (rendered, dict(context)) if return_context else rendered

    def _build(self, function: Any, params: tuple[Param, ...]) -> CaseSpec:
        from helia_core_tester.pack.loader import current_pack

        pack = current_pack()
        if pack is None:
            raise PackError(f"{self.desc['name']}: a pack case needs the library's pack, and none is loaded")
        generator = pack.registry.generator_for(self.desc["entry"], self.desc["operator"], self.desc["name"])
        case = Case(name=self.desc["name"], entry=function.name, params=params,
                    values=dict(self.desc.get("params") or {}), rng=self.rng, seed=self.seed,
                    target_cpu=self.target_cpu)
        try:
            spec = generator.build(case)
        except PackError:
            raise
        except (Exception, SystemExit) as exc:
            raise PackError(f"{self.desc['name']}: generator {generator.key} ({generator.module}) failed: "
                            f"{type(exc).__name__}: {exc}") from exc
        if not isinstance(spec, CaseSpec):
            raise PackError(f"{self.desc['name']}: generator {generator.key} returned {type(spec).__name__}, "
                            "not a CaseSpec")
        return spec

    def _checked_arrays(self, spec: CaseSpec, params: tuple[Param, ...]) -> Dict[str, np.ndarray]:
        where = self.desc["name"]
        inputs = {p.name: p for p in params if p.pointer and p.direction in ("in", "in,out")
                  and p.element in ELEMENT_NUMPY}
        if set(spec.arrays) != set(inputs):
            raise PackError(f"{where}: arrays {sorted(spec.arrays)} must be exactly the input and in,out pointers "
                            f"{sorted(inputs)}")
        arrays: Dict[str, np.ndarray] = {}
        for name, values in spec.arrays.items():
            param = inputs[name]
            dtype = ELEMENT_NUMPY.get(param.element)
            if dtype is None:
                raise PackError(f"{where}: {name} is {param.c_type}, which pack arrays do not support yet")
            array = np.asarray(values)
            if array.dtype != np.dtype(dtype):
                raise PackError(f"{where}: {name} is {param.element} ({np.dtype(dtype).name}), but the generator "
                                f"gave {array.dtype.name}")
            arrays[name] = np.ascontiguousarray(array.reshape(-1))
        return arrays

    def generate_c_files(self, output_dir: Path) -> None:
        from helia_core_tester.contract.render import load_current_contracts
        from helia_core_tester.core.harness import current_harness
        from helia_core_tester.generation.harness import ArgumentPool, ArrayLiteral, Declaration, HarnessInput
        from helia_core_tester.generation.utils.template_context import TemplateContextBuilder

        name, entry = self.desc["name"], self.desc["entry"]
        function = load_current_contracts().functions.get(entry)
        if function is None:
            raise PackError(f"{name}: entry {entry} is not in the library's contract")
        contracts = load_current_contracts()
        types = contracts.types
        problem = signature_problem(function, types, contracts.enums)
        if problem:
            raise PackError(f"{name}: {problem}")
        decided = [key for key in ("entry_sizer", "autovectorize_declines") if self.desc.get(key)]
        if decided:
            raise PackError(f"{name}: the implementation manifest gives {entry} {', '.join(decided)}, which pack "
                            "cases do not support yet")
        params = contract_params(function)
        spec = self._build(function, params)
        arrays = self._checked_arrays(spec, params)
        outputs = [Param(o, e, "out", True, e) for o, e in case_outputs(function, types)]
        returned = value_return(function)
        structs = {p.name for p in params if struct_type(p.c_type, types) is not None}
        if not isinstance(spec.instances, Mapping) or set(spec.instances) != structs:
            raise PackError(f"{name}: instances {sorted(spec.instances) if isinstance(spec.instances, Mapping) else spec.instances!r} "
                            f"must be exactly {entry}'s struct operands {sorted(structs)}")
        status = current_harness().status
        init_errors = [(key, instance.expected_status) for key, instance in spec.instances.items()
                       if isinstance(instance, Instance) and instance.expected_status is not None]
        if len(init_errors) > 1:
            raise PackError(f"{name}: only one instance can expect an init error")
        if init_errors:
            key, expected = init_errors[0]
            if self.desc.get("expected_status") is not None or self.desc.get("status_outputs") is not None:
                raise PackError(f"{name}: an expected init error cannot be combined with entry status expectations")
            if not isinstance(expected, str) or expected == status.success or expected not in dict(status.codes):
                raise PackError(f"{name}: instance {key} expected_status {expected!r} must be an error status")
            enum = contracts.enums.get(status.type)
            if enum is not None and enum.value_of(expected) is None:
                raise PackError(f"{name}: instance {key} expected_status {expected!r} is not an enumerator of {status.type}")
            self.init_error = (key, expected)
        else:
            self.init_error = None
        inouts = [p for p in params if p.pointer and p.direction == "in,out" and p.name not in structs]
        counts = spec.output_counts(name, allow_empty=self.init_error is not None)
        init_output_names = set()
        skipped_instance_outputs = {}
        if self.init_error:
            instance = spec.instances[self.init_error[0]]
            if isinstance(instance.args, Mapping) and instance.init:
                init_output_names = {f"{self.init_error[0]}.{value.field if value.field is not None else arg}"
                                     for arg, value in instance.args.items() if isinstance(value, Output)}
            for param in params:
                instance = spec.instances.get(param.name)
                if not isinstance(instance, Instance) or not isinstance(instance.args, Mapping):
                    continue
                struct = struct_type(param.c_type, types)
                for arg, value in instance.args.items():
                    if not isinstance(value, Output):
                        continue
                    field_name = value.field if value.field is not None else arg
                    field = next((f for f in struct.fields if f.name == field_name and is_pointer(f.c_type)), None)
                    if field is not None:
                        skipped_instance_outputs[f"{param.name}.{field_name}"] = element_type(field.c_type)
        if (not isinstance(spec.output_capacities, Mapping)
                or not set(spec.output_capacities) <= set(counts) | init_output_names):
            raise PackError(f"{name}: output_capacities must map output names to allocation counts")
        required = {p.name for p in outputs}
        fields = dict(struct_field_outputs(function, types))
        if not (set() if self.init_error else required) <= set(counts) <= (required | {p.name for p in inouts}
                                                                           | set(fields) | set(skipped_instance_outputs)):
            raise PackError(f"{name}: outputs {sorted(counts)} must be exactly {entry}'s output pointers "
                            f"({', '.join(p.name for p in outputs) or 'none'}), and may add its in,out pointers "
                            f"({', '.join(p.name for p in inouts) or 'none'})")
        outputs = [p for p in outputs if p.name in counts]
        outputs += [p for p in inouts if p.name in counts]
        outputs += [Param(k, v, "out", True, v) for k, v in fields.items() if k in counts]
        selected = {p.name for p in outputs}
        outputs += [Param(k, v, "out", True, v) for k, v in skipped_instance_outputs.items()
                    if k in counts and k not in selected]
        if not case_outputs(function, types) and not inout_pointers(function, types):
            suite = self.desc["suite"]
            for output in outputs:
                field_suite = "float" if output.element in FLOAT_ELEMENTS else "int"
                if output.name in fields and field_suite != suite:
                    raise PackError(f"{name}: field {output.name} belongs to {field_suite} suite, "
                                    f"but {entry}'s descriptor belongs to {suite} suite")
        slot_names = [p.name.replace(".", "_") for p in outputs]
        if len(set(slot_names)) != len(slot_names):
            raise PackError(f"{name}: output names collide after struct fields are rendered as C identifiers")
        compared_under_status = self.desc.get("status_outputs") == "compared"
        if compared_under_status and self.desc.get("expected_status") in (None, current_harness().status.success):
            raise PackError(f"{name}: status_outputs compared needs an error expected_status")
        for output in outputs:
            if ELEMENT_NUMPY.get(output.element) is None:
                raise PackError(f"{name}: {output.name} is {output.c_type}, which pack outputs do not support yet")
            value = counts[output.name]
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
                raise PackError(f"{name}: output_count {value!r} of {output.name} is not a non-negative integer")
            capacity = spec.output_capacities.get(output.name, value)
            if (isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer))
                    or capacity < value):
                raise PackError(f"{name}: output capacity {capacity!r} of {output.name} must be an integer "
                                f"at least output_count {value}")
            if output.name == RETURN_OUTPUT and int(value) != 1:
                raise PackError(f"{name}: {entry} returns one {output.element}, so output_count of "
                                f"{RETURN_OUTPUT} is 1, not {value}")
            if output.name == RETURN_OUTPUT and int(capacity) != 1:
                raise PackError(f"{name}: returned value {RETURN_OUTPUT} has capacity 1")
            if output.name in fields and int(capacity) != int(value):
                raise PackError(f"{name}: field {output.name} cannot override its output slot capacity")
            if compared_under_status and int(value) == 0:
                raise PackError(f"{name}: {output.name} has output_count 0, so it must stay untouched, but "
                                f"status_outputs compared compares it under {self.desc['expected_status']}")
        scalars = {p.name: p for p in params if not p.pointer}
        if set(spec.scalars) != set(scalars):
            raise PackError(f"{name}: scalars {sorted(spec.scalars)} must be exactly {entry}'s value parameters "
                            f"{sorted(scalars)}")
        self._enumerators: Dict[str, Any] = {}
        values = {key: scalar_literal(scalars[key], value, name, contracts.enums, self._enumerators)
                  for key, value in spec.scalars.items()}

        goldens: Dict[str, np.ndarray] = {}
        for output in outputs:
            count, out_dtype = int(counts[output.name]), ELEMENT_NUMPY[output.element]
            if self.init_error:
                continue
            raw = spec.golden_of(output.name)
            if raw is None:
                if self.golden != "record":
                    raise PackError(f"{name}: generator gives no golden, so the case's golden comes from the "
                                    "library's host reference build: generate it with --golden record")
                goldens[output.name] = np.zeros(count, dtype=out_dtype)
                self.golden_pending = True
                continue
            golden = np.asarray(raw)
            if golden.dtype != np.dtype(out_dtype):
                raise PackError(f"{name}: golden is {golden.dtype.name}, but {output.name} is {output.element}")
            golden = golden.reshape(-1)
            if golden.size != count:
                raise PackError(f"{name}: golden has {golden.size} elements, output_count is {count}")
            goldens[output.name] = golden
        if self.golden_pending:
            (output_dir / f"{name}{PLACEHOLDER_SUFFIX}").write_text("", encoding="utf-8")
        if len(outputs) > 1 or returned is not None or inouts or structs or compared_under_status:
            self._render_slots(output_dir, function, params, arrays, outputs, counts, goldens, values,
                               dict(spec.instances), spec.output_capacities)
            return
        output = outputs[0]
        out_dtype = ELEMENT_NUMPY[output.element]
        count = int(counts[output.name])
        golden = goldens[output.name]

        builder = TemplateContextBuilder()

        def literal(array: np.ndarray, dtype: Any) -> str:
            return builder.format_array_as_c_literal(array if array.size else np.zeros(1, dtype=dtype))

        header = [Declaration(f"{name}_{param}", inputs_param.element, ArrayLiteral(literal(arrays[param],
                              ELEMENT_NUMPY[inputs_param.element])), array=True)
                  for param, inputs_param in ((p.name, p) for p in params if p.name in arrays)]
        header.append(Declaration(f"{name}_expected_output", output.element, ArrayLiteral(literal(golden, out_dtype)),
                                  array=True, comment="Expected output (golden)"))
        pool = ArgumentPool(
            name=name, values=values, header=header, source=tuple(enum_assertions(self._enumerators)),
            output_param=output.name, output_count=f"({count})",
            inputs=tuple(HarnessInput(p.name, f"arg_{p.name}", f"{name}_{p.name}", ctype=p.element)
                         for p in params if p.name in arrays),
            benchmark=False, scratch_buffer=False,
            output_capacity=(str(max(int(spec.output_capacities[output.name]), 1))
                             if output.name in spec.output_capacities else (None if count > 0 else "1")),
            output_poison=count == 0 and spec.output_capacities.get(output.name, 0) == 0,
            output_untouched=count == 0 and spec.output_capacities.get(output.name, 0) == 0,
        )
        input_elements = [p.element for p in params if p.name in arrays]
        context: Dict[str, Any] = {
            "name": name,
            "kernel_fn": entry,
            "input_dtype": input_elements[0] if input_elements else output.element,
            "output_dtype": output.element,
            "entry_scratch_bytes": 0,
            "validation_label": entry,
        }
        if "expected_status" in self.desc:
            context["expected_status"] = self.desc["expected_status"]
        self.render_harness_case(
            output_dir, stem=STEM, context=context, pool=pool, validation_key=f"pack/{self.desc['operator']}",
            label=entry, operator=str(self.desc["operator"]), sidecar=False,
        )

    def _render_slots(self, output_dir: Path, function: Any, params: tuple[Param, ...], arrays: Dict[str, np.ndarray],
                      outputs: list, counts: Mapping[str, Any], goldens: Mapping[str, np.ndarray],
                      values: Dict[str, str], instances: Mapping[str, Any],
                      capacities: Mapping[str, int]) -> None:
        """Several outputs: one harness slot per output pointer, each with its own type and comparison."""
        from helia_core_tester.generation.harness import (ArgumentPool, ArrayLiteral, Declaration, GuardedBuffer,
                                                          HarnessInput, OutputSlot, StaticAssert)
        from helia_core_tester.generation.io.dtypes import default_comparison_for_dtype
        from helia_core_tester.contract.render import load_current_contracts
        from helia_core_tester.pack.descriptors import FIELD_ELEMENT_DTYPES, primary_output

        name, entry = self.desc["name"], self.desc["entry"]
        builder = TemplateContextBuilder()

        def literal(array: np.ndarray, dtype: Any) -> str:
            return builder.format_array_as_c_literal(array if array.size else np.zeros(1, dtype=dtype))

        header = [Declaration(f"{name}_{p.name}", p.element, ArrayLiteral(literal(arrays[p.name], ELEMENT_NUMPY[p.element])),
                              array=True) for p in params if p.name in arrays]
        compared = {p.name for p in outputs}
        guarded, pre_call, post_call, arm, check = [], [], [], [], []
        source: list = []
        for p in sorted(params, key=lambda p: p.name != (self.init_error[0] if self.init_error else "")):
            if p.name in instances:
                self._render_instance(p, instances[p.name], counts, capacities, header, source, guarded, pre_call, arm,
                                      check, values)
        for p in params:
            if not (p.pointer and p.direction == "in,out") or p.name in instances:
                continue
            size = int(arrays[p.name].size)
            buffer = f"{name}_{p.name}_output" if p.name in compared else f"{name}_{p.name}_buffer"
            if p.name in compared and int(capacities.get(p.name, counts[p.name])) != size:
                raise PackError(f"{name}: in,out {p.name} holds {size} element(s), but output_count is "
                                f"{counts[p.name]}")
            if p.name not in compared:
                guarded.append(GuardedBuffer(buffer, p.element, str(max(size, 1)), label=p.name))
                # An empty buffer's one placeholder element is poisoned and must stay so: it has no capacity.
                arm.append(f"    HELIA_GUARD_ARM({buffer}, {'false' if size else 'true'});")
                check.append(f'    HELIA_GUARD_CHECK({buffer}, "{entry} {p.name}", failures);')
                if not size:
                    check.append(f'    HELIA_GUARD_CHECK_UNTOUCHED({buffer}, "{entry} {p.name}", failures);')
                values[p.name] = buffer
            if size:
                pre_call.append(f"    memcpy({buffer}, {name}_{p.name}, sizeof({name}_{p.name}));")
        primary_name, primary_element = primary_output(function, load_current_contracts().types)
        primary_comparison = dict(self.desc["resolved_comparison"])
        return_into = ""
        slots = []
        for output in outputs:
            slot = f"{name}_{output.name.replace('.', '_')}"
            dtype = FIELD_ELEMENT_DTYPES[output.element]
            same = FIELD_ELEMENT_DTYPES[primary_element] == dtype
            comparison = primary_comparison if same else default_comparison_for_dtype(dtype)
            if output.name in dict(struct_field_outputs(function, load_current_contracts().types)):
                if output.element == "int" and not any(isinstance(item, StaticAssert) and item.condition == "sizeof(int) == 4"
                                                        for item in source):
                    source.append(StaticAssert("sizeof(int) == 4", "pack int fields require 32-bit int"))
                field_name = output.name.split(".", 1)[1]
                param_name = output.name.split(".", 1)[0]
                struct = load_current_contracts().types[next(p.element for p in params if p.name == param_name)]
                field = next(f for f in struct.fields if f.name == field_name)
                count = int(counts[output.name])
                if not field.extent and count != 1:
                    raise PackError(f"{name}: scalar field {output.name} must have output_count 1")
                if field.extent:
                    extent = field.extent.strip()
                    if not extent.startswith("[") or not extent.endswith("]") or not extent[1:-1].isdigit():
                        raise PackError(f"{name}: field {output.name} has unsupported extent {extent!r}")
                    if count > int(extent[1:-1]):
                        raise PackError(f"{name}: output_count {count} of {output.name} exceeds {extent}")
                    post_call.append(f"    memcpy({slot}_output, {name}_{param_name}.{field_name}, "
                                     f"{count} * sizeof({slot}_output[0]));")
                else:
                    post_call.append(f"    {slot}_output[0] = {name}_{param_name}.{field_name};")
                if dtype not in ("FP16", "FP32", "FP64"):
                    comparison = default_comparison_for_dtype(dtype)
            mode = comparison["mode"].upper()
            if not self.init_error:
                header.append(Declaration(f"{slot}_expected_output", output.element,
                                          ArrayLiteral(literal(goldens[output.name], ELEMENT_NUMPY[output.element])),
                                          array=True, comment=f"Expected {output.name} (golden)"))
            slots.append(OutputSlot(slot, int(counts[output.name]), ctype=output.element,
                                    mode=mode,
                                    tolerance=int(comparison["tolerance"]) if mode == "TOLERANT_INT" else None,
                                    atol=float(comparison["atol"]) if mode == "FLOAT" else None,
                                    rtol=float(comparison["rtol"]) if mode == "FLOAT" else None,
                                    capacity=int(capacities[output.name]) if output.name in capacities else None))
            if output.name == RETURN_OUTPUT:
                return_into = f"{slot}_output[0]"
            elif "." not in output.name:
                values[output.name] = f"{slot}_output"
        pool = ArgumentPool(
            name=name, values=values, header=header, source=tuple(source + enum_assertions(self._enumerators)),
            inputs=tuple(HarnessInput(p.name, f"arg_{p.name}", f"{name}_{p.name}", ctype=p.element)
                         for p in params if p.name in arrays and p.direction == "in"),
            benchmark=False, scratch_buffer=False, outputs=tuple(slots), return_into=return_into,
            guarded=tuple(guarded), pre_call="\n".join(pre_call), test_prologue="\n".join(arm),
            post_call="\n".join(post_call), extra_checks="\n".join(check),
            includes=("<string.h>",) if pre_call or post_call else (),
            init_status_only=self.init_error is not None,
            value_post_call=bool(post_call),
        )
        input_elements = [p.element for p in params if p.name in arrays and p.direction == "in"]
        context: Dict[str, Any] = {
            "name": name,
            "kernel_fn": entry,
            "input_dtype": input_elements[0] if input_elements else primary_element,
            "output_dtype": primary_element,
            "entry_scratch_bytes": 0,
            "validation_label": entry,
        }
        if self.desc.get("status_outputs") == "compared":
            context.update(expected_status=self.desc["expected_status"], status_outputs="compared")
        if self.init_error:
            context["expected_status"] = self.init_error[1]
        self.render_harness_case(
            output_dir, stem=STEM, context=context, pool=pool, validation_key=f"pack/{self.desc['operator']}",
            label=entry, operator=str(self.desc["operator"]), sidecar=False,
        )

    def _render_instance(self, param: Param, instance: Any, counts: Mapping[str, Any],
                         capacities: Mapping[str, int], header: list, source: list,
                         guarded: list, pre_call: list, arm: list, check: list, values: Dict[str, str]) -> None:
        """Declare a struct operand and initialise it: through its init function, or field by field."""
        from helia_core_tester.contract.render import load_current_contracts
        from helia_core_tester.core.harness import current_harness
        from helia_core_tester.generation.harness import ArrayLiteral, Declaration, GuardedBuffer

        name, entry = self.desc["name"], self.desc["entry"]
        contracts = load_current_contracts()
        struct = contracts.types[param.element]
        where = f"{name}: instance {param.name} ({struct.name})"
        if not isinstance(instance, Instance):
            raise PackError(f"{where} is {type(instance).__name__}, not an Instance")
        if not isinstance(instance.args, Mapping):
            raise PackError(f"{where}: args must map names to values")
        if not isinstance(instance.seed, Mapping):
            raise PackError(f"{where}: seed must map fields to values")
        if instance.expected_status is not None and instance.init is None:
            raise PackError(f"{where}: expected_status needs an init function")
        if instance.init is not None and not isinstance(instance.init, str):
            raise PackError(f"{where}: init must name a function")
        variable = f"{name}_{param.name}"
        builder = TemplateContextBuilder()
        used_outputs = set()

        def argument(arg: str, c_type: str, value: Any) -> str:
            element = element_type(c_type)
            label = f"{param.name}.{arg}"
            if isinstance(value, Output):
                field = value.field if value.field is not None else arg
                field_decl = next((f for f in struct.fields if f.name == field), None)
                if field_decl is None:
                    raise PackError(f"{where}: Output() of {arg} names field {field!r}, which {struct.name} lacks")
                if instance.init is None and field != arg:
                    raise PackError(f"{where}: with no init, Output() of field {arg} cannot name field {field!r}")
                pointee = c_type.split("*")[0].split()
                if c_type.count("*") != 1 or "const" in pointee or element != element_type(field_decl.c_type) \
                        or field_decl.c_type.count("*") != 1:
                    raise PackError(f"{where}: Output() of {arg} ({c_type}) must be a writable pointer to the "
                                    f"element of field {field} ({field_decl.c_type})")
                label = f"{param.name}.{field}"
                if self.init_error and self.init_error[0] == param.name and instance.init is not None:
                    if label not in capacities:
                        raise PackError(f"{where}: init argument {arg} is Output(), so {label!r} needs an explicit capacity")
                    capacity = capacities[label]
                    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
                        raise PackError(f"{where}: init argument {arg} has invalid output capacity {capacity!r}")
                    if label not in counts:
                        if label in used_outputs:
                            raise PackError(f"{where}: multiple Output() arguments name {label!r}")
                        buffer = f"{name}_{param.name}_{field}_output"
                        guarded.append(GuardedBuffer(buffer, element, str(max(int(capacity), 1)), label=label))
                        arm.append(f"    HELIA_GUARD_ARM({buffer}, {'false' if capacity else 'true'});")
                        check.append(f'    HELIA_GUARD_CHECK({buffer}, "{entry} {label}", failures);')
                        if not capacity:
                            check.append(f'    HELIA_GUARD_CHECK_UNTOUCHED({buffer}, "{entry} {label}", failures);')
                        used_outputs.add(label)
                        return buffer
                if label not in counts:
                    raise PackError(f"{where}: {arg} is Output(), so outputs must give {label!r} its element count")
                used_outputs.add(label)
                return f"{name}_{param.name}_{field}_output"
            if isinstance(value, Buffer):
                if element not in ELEMENT_NUMPY or not is_pointer(c_type):
                    raise PackError(f"{where}: {arg} is {c_type}, which a Buffer cannot stand for")
                if isinstance(value.count, bool) or not isinstance(value.count, (int, np.integer)) or value.count < 0:
                    raise PackError(f"{where}: Buffer count {value.count!r} of {arg} is not a non-negative integer")
                buffer = f"{name}_{param.name}_{arg}_buffer"
                empty = int(value.count) == 0
                guarded.append(GuardedBuffer(buffer, element, str(max(int(value.count), 1)), label=label))
                # An empty buffer's one-element placeholder is poisoned and must stay untouched.
                arm.append(f"    HELIA_GUARD_ARM({buffer}, {'true' if empty else 'false'});")
                check.append(f'    HELIA_GUARD_CHECK({buffer}, "{entry} {label}", failures);')
                if empty:
                    check.append(f'    HELIA_GUARD_CHECK_UNTOUCHED({buffer}, "{entry} {label}", failures);')
                return buffer
            if isinstance(value, np.ndarray):
                dtype = ELEMENT_NUMPY.get(element)
                if dtype is None or not is_pointer(c_type) or c_type.count("*") != 1:
                    raise PackError(f"{where}: {arg} is {c_type}, which an array cannot stand for")
                if value.dtype != np.dtype(dtype):
                    raise PackError(f"{where}: {arg} is {element} ({np.dtype(dtype).name}), but the generator gave "
                                    f"{value.dtype.name}")
                flat = np.ascontiguousarray(value.reshape(-1))
                writable = "const" not in c_type.split("*")[0].split()
                header.append(Declaration(f"{name}_{param.name}_{arg}", element,
                                          ArrayLiteral(builder.format_array_as_c_literal(
                                              flat if flat.size else np.zeros(1, dtype=dtype))),
                                          storage="static" if writable else "static const", array=True))
                return f"{name}_{param.name}_{arg}"
            if is_pointer(c_type):
                raise PackError(f"{where}: {arg} is {c_type}, so it takes an array, a Buffer or Output(), not {value!r}")
            return scalar_literal(Param(arg, c_type, "in", False, element), value, where, contracts.enums,
                                  self._enumerators)

        if instance.init is not None:
            init = contracts.find(instance.init)
            if init is None:
                raise PackError(f"{where}: init {instance.init!r} is not in the library's contract")
            problem = signature_problem(init, contracts.types, contracts.enums)
            if problem:
                raise PackError(f"{where}: {problem}")
            targets = [p for p in init.params if struct_type(p.c_type, contracts.types) is struct]
            if len(targets) != 1 or "const" in targets[0].c_type.split("*")[0].split():
                raise PackError(f"{where}: {init.name} does not take one writable {struct.name} pointer to initialise")
            others = [p for p in init.params if p is not targets[0]]
            if set(instance.args) != {p.name for p in others}:
                raise PackError(f"{where}: args {sorted(instance.args)} must be exactly {init.name}'s other "
                                f"parameters {sorted(p.name for p in others)}")
            call = ", ".join(f"&{variable}" if p is targets[0] else argument(p.name, p.c_type, instance.args[p.name])
                             for p in init.params)
            status = current_harness().status
            returns = " ".join(init.returns.split())
            source.append(Declaration(variable, struct.name, storage="static"))
            if returns == "void":
                if instance.expected_status is not None:
                    raise PackError(f"{where}: {init.name} returns void, so its status cannot be expected")
                pre_call.append(f"    {init.name}({call});")
            elif returns == status.type:
                if instance.expected_status is not None:
                    pre_call.append(f"    return (int32_t){init.name}({call});")
                else:
                    pre_call.append(f"    {{\n        {status.type} {variable}_status = {init.name}({call});\n"
                                    f"        if ({variable}_status != {status.success}) {{\n"
                                    f"            return (int32_t){variable}_status;\n        }}\n    }}")
            else:
                raise PackError(f"{where}: {init.name} returns {returns}, not void or the status type {status.type}")
        else:
            fields = {f.name: f for f in struct.fields}
            if set(instance.args) != set(fields):
                raise PackError(f"{where}: with no init, args {sorted(instance.args)} must give every field "
                                f"{sorted(fields)}")
            init_values = {}
            for field_name, field_decl in fields.items():
                if field_decl.extent and not is_pointer(field_decl.c_type) and isinstance(instance.args[field_name], np.ndarray):
                    element = element_type(field_decl.c_type)
                    extent = field_decl.extent.strip()
                    array = instance.args[field_name]
                    if (element not in ELEMENT_NUMPY or array.dtype != np.dtype(ELEMENT_NUMPY[element])
                            or not extent.startswith("[") or not extent.endswith("]")
                            or not extent[1:-1].isdigit() or array.size != int(extent[1:-1])):
                        raise PackError(f"{where}: field {field_name} needs an array matching {field_decl.c_type}{extent}")
                    flat = np.ascontiguousarray(array.reshape(-1))
                    literal = builder.format_array_as_c_literal(flat)
                    init_values[f".{field_name}"] = "{ " + literal + " }"
                    if "const" not in field_decl.c_type.split():
                        seed_name = f"{variable}_{field_name}_initial"
                        header.append(Declaration(seed_name, element, ArrayLiteral(literal), array=True))
                        pre_call.append(f"    memcpy({variable}.{field_name}, {seed_name}, sizeof({seed_name}));")
                    continue
                if field_decl.extent or field_decl.c_type.count("*") > 1 or (
                        not is_pointer(field_decl.c_type) and element_type(field_decl.c_type) not in INTEGER_SCALARS | FLOAT_SCALARS | INT_SCALARS
                        and element_type(field_decl.c_type) not in contracts.enums):
                    raise PackError(f"{where}: field {field_name} is {field_decl.c_type}{field_decl.extent}, which "
                                    "a field-by-field instance cannot set; give the instance an init")
                value = argument(field_name, field_decl.c_type, instance.args[field_name])
                init_values[f".{field_name}"] = value
                if (param.direction in ("out", "in,out") and "const" not in param.c_type.split("*")[0].split()
                        and not is_pointer(field_decl.c_type) and "const" not in field_decl.c_type.split()):
                    pre_call.append(f"    {variable}.{field_name} = {value};")
            source.append(Declaration(variable, struct.name, init="{ " + ", ".join(
                f"{key} = {value}" for key, value in init_values.items()) + " }", storage="static"))
        fields = {f.name: f for f in struct.fields}
        for field_name, value in instance.seed.items():
            field_decl = fields.get(field_name)
            if field_decl is None or is_pointer(field_decl.c_type) or "const" in field_decl.c_type.split():
                raise PackError(f"{where}: seed field {field_name!r} must name a writable non-pointer field")
            element = element_type(field_decl.c_type)
            if field_decl.extent:
                extent = field_decl.extent.strip()
                if (not extent.startswith("[") or not extent.endswith("]") or not extent[1:-1].isdigit()
                        or element not in ELEMENT_NUMPY):
                    raise PackError(f"{where}: seed field {field_name} has unsupported type or extent")
                if not isinstance(value, np.ndarray) or value.dtype != np.dtype(ELEMENT_NUMPY[element]):
                    raise PackError(f"{where}: seed field {field_name} needs an array of {element}")
                flat = np.ascontiguousarray(value.reshape(-1))
                if flat.size != int(extent[1:-1]):
                    raise PackError(f"{where}: seed field {field_name} needs {extent[1:-1]} elements, got {flat.size}")
                seed_name = f"{variable}_{field_name}_seed"
                header.append(Declaration(seed_name, element,
                                          ArrayLiteral(builder.format_array_as_c_literal(flat)), array=True))
                pre_call.append(f"    memcpy({variable}.{field_name}, {seed_name}, sizeof({seed_name}));")
            else:
                literal = scalar_literal(Param(field_name, field_decl.c_type, "in", False, element), value, where,
                                         contracts.enums, self._enumerators)
                pre_call.append(f"    {variable}.{field_name} = {literal};")
        value_fields = {f"{param.name}.{f.name}" for f in struct.fields if not is_pointer(f.c_type)}
        unused = {key for key in counts if key.startswith(f"{param.name}.")} - used_outputs - value_fields
        if unused:
            raise PackError(f"{where}: outputs {sorted(unused)} name no Output() argument of the instance")
        values[param.name] = f"&{variable}"
