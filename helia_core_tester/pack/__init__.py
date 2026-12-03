"""The pack API: how a library hands hct the generators of its own tests (``hct.pack``).

A library's profile names its pack (``pack:`` in hct-library.yaml): a directory of committed
descriptors (``hct/descriptor/1``) and the Python modules that turn each descriptor into a case. A
module declares the API version it is written for and registers its generators:

    HCT_PACK_API = "1.0"

    def register(pack):
        pack.generator("basic_math.binary", build_binary, entries=["arm_add_*", "arm_sub_*"])

`build(case)` gets a ``Case`` (the descriptor's entry, its contract parameters, its ``params`` and a
seeded generator) and returns a ``CaseSpec``: an array for every input pointer, the output pointer and
its element count, a value for every scalar, and the golden, or None when the golden is recorded from
the library's host reference build (``generate --golden record``). An entry with several output pointers
(API 1.1) gives ``outputs``, every output pointer's element count, and ``goldens`` in place of ``output``,
``output_count`` and ``golden``. A struct operand (API 1.2) is an ``Instance`` in ``instances``: initialised by a
public init function from its other arguments, or field by field; an argument of it that holds a compared result
is ``Output()``, and its element count is ``outputs["<param>.<field>"]``, keyed by the struct field it initialises.
When the init argument's name differs from that field's, ``Output(field="<field>")`` names the field: an
``arm_mat_init_f32`` argument ``data`` that sets ``pData`` is ``Output(field="pData")``, counted as
``outputs["pDst.pData"]``.
A by-value ``int`` (API 1.3) takes an integer in the 32-bit int range. A by-value enum the contract exports (its
``enums``) takes one of that type's enumerators, by name (``"ARM_SORT_ASCENDING"``) or by integer value; the call is
written with the enumerator's name. A name or value that is not an enumerator of the parameter's own enum is refused.

A case that calls an entry returning the profile's status type may expect another status (API 1.4): its descriptor's
``expected_status`` names the enumerator (one of the profile's codes and, when the contract exports the status enum,
one of its enumerators). By default a call returning that error must leave its outputs untouched: they are poisoned and
checked unwritten. ``status_outputs: compared`` states that the call writes them anyway (``arm_sqrt_q15`` writes 0 for
a negative input and returns ``ARM_MATH_ARGUMENT_ERROR``): each output, several included, is poisoned, the status is
checked, and every output is compared with its golden, which ``generate --golden record`` freezes as usual. The call
runs twice, over two poisons, and a byte that is not the same after both calls fails the case, so a kernel that does
not write an output cannot record the poison as its golden.
``status_outputs`` is refused on an entry that does not return the status type, under a success status, and with an
output whose ``output_count`` is 0, which stays untouched.

API 1.5 adds ``Instance.seed``, a mapping of non-pointer struct fields to initial scalar values or,
for inline arrays, NumPy arrays of the field's element type and extent. Seeds are applied after
initialisation on every call. Field-by-field instances can also initialise inline arrays via ``args``.
Writable struct operands may name non-pointer fields in ``outputs`` as ``<param>.<field>``: scalars
have count one, inline arrays compare a prefix. Integer fields are bit-exact even when the descriptor
uses an integer tolerance. These outputs are copied to ordinary golden slots after the entry call.

``CaseSpec.output_capacities`` optionally maps output names to allocation counts at least as large as
their comparison counts. Guards protect the allocation boundary; the un-compared tail is writable.
``Instance.expected_status`` names an error from its status-returning init: the harness records and
checks that status without calling the entry or recording its skipped outputs.
For example, ``Instance(init="init", args={"data": Output()}, expected_status="BAD")``
requires ``output_capacities={"S.data": 8}`` even if ``S.data`` has no comparison count.
The initializer's buffer and declared entry outputs remain guarded but are not recorded or compared.
For a struct-only entry, selected value fields must all match the descriptor suite's float or
integer class; for example, an integer field cannot be selected when a float field sets the suite.

The version is MAJOR.MINOR. hct runs a pack whose major is its own and whose minor is not newer; a
breaking change bumps the major.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from helia_core_tester.core.errors import ConfigurationError

API_VERSION: Tuple[int, int] = (1, 5)
DESCRIPTOR_SCHEMA = "hct/descriptor/1"

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_ENTRY_PATTERN_RE = re.compile(r"^[A-Za-z_*][A-Za-z0-9_*]*$")
_VERSION_RE = re.compile(r"^([0-9]+)\.([0-9]+)$")


class PackError(ConfigurationError):
    """A pack, its modules or one of its cases cannot be used."""


def api_version_problem(value: Any) -> Optional[str]:
    """Why `value` (MAJOR.MINOR) is not an API version this hct runs, or None."""
    match = _VERSION_RE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return f"API version {value!r} is not MAJOR.MINOR"
    major, minor = int(match.group(1)), int(match.group(2))
    if major != API_VERSION[0] or minor > API_VERSION[1]:
        return (f"API version {value} is not supported: this hct runs {API_VERSION[0]}.0 to "
                f"{API_VERSION[0]}.{API_VERSION[1]}")
    return None


@dataclass(frozen=True)
class Param:
    """One parameter of the entry, as the library's contract declares it."""

    name: str
    c_type: str
    direction: str
    pointer: bool
    element: str


@dataclass(frozen=True)
class Case:
    """What a generator is given for one descriptor."""

    name: str
    entry: str
    params: Tuple[Param, ...]
    values: Mapping[str, Any]
    rng: np.random.Generator
    seed: int
    target_cpu: str

    def param(self, name: str) -> Param:
        for param in self.params:
            if param.name == name:
                return param
        raise PackError(f"{self.name}: {self.entry} has no parameter {name!r}")


@dataclass(frozen=True)
class CaseSpec:
    """One case: every input pointer's array, the output pointer and its element count, every scalar,
    and the golden (None: recorded from the host reference). For several outputs, `outputs` maps every
    output pointer to its element count and `goldens` every output to its golden (None: all recorded).
    `output_capacities` overrides allocation sizes without changing compared lengths."""

    arrays: Mapping[str, np.ndarray]
    output: Optional[str] = None
    output_count: Optional[int] = None
    scalars: Mapping[str, Any] = field(default_factory=dict)
    golden: Optional[np.ndarray] = None
    outputs: Optional[Mapping[str, int]] = None
    goldens: Optional[Mapping[str, np.ndarray]] = None
    instances: Mapping[str, Instance] = field(default_factory=dict)
    output_capacities: Mapping[str, int] = field(default_factory=dict)

    def output_counts(self, where: str, *, allow_empty: bool = False) -> Dict[str, Any]:
        """{output pointer: element count}, from whichever of the two forms the spec uses."""
        single = self.output is not None or self.output_count is not None or self.golden is not None
        if self.outputs is not None:
            if single:
                raise PackError(f"{where}: a CaseSpec gives outputs or output/output_count/golden, not both")
            if not isinstance(self.outputs, Mapping) or (not self.outputs and not allow_empty):
                raise PackError(f"{where}: outputs must map each output pointer to its element count")
            if not all(isinstance(name, str) for name in self.outputs):
                raise PackError(f"{where}: output names must be strings")
            if self.goldens is not None and (not isinstance(self.goldens, Mapping)
                                             or set(self.goldens) != set(self.outputs)):
                raise PackError(f"{where}: goldens must give every output in outputs, or be None")
            return dict(self.outputs)
        if self.goldens is not None:
            raise PackError(f"{where}: goldens go with outputs; a single output gives golden")
        if self.output is None or self.output_count is None:
            raise PackError(f"{where}: a CaseSpec names its output and output_count, or gives outputs")
        if not isinstance(self.output, str):
            raise PackError(f"{where}: output name must be a string")
        return {self.output: self.output_count}

    def golden_of(self, output: str) -> Optional[np.ndarray]:
        return self.golden if self.outputs is None else (None if self.goldens is None else self.goldens[output])


@dataclass(frozen=True)
class Buffer:
    """A writable buffer of `count` zeroed elements: state or scratch the call writes and the case does not
    compare."""

    count: int


@dataclass(frozen=True)
class Output:
    """The buffer an instance argument points to holds a compared result: `outputs["<param>.<field>"]`, where
    `field` is the struct field the argument becomes; it defaults to the argument's own name."""

    field: Optional[str] = None


@dataclass(frozen=True)
class Instance:
    """A struct operand. With `init`, that public function initialises it, given its other parameters by name in
    `args`; without, `args` gives its fields by name. An argument is an array (data the call reads), a Buffer,
    Output() or a scalar. `seed` sets non-pointer fields after init on each run; `expected_status`
    expects an init error and skips the entry."""

    init: Optional[str] = None
    args: Mapping[str, Any] = field(default_factory=dict)
    seed: Mapping[str, Any] = field(default_factory=dict)
    expected_status: Optional[str] = None


Build = Callable[[Case], CaseSpec]
DescriptorSource = Callable[[Any], Mapping[str, Sequence[Mapping[str, Any]]]]


@dataclass(frozen=True)
class Generator:
    key: str
    build: Build
    entries: Tuple[str, ...]
    module: str

    def claims(self, entry: str) -> bool:
        return any(fnmatch.fnmatchcase(entry, pattern) for pattern in self.entries)


class Registry:
    """What a pack module's register() is given; frozen once every module has registered."""

    def __init__(self) -> None:
        self._generators: Dict[str, Generator] = {}
        self._sources: List[Tuple[str, DescriptorSource]] = []
        self._module = "<none>"
        self._frozen = False

    def _check_open(self, what: str) -> None:
        if self._frozen:
            raise PackError(f"{what}: the pack registry is frozen once its modules are loaded")

    def generator(self, key: str, build: Build, *, entries: Iterable[str]) -> None:
        self._check_open(f"generator {key!r}")
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            raise PackError(f"{self._module}: generator key {key!r} is not a dotted identifier")
        if not callable(build):
            raise PackError(f"{self._module}: generator {key!r}: build is not callable")
        if isinstance(entries, str):
            raise PackError(f"{self._module}: generator {key!r}: entries must be a list, not a string")
        patterns = tuple(entries)
        if not patterns:
            raise PackError(f"{self._module}: generator {key!r} claims no entries")
        for pattern in patterns:
            if not isinstance(pattern, str) or not _ENTRY_PATTERN_RE.fullmatch(pattern):
                raise PackError(f"{self._module}: generator {key!r}: entry pattern {pattern!r} is not a C "
                                "identifier with optional *")
        if key in self._generators:
            raise PackError(f"{self._module}: generator {key!r} is already registered by "
                            f"{self._generators[key].module}")
        self._generators[key] = Generator(key, build, patterns, self._module)

    def descriptor_source(self, source: DescriptorSource) -> None:
        self._check_open("descriptor_source")
        if not callable(source):
            raise PackError(f"{self._module}: descriptor_source is not callable")
        self._sources.append((self._module, source))

    @property
    def generators(self) -> Mapping[str, Generator]:
        return dict(self._generators)

    @property
    def sources(self) -> Tuple[Tuple[str, DescriptorSource], ...]:
        return tuple(self._sources)

    def generator_for(self, entry: str, key: Optional[str], where: str) -> Generator:
        if key is not None:
            generator = self._generators.get(key)
            if generator is None:
                raise PackError(f"{where}: no generator {key!r} (the pack has: "
                                f"{', '.join(sorted(self._generators)) or 'none'})")
            if not generator.claims(entry):
                raise PackError(f"{where}: generator {key!r} does not claim {entry}")
            return generator
        claiming = [g for g in self._generators.values() if g.claims(entry)]
        if not claiming:
            raise PackError(f"{where}: no generator claims {entry}")
        if len(claiming) > 1:
            raise PackError(f"{where}: {entry} is claimed by {', '.join(sorted(g.key for g in claiming))}; "
                            "name one in the descriptor's generator field")
        return claiming[0]


__all__ = [
    "API_VERSION", "DESCRIPTOR_SCHEMA", "Buffer", "Case", "CaseSpec", "Generator", "Instance", "Output", "PackError",
    "Param", "Registry",
    "api_version_problem",
]
