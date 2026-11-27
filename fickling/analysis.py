from __future__ import annotations

import ast
import json
from abc import ABC, abstractmethod
from ast import Import, ImportFrom, unparse
from collections import defaultdict
from collections.abc import Iterable, Iterator
from enum import Enum
from typing import ClassVar

from fickling.evidence import EvidenceTracker, SourceRange, get_occurrence_id
from fickling.exception import ResourceExhaustionError
from fickling.fickle import (
    BUILTIN_MODULE_NAMES,
    CALLABLE_TARGET_ATTR,
    SAFE_BUILTINS,
    UNSAFE_IMPORTS,
    ASTProperties,
    BinGet,
    BinPut,
    Dup,
    Get,
    InterpretationError,
    Interpreter,
    LongBinGet,
    LongBinPut,
    Memoize,
    Pickled,
    Proto,
    Put,
    _is_unsafe_global,
    import_name_components,
)

# Calls that are almost never legitimate in a pickle. These are matched against the
# unparsed call expression, so the opening parenthesis is part of every entry.
OVERTLY_BAD_CALL_PREFIXES: frozenset[str] = frozenset(
    {"eval(", "exec(", "compile(", "open(", "_run_code(", "execWrapper("}
)


class AnalyzerMeta(type):
    _DEFAULT_INSTANCE: Analyzer | None = None

    @property
    def default_instance(cls) -> Analyzer:
        if cls._DEFAULT_INSTANCE is None:
            cls._DEFAULT_INSTANCE = Analyzer(Analysis.ALL)
        return cls._DEFAULT_INSTANCE


class AnalysisContext:
    def __init__(
        self,
        pickled: Pickled,
        evidence: bool = False,
        shared_memo_state=None,
        interpreter=None,
        shared_state=None,
        memo_state=None,
    ):
        self.pickled: Pickled = pickled
        self.evidence_enabled: bool = evidence
        self.shared_memo_state = (
            shared_memo_state
            or shared_state
            or memo_state
            or getattr(pickled, "_fickling_shared_memo_state", None)
        )
        self.interpreter = interpreter
        self.evidence: EvidenceTracker | None = None
        self._evidence_properties: ASTProperties | None = None
        self.reported_shortened_code: set[object] = set()
        self.previous_results: list[AnalysisResult] = []
        self.results_by_analysis: dict[type[Analysis], list[AnalysisResult]] = defaultdict(list)
        self.current_analysis: str | None = None

    @property
    def properties(self):
        """AST properties used by rule analyses.

        In evidence mode this runs the instrumented interpreter and uses its
        annotated AST, so node occurrence ids match the provenance report.  If
        that run cannot produce an AST, fall back to Pickled's normal cached
        interpretation and preserve existing malformed-input behavior.
        """
        if self._evidence_properties is not None:
            return self._evidence_properties
        if self.evidence_enabled:
            shared_evidence = getattr(self.interpreter, "evidence", None)
            if shared_evidence is not None:
                self.evidence = shared_evidence
                properties = ASTProperties()
                properties.visit(self.pickled.ast)
                self._evidence_properties = properties
                return properties
            try:
                interpreter = self.pickled.run_evidence_interpreter()
                self.evidence = interpreter.evidence
                properties = ASTProperties()
                properties.visit(self.pickled.ast)
                self._evidence_properties = properties
                return properties
            except Exception:
                # Provenance is best-effort.  Fall back to the normal AST path so
                # evidence mode cannot weaken or interrupt security reporting.
                self.evidence = None
        self._evidence_properties = self.pickled.properties
        return self._evidence_properties

    def evidence_for_node(self, node) -> dict | None:
        if not self.evidence_enabled or self.evidence is None:
            return None
        return self.evidence.evidence_for_node(node, expand=True)

    def location_for_node(self, node) -> dict | None:
        occurrence_id = get_occurrence_id(node)
        if occurrence_id is None or self.evidence is None:
            return None
        occurrence = self.evidence.occurrences.get(occurrence_id)
        return None if occurrence is None else occurrence.location_dict()

    def occurrence_key(self, node) -> str | None:
        if not self.evidence_enabled or self.evidence is None:
            return None
        occurrence_id = get_occurrence_id(node)
        return occurrence_id if occurrence_id in self.evidence.occurrences else None

    def make_result(
        self,
        severity: Severity,
        message: str | None = None,
        analysis_name: str | None = None,
        trigger: str | None = None,
        *,
        node=None,
    ) -> AnalysisResult:
        evidence = self.evidence_for_node(node) if node is not None else None
        location = self.location_for_node(node) if node is not None else None
        occurrence_id = get_occurrence_id(node) if node is not None else None
        return AnalysisResult(
            severity,
            message,
            analysis_name,
            trigger,
            evidence=evidence,
            location=location,
            occurrence_id=occurrence_id if location is not None else None,
        )

    def analyze(self, analysis: Analysis) -> list[AnalysisResult]:
        self.current_analysis = type(analysis).__name__
        try:
            results = list(analysis.analyze(self))
        except ResourceExhaustionError as e:
            # Resource limits exceeded - this is a DoS attack indicator
            results = [
                AnalysisResult(
                    Severity.LIKELY_OVERTLY_MALICIOUS,
                    f"Resource exhaustion detected during analysis: {e}; "
                    f"this is indicative of an expansion attack (Billion Laughs style)",
                    "ResourceExhaustion",
                    trigger=f"{e.resource_type}: {e.actual}",
                )
            ]
        except (ValueError, IndexError, RecursionError) as e:
            # Malformed pickle caused an interpretation error
            results = [
                AnalysisResult(
                    Severity.LIKELY_UNSAFE,
                    f"The pickle file has malformed opcode sequences ({type(e).__name__}: {e}); "
                    f"it is either corrupted or attempting to bypass the pickle security analysis",
                    "InterpretationError",
                )
            ]
        if not results:
            self.results_by_analysis[type(analysis)].append(AnalysisResult(Severity.LIKELY_SAFE))
        else:
            self.previous_results.extend(results)
            self.results_by_analysis[type(analysis)].extend(results)
        return results

    @property
    def results(self) -> AnalysisResults:
        return AnalysisResults(
            pickled=self.pickled,
            results=self.previous_results,
            evidence_enabled=self.evidence_enabled,
            evidence=self.evidence,
        )

    def shorten_code(self, ast_node) -> str:
        """Return a short, human-readable form of an AST node for use in
        analysis messages. Pure formatter — does not touch dedup state.
        """
        code = unparse(ast_node).strip()
        if len(code) > 32:
            cutoff = code.find("(")
            if cutoff >= 0:
                return f"{code[:cutoff].strip()}(...)"
        return code

    def mark_reported(self, shortened: str, occurrence: str | None = None) -> bool:
        """Mark a shortened code fragment as reported.

        Evidence mode keys deduplication by both rendered code and the real
        opcode occurrence.  Thus two byte-identical ``os.system`` reductions at
        different offsets are both retained.  Without an occurrence, or when
        evidence mode is off, the historical text-only key is preserved.
        """
        if not self.evidence_enabled:
            # Byte-for-byte historical dedup behavior when evidence is off.
            key: object = shortened
        elif occurrence is not None:
            # Scope by rule as well: two rules may both report one occurrence,
            # while two occurrences with identical text must not collapse.
            key = (self.current_analysis, shortened, occurrence)
        else:
            key = (self.current_analysis, shortened)
        if key in self.reported_shortened_code:
            return False
        self.reported_shortened_code.add(key)
        return True


class Analyzer(metaclass=AnalyzerMeta):
    def __init__(self, analyses: Iterable[Analysis], evidence: bool = False):
        self.analyses: tuple[Analysis, ...] = tuple(analyses)
        self.evidence: bool = evidence

    def analyze(
        self,
        pickled: Pickled,
        evidence: bool | None = None,
        shared_memo_state=None,
        interpreter=None,
        shared_state=None,
        memo_state=None,
        memo=None,
        shared_memo=None,
    ) -> AnalysisResults:
        enabled = self.evidence if evidence is None else evidence
        state = shared_memo_state or shared_state or memo_state or memo or shared_memo
        context = AnalysisContext(
            pickled=pickled,
            evidence=enabled,
            shared_memo_state=state,
            interpreter=interpreter,
        )
        for a in self.analyses:
            context.analyze(a)
        return context.results


class Severity(Enum):
    LIKELY_SAFE = (0, "No Unsafe Operations Discovered")
    POSSIBLY_UNSAFE = (1, "Possibly Unsafe")
    SUSPICIOUS = (2, "Suspicious")
    LIKELY_UNSAFE = (3, "Likely Unsafe")
    LIKELY_OVERTLY_MALICIOUS = (4, "Likely Overtly Malicious")
    OVERTLY_MALICIOUS = (5, "Overtly Malicious")

    def __lt__(self, other):
        return isinstance(other, Severity) and self.value < other.value

    def __gt__(self, other):
        return not isinstance(other, Severity) or other < self

    def __eq__(self, other):
        return isinstance(other, Severity) and other.value == self.value

    def __hash__(self):
        return hash(self.value)

    def __ge__(self, other):
        return self > other or self == other

    def __le__(self, other):
        return self < other or self == other

    def __init__(self, severity: int, message: str):
        self.severity: int = severity
        self.message: str = message


class AnalysisResult:
    def __init__(
        self,
        severity: Severity,
        message: str | None = None,
        analysis_name: str | None = None,
        trigger: str | None = None,
        *,
        evidence: dict | None = None,
        location: dict | None = None,
        occurrence_id: str | None = None,
        source_ranges: Iterable[tuple[int, int]] | None = None,
        byte_ranges: Iterable[tuple[int, int]] | None = None,
    ):
        self.severity: Severity = severity
        self.message: str | None = message
        self.analysis_name: str | None = analysis_name
        self.trigger: str | None = trigger  # Field to store the trigger code fragment or artifact
        self.evidence: dict | None = evidence
        self.source_evidence: dict | None = evidence
        self.byte_evidence: dict | None = evidence
        self.provenance: dict | None = evidence
        self.location: dict | None = location
        self.occurrence_id: str | None = occurrence_id
        explicit_ranges = source_ranges if source_ranges is not None else byte_ranges
        if explicit_ranges is not None:
            self.source_ranges: tuple[SourceRange, ...] = tuple(
                r if isinstance(r, SourceRange) else SourceRange(int(r[0]), int(r[1]))
                for r in explicit_ranges
            )
        elif evidence is not None:
            self.source_ranges = tuple(
                SourceRange(int(start), int(end))
                for start, end in evidence.get("byte_ranges", [])
            )
        else:
            self.source_ranges = ()
        self.byte_ranges = self.source_ranges
        self.ranges = self.source_ranges
        self.evidence_ranges = self.source_ranges

    def to_dict(self) -> dict:
        result = {
            "severity": self.severity.name,
            "message": self.message,
            "analysis_name": self.analysis_name,
            "trigger": self.trigger,
        }
        if self.occurrence_id is not None:
            result["occurrence_id"] = self.occurrence_id
        if self.location is not None:
            result["location"] = self.location
        if self.evidence is not None:
            result["evidence"] = self.evidence
            result["source_evidence"] = self.evidence
        if self.source_ranges:
            ranges = [list(r) for r in self.source_ranges]
            result["source_ranges"] = ranges
            result["byte_ranges"] = ranges
        return result

    def __lt__(self, other):
        return isinstance(other, AnalysisResult) and (
            self.severity < other.severity
            or (self.severity == other.severity and str(self) < str(other))
        )

    def __bool__(self):
        """Returns True if there is no evidence that this result is unsafe"""
        return self.severity == Severity.LIKELY_SAFE

    def __str__(self):
        if self.message is None:
            return "No issues found"
        return self.message


class Analysis(ABC):
    ALL: ClassVar[list[Analysis]] = []

    def __init_subclass__(cls, *, register: bool = True, **kwargs):
        super().__init_subclass__(**kwargs)
        if register:
            Analysis.ALL.append(cls())

    @abstractmethod
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        raise NotImplementedError()


class DuplicateProtoAnalysis(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        had_proto = False
        proto_versions: set[int] = set()
        for i, opcode in enumerate(context.pickled):
            if isinstance(opcode, Proto):
                if had_proto:
                    suffix = self._get_suffix(i)
                    if opcode.version in proto_versions:
                        yield AnalysisResult(
                            Severity.LIKELY_UNSAFE,
                            f"The {i + 1}{suffix} opcode is a duplicate PROTO, which is unusual and may be indicative of a tampered pickle",
                            "DuplicateProtoAnalysis",
                            trigger=str(i + 1),
                        )
                    else:
                        yield AnalysisResult(
                            Severity.LIKELY_UNSAFE,
                            f"The {i + 1}{suffix} opcode is a duplicate PROTO with a different "
                            f"version than reported in the previous PROTO opcode, which is almost "
                            f"certainly a sign of a tampered pickle",
                            "DuplicateProtoAnalysis",
                            trigger=str(i + 1),
                        )
                else:
                    had_proto = True
                proto_versions.add(opcode.version)

    @staticmethod
    def _get_suffix(index: int) -> str:
        return {0: "st", 1: "nd", 2: "rd"}.get(index, "th")


class MisplacedProtoAnalysis(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        for i, opcode in enumerate(context.pickled):
            if isinstance(opcode, Proto) and opcode.version >= 2 and i > 0:
                yield AnalysisResult(
                    Severity.LIKELY_UNSAFE,
                    f"The protocol version is {opcode.version}, but the PROTO opcode is not "
                    f"the first opcode in the pickle, as required for versions 2 and later; "
                    f"this may be indicative of a tampered pickle",
                    "MisplacedProtoAnalysis",
                    trigger=str(opcode.version),
                )


class InvalidOpcode(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        if context.pickled.has_invalid_opcode:
            yield AnalysisResult(
                Severity.LIKELY_UNSAFE,
                "The file has invalid opcode(s). It is either corrupted or attempting to bypass the pickle security analysis",
            )


class InterpretationErrorAnalysis(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        # Access ast to trigger interpretation and set has_interpretation_error if needed
        _ = context.pickled.ast
        if context.pickled.has_interpretation_error:
            yield AnalysisResult(
                Severity.LIKELY_UNSAFE,
                "The pickle file has malformed opcode sequences. "
                "It is either corrupted or attempting to bypass the pickle security analysis",
            )


class ResourceExhaustionAnalysis(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        if context.pickled.has_resource_exhaustion:
            yield AnalysisResult(
                Severity.LIKELY_OVERTLY_MALICIOUS,
                "Resource limits were exceeded during interpretation; "
                "this is indicative of an expansion attack (Billion Laughs style)",
                "ResourceExhaustion",
            )


class NonStandardImports(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        context.properties  # Initialize evidence-aware properties before Pickled caches them.
        sources = (
            (
                context.pickled.non_standard_imports(),
                (
                    "imports a Python module that is not a part of the standard "
                    "library; this can execute arbitrary code and is inherently unsafe"
                ),
            ),
            (
                context.pickled.private_stdlib_imports(),
                (
                    "imports a private, underscore-prefixed name from the Python "
                    "standard library; private modules and attributes can expose "
                    "unsafe implementation details, so this is treated as unsafe"
                ),
            ),
        )
        for nodes, reason in sources:
            for node in nodes:
                shortened = context.shorten_code(node)
                occurrence = context.occurrence_key(node)
                if context.mark_reported(shortened, occurrence):
                    yield context.make_result(
                        Severity.LIKELY_UNSAFE,
                        f"`{shortened}` {reason}",
                        "NonStandardImports",
                        trigger=shortened,
                        node=node,
                    )


class UnsafeImportsML(Analysis):
    # ML-specific unsafe modules only; general-purpose modules (os, subprocess,
    # socket, pickle, etc.) are already covered by fickle.py's UNSAFE_IMPORTS
    # frozenset and caught by the UnsafeImports analysis.
    UNSAFE_MODULES: ClassVar[dict[str, str]] = {
        "torch.hub": (
            "This module can load untrusted files from the web, exposing the system to "
            "arbitrary code execution."
        ),
        "torch._dynamo": "This module can compile and execute arbitrary code via JIT.",
        "torch._inductor": "This module can generate and execute compiled code.",
        "torch.jit": "This module can compile and execute arbitrary code.",
        "torch.compile": "This module can compile and execute arbitrary code.",
        "numpy.f2py": "This module can compile and execute arbitrary Fortran/C code.",
        "numpy.distutils": "This module can execute arbitrary build commands.",
    }

    # ML-specific unsafe imports (function-level granularity); general-purpose
    # modules are blocked at the module level by fickle.py's UNSAFE_IMPORTS.
    # _io/io are kept here because blocking the entire io module would flag
    # io.BytesIO which is ubiquitous in ML model loading.
    UNSAFE_IMPORTS: ClassVar[dict[str, dict[str, str]]] = {
        "torch": {
            "load": "This function can load untrusted files and code from arbitrary web sources.",
            "compile": "This function can compile and execute arbitrary code.",
        },
        "torch.storage": {
            "_load_from_bytes": (
                "This function calls `torch.load()` which is unsafe as using a string argument "
                "would allow to load and execute arbitrary code hosted on the internet. However, "
                "in this case, the argument is explicitly converted to `io.bytesIO` and hence "
                "treated as a bytestream and not as a remote URL. However, a malicious file can "
                "supply a pickle opcode bytestring as argument to this function to cause the "
                "underlying `torch.load()` call to unpickle that bytestring and execute arbitrary "
                "code through nested pickle calls. So this import is safe only if restrictions on "
                "pickle (such as Fickling's hooks) have been set properly"
            ),
        },
        "torch.utils._config_module": {
            "ConfigModule": "This class can load configuration which may execute code.",
        },
        "torch.distributed.elastic.rendezvous.api": {
            "basichandlers": "This can execute network handlers.",
        },
        "numpy.testing._private.utils": {"runstring": "This function can execute arbitrary code."},
        "_io": {
            "FileIO": "This class can read/write arbitrary files.",
            "open": "This function can open arbitrary files.",
            "open_code": "This function returns a readable stream for arbitrary files.",
        },
        "io": {
            "FileIO": "This class can read/write arbitrary files.",
            "open": "This function can open arbitrary files.",
            "open_code": "This function returns a readable stream for arbitrary files.",
        },
    }

    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        for node in context.properties.imports:
            shortened = context.shorten_code(node)
            if isinstance(node, ImportFrom):
                modules = [node.module] if node.module else []
            else:
                modules = [alias.name for alias in node.names]
            all_modules = [
                module.rsplit(".", i)[0] for module in modules for i in range(module.count(".") + 1)
            ]
            for module_name in all_modules:
                if module_name in self.UNSAFE_MODULES:
                    # Special handling for builtins - check specific function names
                    if module_name in BUILTIN_MODULE_NAMES:
                        for n in node.names:
                            if n.name not in SAFE_BUILTINS:
                                risk_info = self.UNSAFE_MODULES[module_name]
                                yield context.make_result(
                                    Severity.LIKELY_OVERTLY_MALICIOUS,
                                    f"`{shortened}` imports `{n.name}` from `{module_name}` "
                                    f"which can execute arbitrary code. {risk_info}",
                                    "UnsafeImportsML",
                                    trigger=shortened,
                                    node=node,
                                )
                    else:
                        # All other unsafe modules are fully blocked
                        risk_info = self.UNSAFE_MODULES[module_name]
                        yield context.make_result(
                            Severity.LIKELY_OVERTLY_MALICIOUS,
                            f"`{shortened}` uses `{module_name}` that is indicative of a malicious pickle file. {risk_info}",
                            "UnsafeImportsML",
                            trigger=shortened,
                            node=node,
                        )
            if isinstance(node, ImportFrom) and node.module in self.UNSAFE_IMPORTS:
                for n in node.names:
                    if n.name in self.UNSAFE_IMPORTS[node.module]:
                        risk_info = self.UNSAFE_IMPORTS[node.module][n.name]
                        yield context.make_result(
                            Severity.LIKELY_OVERTLY_MALICIOUS,
                            f"`{shortened}` imports `{n.name}` that is indicative of a malicious pickle file. {risk_info}",
                            "UnsafeImportsML",
                            trigger=shortened,
                            node=node,
                        )
            # NOTE(boyan): Special case with eval?
            # Copy pasted from pickled.unsafe_imports() original implementation
            elif "eval" in (n.name for n in node.names):
                yield context.make_result(
                    Severity.LIKELY_OVERTLY_MALICIOUS,
                    f"`{shortened}` imports `eval` which can execute arbitrary code",
                    "UnsafeImportsML",
                    trigger=shortened,
                    node=node,
                )


class BadCalls(Analysis):
    BAD_CALLS: ClassVar[list[str]] = ["exec", "eval", "compile", "open"]

    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        for node in context.properties.calls:
            shortened = context.shorten_code(node)
            if any(shortened.startswith(f"{c}(") for c in self.BAD_CALLS):
                yield context.make_result(
                    Severity.OVERTLY_MALICIOUS,
                    f"Call to `{shortened}` is almost certainly evidence of a malicious pickle file",
                    "OvertlyBadEval",
                    trigger=shortened,
                    node=node,
                )


def shared_call_target(node: ast.Call, context: AnalysisContext) -> tuple[str, str] | None:
    """Resolve a callable inherited through the shared Unpickler memo."""
    target = getattr(node.func, CALLABLE_TARGET_ATTR, None)
    if target is not None:
        return target
    state = context.shared_memo_state
    if state is not None and isinstance(node.func, ast.Name):
        return state.targets_by_name.get(node.func.id)
    return None


def classify_shared_call_target(target: tuple[str, str]) -> str:
    """Classify an inherited ``(module, qualified_name)`` callable.

    Returns ``"unsafe"``, ``"safe"``, or ``"unknown"``.  Unknown callables keep
    the existing conservative arbitrary-call warning.
    """
    module, name = target
    if module in BUILTIN_MODULE_NAMES and name in SAFE_BUILTINS:
        return "safe"
    synthetic_import = ast.ImportFrom(module=module, names=[ast.alias(name)], level=0)
    if any(component in UNSAFE_IMPORTS for component in import_name_components(synthetic_import)):
        return "unsafe"
    if _is_unsafe_global(module, name):
        return "unsafe"

    properties = ASTProperties()
    properties._process_import(synthetic_import)
    if name in properties.likely_safe_imports:
        return "safe"
    return "unknown"


class OvertlyBadEvals(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        properties = context.properties
        for node in properties.non_setstate_calls:
            shared_target = shared_call_target(node, context)
            if shared_target is not None:
                target_class = classify_shared_call_target(shared_target)
                if target_class == "safe":
                    continue
                if target_class == "unsafe":
                    shortened = context.shorten_code(node)
                    occurrence = context.occurrence_key(node)
                    if context.mark_reported(
                        f"shared-target:{shared_target[0]}.{shared_target[1]}", occurrence
                    ):
                        yield context.make_result(
                            Severity.OVERTLY_MALICIOUS,
                            f"Call to inherited unsafe callable "
                            f"`{shared_target[0]}.{shared_target[1]}` via `{shortened}` "
                            f"can execute arbitrary code",
                            "OvertlyBadEval",
                            trigger=f"{shared_target[0]}.{shared_target[1]}",
                            node=node,
                        )
                    continue
            if (
                hasattr(node.func, "id")
                and node.func.id in properties.likely_safe_imports
            ):
                # if the call is to a constructor of an object imported from the Python
                # standard library, it's probably okay
                continue
            shortened = context.shorten_code(node)
            occurrence = context.occurrence_key(node)
            if any(shortened.startswith(prefix) for prefix in OVERTLY_BAD_CALL_PREFIXES):
                # this is overtly bad, so record it and print it at the end.
                # Do not text-deduplicate this branch: the same text at two byte
                # locations is two real malicious occurrences.
                yield context.make_result(
                    Severity.OVERTLY_MALICIOUS,
                    f"Call to `{shortened}` is almost certainly evidence of a malicious pickle file",
                    "OvertlyBadEval",
                    trigger=shortened,
                    node=node,
                )
            elif context.mark_reported(shortened, occurrence):
                yield context.make_result(
                    Severity.LIKELY_UNSAFE,
                    f"Call to `{shortened}` can execute arbitrary code and is inherently unsafe",
                    "OvertlyBadEval",
                    trigger=shortened,
                    node=node,
                )


class UnsafeImports(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        context.properties  # Ensure Pickled's cached AST is the annotated one in evidence mode.
        for node in context.pickled.unsafe_imports():
            if (
                isinstance(node, ImportFrom)
                and node.module in BUILTIN_MODULE_NAMES
                and all(n.name in SAFE_BUILTINS for n in node.names)
            ):
                continue
            shortened = context.shorten_code(node)
            yield context.make_result(
                Severity.LIKELY_OVERTLY_MALICIOUS,
                f"`{shortened}` is suspicious and indicative of an overtly malicious pickle file",
                "UnsafeImports",
                trigger=shortened,
                node=node,
            )


class UnusedVariables(Analysis):
    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        interpreter = context.interpreter
        if interpreter is None:
            interpreter = Interpreter(context.pickled)
        try:
            unused = interpreter.unused_assignments()
        except (InterpretationError, ResourceExhaustionError):
            # Malformed pickle or resource exhaustion - dedicated analyses will report this
            return
        for varname, asmt in unused.items():
            shortened = context.shorten_code(asmt.value)
            yield AnalysisResult(
                Severity.SUSPICIOUS,
                f"Variable `{varname}` is assigned value `{shortened}` but unused afterward; "
                f"this is suspicious and indicative of a malicious pickle file",
                "UnusedVariables",
                trigger=f"{varname}: {shortened}",
            )


class ScannerDeactivation(Analysis):
    """Detects pickles that attempt to import pickle security scanning libraries."""

    SCANNER_MODULES: frozenset[str] = frozenset(
        {
            "fickling",
            "picklescan",
            "modelscan",
            "model_unpickler",
            "saferpickle",
            "modelaudit",
        }
    )

    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        for node in context.properties.imports:
            module_name = self._get_top_level_module(node)
            if module_name and module_name in self.SCANNER_MODULES:
                shortened = context.shorten_code(node)
                yield context.make_result(
                    Severity.OVERTLY_MALICIOUS,
                    f"`{shortened}` imports a pickle security scanning library; "
                    "this is an attempt to deactivate or interfere with security analysis",
                    "ScannerDeactivation",
                    trigger=shortened,
                    node=node,
                )

    @staticmethod
    def _get_top_level_module(node: Import | ImportFrom) -> str | None:
        if isinstance(node, ImportFrom) and node.module:
            return node.module.split(".")[0]
        if isinstance(node, Import) and node.names:
            return node.names[0].name.split(".")[0]
        return None


class ExpansionAttackAnalysis(Analysis):
    """Detects potential exponential expansion attacks (Billion Laughs style).

    These attacks use:
    - High GET/PUT ratio: Many GET operations retrieving memoized values
    - Excessive DUP operations: Duplicating stack items repeatedly
    """

    # Thresholds for pattern detection
    DEFAULT_GET_PUT_RATIO_THRESHOLD = 10  # GETs per PUT that is suspicious
    DEFAULT_HIGH_GET_PUT_RATIO_THRESHOLD = 50  # Extremely high ratio
    DEFAULT_DUP_COUNT_THRESHOLD = 100  # Number of DUPs that is suspicious

    def __init__(
        self,
        *,
        get_put_ratio_threshold: int = DEFAULT_GET_PUT_RATIO_THRESHOLD,
        high_get_put_ratio_threshold: int = DEFAULT_HIGH_GET_PUT_RATIO_THRESHOLD,
        dup_count_threshold: int = DEFAULT_DUP_COUNT_THRESHOLD,
    ):
        self._get_put_ratio_threshold = get_put_ratio_threshold
        self._high_get_put_ratio_threshold = high_get_put_ratio_threshold
        self._dup_count_threshold = dup_count_threshold

    def analyze(self, context: AnalysisContext) -> Iterator[AnalysisResult]:
        get_count = 0
        put_count = 0
        dup_count = 0

        for opcode in context.pickled:
            if isinstance(opcode, BinGet | LongBinGet | Get):
                get_count += 1
            elif isinstance(opcode, BinPut | LongBinPut | Put | Memoize):
                put_count += 1
            elif isinstance(opcode, Dup):
                dup_count += 1

        findings: list[AnalysisResult] = []

        # Check for high GET/PUT ratio
        if put_count > 0:
            ratio = get_count / put_count
            if ratio > self._high_get_put_ratio_threshold:
                findings.append(
                    AnalysisResult(
                        Severity.LIKELY_UNSAFE,
                        f"Extremely high GET/PUT ratio ({ratio:.1f}:1) detected; "
                        f"this pattern is indicative of an exponential expansion attack "
                        f"(Billion Laughs style) that could cause DoS",
                        "ExpansionAttackAnalysis",
                        trigger=f"GET/PUT ratio: {ratio:.1f}:1",
                    )
                )
            elif ratio > self._get_put_ratio_threshold:
                findings.append(
                    AnalysisResult(
                        Severity.SUSPICIOUS,
                        f"High GET/PUT ratio ({ratio:.1f}:1) detected; "
                        f"this may indicate an expansion attack pattern",
                        "ExpansionAttackAnalysis",
                        trigger=f"GET/PUT ratio: {ratio:.1f}:1",
                    )
                )
        elif get_count > self._get_put_ratio_threshold:
            # GETs with no PUTs is inherently malformed/malicious
            findings.append(
                AnalysisResult(
                    Severity.LIKELY_UNSAFE,
                    f"GET operations ({get_count}) with no PUT operations detected; "
                    f"this is indicative of a malformed or malicious pickle",
                    "ExpansionAttackAnalysis",
                    trigger=f"GET count: {get_count}, PUT count: 0",
                )
            )

        # Check for excessive DUP operations
        if dup_count > self._dup_count_threshold:
            findings.append(
                AnalysisResult(
                    Severity.SUSPICIOUS,
                    f"Excessive DUP operations ({dup_count}) detected; "
                    f"this may indicate a stack duplication attack",
                    "ExpansionAttackAnalysis",
                    trigger=f"DUP count: {dup_count}",
                )
            )

        # Multiple indicators together are more severe
        if len(findings) > 1:
            for finding in findings:
                finding.severity = max(finding.severity, Severity.LIKELY_UNSAFE)

        yield from findings


class AnalysisResults:
    def __init__(
        self,
        pickled: Pickled,
        results: Iterable[AnalysisResult],
        evidence_enabled: bool = False,
        evidence: EvidenceTracker | None = None,
    ):
        self.pickled: Pickled = pickled
        self.results: tuple[AnalysisResult, ...] = tuple(results)
        self.evidence_enabled: bool = evidence_enabled
        self.evidence: EvidenceTracker | None = evidence

    @property
    def severity(self) -> Severity:
        if not self.results:
            return Severity.LIKELY_SAFE
        return max(r.severity for r in self.results)

    def __bool__(self):
        """Returns True if all analyses failed to find any unsafe operations"""
        return all(map(bool, sorted(self.results)))

    def detailed_results(self) -> dict[str, dict[str, str]]:
        detailed = defaultdict(dict)
        for result in self.results:
            if result.trigger:
                detailed["AnalysisResult"][result.analysis_name] = result.trigger
        return dict(detailed)

    def to_string(self, verbosity: Severity = Severity.POSSIBLY_UNSAFE):
        return "\n".join(str(r) for r in self.results if verbosity <= r.severity)

    __str__ = to_string

    def to_dict(
        self,
        verbosity: Severity = Severity.POSSIBLY_UNSAFE,
        *,
        evidence: bool | None = None,
        include_evidence: bool | None = None,
        compact_graph: bool | None = None,
    ):
        analysis_message = self.to_string(verbosity)
        data = {
            "severity": self.severity.name,
            "analysis": (
                analysis_message
                if analysis_message.strip()
                else "Warning: Fickling failed to detect any overtly unsafe code,"
                "but the pickle file may still be unsafe."
                "Do not unpickle this file if it is from an untrusted source!\n\n"
            ),
            "detailed_results": self.detailed_results(),
        }
        include = self.evidence_enabled if evidence is None else evidence
        if include_evidence is not None:
            include = include_evidence
        if include:
            findings = [result.to_dict() for result in self.results if result.severity > Severity.LIKELY_SAFE]
            data["findings"] = findings
            # "results" is an intentionally obvious alias for consumers looking
            # for one record per AnalysisResult occurrence.
            data["results"] = findings
            data["evidence"] = [item["evidence"] for item in findings if item.get("evidence")]
            data["source_evidence"] = data["evidence"]
            data["evidence_by_occurrence"] = {
                item["occurrence_id"]: item["evidence"]
                for item in findings
                if item.get("occurrence_id") and item.get("evidence")
            }
            if (
                compact_graph is not False
                and self.evidence is not None
                and hasattr(self.evidence, "compact_dict")
            ):
                # Default to retaining the compact history once per report.
                # Callers can pass compact_graph=False when only expanded
                # per-finding intervals are wanted.
                data["evidence_graph"] = self.evidence.compact_dict()
        return data


def check_safety(
    pickled: Pickled,
    analyzer: Analyzer | None = None,
    verbosity: Severity = Severity.POSSIBLY_UNSAFE,
    json_output_path: str | None = None,
    evidence: bool = False,
    source_evidence: bool | None = None,
    provenance: bool | None = None,
    include_evidence: bool | None = None,
    shared_memo_state=None,
    interpreter=None,
    shared_state=None,
    memo_state=None,
    memo=None,
    shared_memo=None,
) -> AnalysisResults:
    evidence_enabled = evidence or bool(
        source_evidence or provenance or include_evidence
    )
    if analyzer is None:
        analyzer = (
            Analyzer(Analysis.ALL, evidence=True)
            if evidence_enabled
            else Analyzer.default_instance
        )

    state = shared_memo_state or shared_state or memo_state or memo or shared_memo
    results = analyzer.analyze(
        pickled,
        evidence=True if evidence_enabled else None,
        shared_memo_state=state,
        interpreter=interpreter,
    )

    if json_output_path:
        severity_data = results.to_dict(verbosity)
        # This is intentionally "a" to handle the case of stacked pickles
        with open(json_output_path, "a") as json_file:
            json.dump(severity_data, json_file, indent=4)
    return results


def is_likely_safe(filepath: str):
    with open(filepath, "rb") as f:
        pickled = Pickled.load(f, fail_on_decode_error=False)
        if pickled.has_invalid_opcode:
            # Invalid pickle file, likely not safe
            return False
        return check_safety(pickled).severity == Severity.LIKELY_SAFE
