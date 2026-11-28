"""Byte-level provenance for static pickle analysis.

This module is intentionally dependency-free from :mod:`fickling.fickle`: the
interpreter pushes :class:`SourceRef` instances on a parallel stack and calls
:class:`EvidenceTracker` as opcodes are interpreted.  Nothing here imports,
unpickles, or evaluates pickle-declared values.

The provenance graph is a persistent DAG.  A new memo/GET/mutation version is a
node pointing at older nodes; old call sites keep the node ids they observed and
therefore never see a later memo overwrite or aliased mutation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any, Literal

OCCURRENCE_ATTR = "_fickling_occurrence_id"
SOURCE_REF_ATTR = "_fickling_source_ref"

RangeDict = dict[str, int]


class EvidenceView(dict):
    """JSON-compatible evidence mapping with attribute access for Python callers."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, EvidenceView):
            value = EvidenceView(value)
            self[name] = value
        return value

    @property
    def ranges(self) -> list[list[int]]:
        return self.setdefault("ranges", self.get("byte_ranges", []))

    @property
    def source_ranges(self) -> list[list[int]]:
        return self.ranges


class SourceRange(tuple):
    """A left-closed/right-open byte interval.

    This is also an ``(start, end)`` tuple, so callers can index/unpack it or
    use the named ``start``/``end`` attributes.
    """

    __slots__ = ()

    def __new__(cls, start: int, end: int) -> "SourceRange":
        if start < 0 or end < start:
            raise ValueError(f"invalid source interval [{start}, {end})")
        return tuple.__new__(cls, (int(start), int(end)))

    @property
    def start(self) -> int:
        return self[0]

    @property
    def end(self) -> int:
        return self[1]

    @property
    def tuple(self) -> tuple[int, int]:
        return (self.start, self.end)

    def to_list(self) -> list[int]:
        return [self.start, self.end]

    def to_dict(self) -> RangeDict:
        return {"start": self.start, "end": self.end}

    def slice(self, source: bytes | bytearray | memoryview | None) -> bytes | None:
        if source is None:
            return None
        return bytes(source[self.start : self.end])


@dataclass(frozen=True, slots=True)
class SourceRef:
    """A stack/memo value slot.

    ``node_id`` is the provenance version currently visible in this slot.
    ``object_id`` is stable for one mutable pickle object (list/dict/set).  It
    lets aliases observe mutations while call sites still snapshot the resolved
    version at REDUCE time.
    """

    node_id: int
    object_id: int | None = None


@dataclass(frozen=True, slots=True)
class ProvenanceNode:
    id: int
    kind: str
    opcode_index: int | None = None
    opcode: str | None = None
    trigger: SourceRange | None = None
    # Ranges that directly encode the value represented by this node.
    value_ranges: tuple[SourceRange, ...] = ()
    # Older provenance versions/inputs used by this node.
    parents: tuple[int, ...] = ()
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "opcode_index": self.opcode_index,
            "opcode": self.opcode,
            "trigger": None if self.trigger is None else self.trigger.to_list(),
            "value_ranges": [r.to_list() for r in self.value_ranges],
            "parents": list(self.parents),
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class OccurrenceInput:
    role: str
    roots: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "roots": list(self.roots)}


@dataclass(frozen=True, slots=True)
class Occurrence:
    id: str
    kind: Literal["import", "call"]
    opcode: str
    opcode_index: int
    trigger: SourceRange | None
    provenance_id: int
    inputs: tuple[OccurrenceInput, ...] = ()
    detail: str | None = None

    def location_dict(self) -> dict[str, Any]:
        start = None if self.trigger is None else self.trigger.start
        end = None if self.trigger is None else self.trigger.end
        return {
            "occurrence_id": self.id,
            "kind": self.kind,
            "opcode": self.opcode,
            "opcode_index": self.opcode_index,
            "instruction_index": self.opcode_index,
            "start": start,
            "end": end,
            "offset": start,
            "length": None if self.trigger is None else self.trigger.end - self.trigger.start,
            "range": None if self.trigger is None else self.trigger.to_list(),
        }

    def to_dict(self, store: ProvenanceStore, *, expand: bool = True) -> dict[str, Any]:
        result = self.location_dict()
        result["detail"] = self.detail
        result["provenance_id"] = self.provenance_id
        trigger_instruction = {
            "opcode": self.opcode,
            "opcode_index": self.opcode_index,
            "instruction_index": self.opcode_index,
            "range": None if self.trigger is None else self.trigger.to_list(),
            "start": None if self.trigger is None else self.trigger.start,
            "end": None if self.trigger is None else self.trigger.end,
            "offset": None if self.trigger is None else self.trigger.start,
        }
        result["trigger_instruction"] = trigger_instruction
        result["trigger"] = trigger_instruction
        if expand:
            whole = store.expand([self.provenance_id])
            result["value_ranges"] = whole["value_ranges"]
            result["trace_ranges"] = whole["trace_ranges"]
            result["byte_ranges"] = whole["byte_ranges"]
            # Common descriptive aliases for consumers of early evidence APIs.
            result["ranges"] = whole["byte_ranges"]
            result["source_ranges"] = whole["byte_ranges"]
            result["source_byte_ranges"] = whole["byte_ranges"]
            result["range_objects"] = [
                {"start": start, "end": end} for start, end in whole["byte_ranges"]
            ]
            result["sources"] = []
            for item in self.inputs:
                expanded = store.expand(item.roots)
                source = {
                    "role": item.role,
                    "provenance_ids": list(item.roots),
                    "value_ranges": expanded["value_ranges"],
                    "trace_ranges": expanded["trace_ranges"],
                    "byte_ranges": expanded["byte_ranges"],
                    "ranges": expanded["byte_ranges"],
                    "source_ranges": expanded["byte_ranges"],
                    "range_objects": [
                        {"start": start, "end": end}
                        for start, end in expanded["byte_ranges"]
                    ],
                }
                result["sources"].append(source)
        else:
            result["inputs"] = [item.to_dict() for item in self.inputs]
        return result


class ProvenanceStore:
    def __init__(self) -> None:
        self.nodes: list[ProvenanceNode] = []

    def add(
        self,
        kind: str,
        *,
        opcode_index: int | None = None,
        opcode: str | None = None,
        trigger: SourceRange | None = None,
        value_ranges: Iterable[SourceRange] | None = None,
        parents: Iterable[int | None] = (),
        detail: str | None = None,
    ) -> int:
        parent_ids = tuple(dict.fromkeys(p for p in parents if p is not None))
        ranges = tuple(value_ranges or ())
        node_id = len(self.nodes)
        self.nodes.append(
            ProvenanceNode(
                id=node_id,
                kind=kind,
                opcode_index=opcode_index,
                opcode=opcode,
                trigger=trigger,
                value_ranges=ranges,
                parents=parent_ids,
                detail=detail,
            )
        )
        return node_id

    def expand(self, roots: Iterable[int | SourceRef | None]) -> dict[str, list[list[int]]]:
        root_ids: list[int] = []
        for root in roots:
            if root is None:
                continue
            if isinstance(root, SourceRef):
                root_ids.append(root.node_id)
            else:
                root_ids.append(root)

        seen: set[int] = set()
        pending = list(root_ids)
        value_ranges: set[SourceRange] = set()
        trace_ranges: set[SourceRange] = set()

        while pending:
            node_id = pending.pop()
            if node_id is None or node_id in seen or not (0 <= node_id < len(self.nodes)):
                continue
            seen.add(node_id)
            node = self.nodes[node_id]
            value_ranges.update(node.value_ranges)
            if node.trigger is not None:
                trace_ranges.add(node.trigger)
            pending.extend(node.parents)

        def sorted_lists(ranges: set[SourceRange]) -> list[list[int]]:
            return [r.to_list() for r in sorted(ranges, key=lambda r: (r.start, r.end))]

        values = sorted_lists(value_ranges)
        trace = sorted_lists(trace_ranges)
        # Deduplicate intervals that occur both as a value and as an instruction.
        all_ranges = {tuple(r) for r in values}
        all_ranges.update(tuple(r) for r in trace)
        return {
            "value_ranges": values,
            "trace_ranges": trace,
            "byte_ranges": [list(r) for r in sorted(all_ranges)],
        }

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [node.to_dict() for node in self.nodes]}


@dataclass
class MemoBinding:
    ref: SourceRef
    put_node_id: int
    opcode_index: int


class EvidenceTracker:
    """Tracks byte provenance for one symbolic Interpreter run."""

    def __init__(self, pickled: Any, source_bytes: bytes | None = None) -> None:
        self.pickled = pickled
        self.source_bytes = source_bytes if source_bytes is not None else getattr(
            pickled, "source_bytes", None
        )
        self.store = ProvenanceStore()
        self.occurrences: dict[str, Occurrence] = {}
        self.memo: dict[int, MemoBinding] = {}
        self.object_heads: dict[int, int] = {}
        self._next_object_id = 1
        self._synthetic_starts: dict[int, int] = {}
        self._opcode_index = -1
        self._evidence_cache: dict[str, EvidenceView] = {}
        self._build_synthetic_map()

    def _build_synthetic_map(self) -> None:
        opcodes = list(self.pickled)
        if opcodes and all(getattr(op, "pos", None) is None for op in opcodes):
            offset = 0
            for i, opcode in enumerate(opcodes):
                self._synthetic_starts[i] = offset
                try:
                    offset += len(opcode.data)
                except Exception:  # noqa: BLE001 - evidence must not break scanning
                    offset += len(getattr(getattr(opcode, "info", None), "code", b"x") or b"x")

    def new_object(self) -> int:
        object_id = self._next_object_id
        self._next_object_id += 1
        return object_id

    def opcode_span(self, opcode: Any, index: int | None = None) -> SourceRange | None:
        idx = self._opcode_index if index is None else index
        start = getattr(opcode, "pos", None)
        if start is None:
            start = self._synthetic_starts.get(idx)
        if start is None:
            return None
        try:
            length = len(opcode.data)
        except Exception:  # noqa: BLE001
            code = getattr(getattr(opcode, "info", None), "code", b"")
            length = len(code or b"")
        return SourceRange(int(start), int(start) + max(length, 0))

    def value_ranges_for(self, opcode: Any, span: SourceRange | None) -> tuple[SourceRange, ...]:
        if span is None:
            return ()
        name = type(opcode).__name__
        opcode_name = getattr(getattr(opcode, "info", None), "name", name)
        header = 0
        if opcode_name in {"SHORT_BINUNICODE", "SHORT_BINBYTES", "SHORT_BINSTRING"}:
            header = 2
        elif opcode_name in {"BINUNICODE", "BINBYTES", "BINSTRING"}:
            header = 5
        elif opcode_name in {"BINUNICODE8", "BINBYTES8"}:
            header = 9
        elif opcode_name in {"BININT1"}:
            header = 2
        elif opcode_name in {"BININT2"}:
            header = 3
        elif opcode_name in {"BININT", "BINFLOAT"}:
            # The numeric payload is the remainder after the opcode byte.
            header = 1
        elif opcode_name in {"EXT1", "EXT2", "EXT4"}:
            # The extension code is everything after the one-byte opcode marker.
            header = 1
        if header:
            value_end = span.end
            if opcode_name in {"BININT1", "BININT2", "BININT", "BINFLOAT"}:
                # Fixed-width numeric opcodes have no separately encoded body in
                # some parsed representations; [start+1,end) is still exact.
                return (SourceRange(span.start + 1, value_end),)
            if span.start + header <= value_end:
                return (SourceRange(span.start + header, value_end),)
        if opcode_name == "GLOBAL":
            return self._global_name_ranges(opcode, span)
        return ()

    @staticmethod
    def _global_name_ranges(opcode: Any, span: SourceRange) -> tuple[SourceRange, ...]:
        try:
            data = opcode.data
        except Exception:  # noqa: BLE001
            return ()
        if not data or data[0:1] != b"c":
            return ()
        first_nl = data.find(b"\n", 1)
        if first_nl < 0:
            return ()
        second_nl = data.find(b"\n", first_nl + 1)
        if second_nl < 0:
            second_nl = len(data)
        module = SourceRange(span.start + 1, span.start + first_nl)
        attr = SourceRange(span.start + first_nl + 1, span.start + second_nl)
        return (module, attr)

    def begin_opcode(self, index: int) -> None:
        self._opcode_index = index

    @classmethod
    def build(cls, pickled: Any, limits: Any | None = None) -> "EvidenceTracker":
        """Run the symbolic interpreter and return a completed tracker.

        By default this uses finite but audit-generous limits so 1k/2k memo
        reuse inputs complete.  Pass explicit interpreter limits to retain the
        analyzer's normal expansion-attack thresholds.
        """
        from fickling.fickle import EVIDENCE_GENERATION_LIMITS, Interpreter

        tracker = cls(pickled)
        Interpreter(
            pickled,
            evidence=tracker,
            limits=EVIDENCE_GENERATION_LIMITS if limits is None else limits,
        ).run()
        return tracker

    # Descriptive alias used by some source-provenance APIs.
    generate = build

    def _op_kwargs(self, opcode: Any, index: int | None = None) -> dict[str, Any]:
        idx = self._opcode_index if index is None else index
        span = self.opcode_span(opcode, idx)
        return {
            "opcode_index": idx,
            "opcode": getattr(getattr(opcode, "info", None), "name", type(opcode).__name__),
            "trigger": span,
        }

    def atomic_ref(self, opcode: Any, *, kind: str = "constant") -> SourceRef:
        kwargs = self._op_kwargs(opcode)
        values = self.value_ranges_for(opcode, kwargs["trigger"])
        node_id = self.store.add(kind, value_ranges=values, **kwargs)
        return SourceRef(node_id)

    def construction_ref(
        self, opcode: Any, *, mutable: bool, parents: Iterable[SourceRef | int | None] = ()
    ) -> SourceRef:
        parent_ids = self.roots(parents)
        kwargs = self._op_kwargs(opcode)
        node_id = self.store.add(
            "mutable_construction" if mutable else "construction",
            parents=parent_ids,
            **kwargs,
        )
        if mutable:
            object_id = self.new_object()
            self.object_heads[object_id] = node_id
            return SourceRef(node_id, object_id)
        return SourceRef(node_id)

    def roots(self, refs: Iterable[SourceRef | int | None]) -> list[int]:
        roots: list[int] = []
        for ref in refs:
            if ref is None:
                continue
            if isinstance(ref, SourceRef):
                roots.append(ref.node_id)
                if ref.object_id is not None and ref.object_id in self.object_heads:
                    roots.append(self.object_heads[ref.object_id])
            else:
                roots.append(int(ref))
        return list(dict.fromkeys(roots))

    def add_mutation(
        self,
        opcode: Any,
        target: SourceRef | None,
        *,
        operands: Iterable[SourceRef | None] = (),
        detail: str | None = None,
    ) -> SourceRef:
        object_id = target.object_id if target is not None else None
        parents: list[SourceRef | int | None] = [target]
        parents.extend(operands)
        kwargs = self._op_kwargs(opcode)
        node_id = self.store.add(
            "mutation",
            parents=self.roots(parents),
            detail=detail,
            **kwargs,
        )
        if object_id is None:
            object_id = self.new_object()
        self.object_heads[object_id] = node_id
        return SourceRef(node_id, object_id)

    def record_put(self, opcode: Any, memo_key: int, ref: SourceRef | None) -> SourceRef:
        if ref is None:
            ref = self.atomic_ref(opcode, kind="unresolved_memo_value")
        kwargs = self._op_kwargs(opcode)
        put_node = self.store.add("memo_put", parents=self.roots([ref]), **kwargs)
        bound_ref = SourceRef(put_node, ref.object_id)
        self.memo[memo_key] = MemoBinding(
            ref=bound_ref,
            put_node_id=put_node,
            opcode_index=kwargs["opcode_index"],
        )
        return bound_ref

    def record_get(self, opcode: Any, memo_key: int) -> SourceRef:
        binding = self.memo.get(memo_key)
        kwargs = self._op_kwargs(opcode)
        if binding is None:
            node_id = self.store.add("missing_memo_get", **kwargs)
            return SourceRef(node_id)
        parents: list[int | SourceRef] = [binding.put_node_id, binding.ref]
        if binding.ref.object_id is not None:
            parents.append(binding.ref)  # roots() also adds the current object head
        node_id = self.store.add("memo_get", parents=self.roots(parents), **kwargs)
        return SourceRef(node_id, binding.ref.object_id)

    def record_occurrence(
        self,
        *,
        kind: Literal["import", "call"],
        opcode: Any,
        roots: Iterable[SourceRef | int | None],
        inputs: Iterable[tuple[str, Iterable[SourceRef | int | None]]] = (),
        detail: str | None = None,
        node: Any = None,
    ) -> Occurrence:
        kwargs = self._op_kwargs(opcode)
        root_ids = self.roots(roots)
        provenance_id = self.store.add(
            kind,
            parents=root_ids,
            detail=detail,
            **kwargs,
        )
        idx = kwargs["opcode_index"]
        span = kwargs["trigger"]
        start = "none" if span is None else span.start
        occurrence_id = f"{kind}:op-{idx}:{kwargs['opcode']}@{start}"
        occurrence_inputs = tuple(
            OccurrenceInput(role=role, roots=tuple(self.roots(input_roots)))
            for role, input_roots in inputs
        )
        occurrence = Occurrence(
            id=occurrence_id,
            kind=kind,
            opcode=kwargs["opcode"],
            opcode_index=idx,
            trigger=span,
            provenance_id=provenance_id,
            inputs=occurrence_inputs,
            detail=detail,
        )
        # Defensive: an id collision means two real opcodes got the same index.
        suffix = 2
        base_id = occurrence_id
        while occurrence_id in self.occurrences:
            occurrence_id = f"{base_id}#{suffix}"
            suffix += 1
        if occurrence_id != base_id:
            occurrence = replace(occurrence, id=occurrence_id)
        self.occurrences[occurrence_id] = occurrence
        if node is not None:
            try:
                setattr(node, OCCURRENCE_ATTR, occurrence_id)
            except Exception:  # noqa: BLE001
                pass
        return occurrence

    def evidence_for_node(self, node: Any, *, expand: bool = True) -> dict[str, Any] | None:
        occurrence_id = getattr(node, OCCURRENCE_ATTR, None)
        occurrence = self.occurrences.get(occurrence_id) if occurrence_id else None
        if occurrence is None:
            return None
        cached = self._evidence_cache.get(occurrence_id)
        if cached is not None:
            return cached
        data = occurrence.to_dict(self.store, expand=expand)
        if expand:
            data["sources"] = [EvidenceView(source) for source in data.get("sources", [])]
        view = EvidenceView(data)
        if expand:
            self._evidence_cache[occurrence_id] = view
        return view

    def compact_dict(self) -> dict[str, Any]:
        return {
            "provenance": self.store.to_dict(),
            "occurrences": {
                oid: occ.to_dict(self.store, expand=False)
                for oid, occ in self.occurrences.items()
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return self.compact_dict()

    def to_json(self, **json_kwargs: Any) -> str:
        json_kwargs.setdefault("separators", (",", ":"))
        return json.dumps(self.compact_dict(), **json_kwargs)

    def storage_bytes(self) -> int:
        return len(self.to_json().encode("utf-8"))


def get_occurrence_id(node: Any) -> str | None:
    return getattr(node, OCCURRENCE_ATTR, None)


def attach_source_ref(node: Any, ref: SourceRef | None) -> None:
    if node is None:
        return
    if ref is None:
        try:
            delattr(node, SOURCE_REF_ATTR)
        except AttributeError:
            pass
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        setattr(node, SOURCE_REF_ATTR, ref)
    except Exception:  # noqa: BLE001
        pass


def get_source_ref(node: Any) -> SourceRef | None:
    return getattr(node, SOURCE_REF_ATTR, None)


# Descriptive public aliases.  The implementation calls the running collector a
# tracker; callers asking for an index/report can use either name.
EvidenceIndex = EvidenceTracker
SourceEvidence = EvidenceTracker
Evidence = EvidenceTracker
SourceSpan = SourceRange
SourceSpan = SourceRange
ByteRange = SourceRange
ValueProvenance = ProvenanceNode
