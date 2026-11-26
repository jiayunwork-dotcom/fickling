"""Tests for byte-level provenance/evidence in static analysis reports."""

from __future__ import annotations

import builtins
import io
import json
import os
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase, main, mock

import fickling.cli as cli
from fickling.analysis import Severity, check_safety
from fickling.evidence import SourceRange
from fickling.fickle import (
    AddItems,
    Append,
    BinGet,
    EmptyDict,
    EmptyList,
    EmptySet,
    Get,
    Global,
    Interpreter,
    InterpreterLimits,
    Mark,
    Memoize,
    NoneOpcode,
    Pickled,
    Pop,
    Proto,
    Put,
    Reduce,
    SetItem,
    ShortBinUnicode,
    StackGlobal,
    Stop,
    Tuple,
    TupleOne,
)


def reload_opcodes(opcodes):
    """Serialize instruction fixtures and parse them with real byte positions."""
    data = Pickled(opcodes).dumps()
    return data, Pickled.load(data)


def results_for_occurrence(results, occurrence_id):
    return [r for r in results.results if r.occurrence_id == occurrence_id]


def unique_call_results(results, trigger_prefix="system("):
    return [
        r
        for r in results.results
        if r.evidence is not None
        and r.location is not None
        and r.location["kind"] == "call"
        and r.trigger
        and r.trigger.startswith(trigger_prefix)
    ]


class SourceRangeTest(TestCase):
    def test_left_closed_right_open_validation(self):
        rng = SourceRange(2, 5)
        self.assertEqual(rng, (2, 5))
        self.assertEqual(rng.start, 2)
        self.assertEqual(rng.end, 5)
        self.assertEqual(rng.tuple, (2, 5))
        self.assertEqual(rng.to_list(), [2, 5])
        self.assertEqual(rng.slice(b"0123456789"), b"234")
        with self.assertRaises(ValueError):
            SourceRange(4, 3)


class ImportAndReduceEvidenceTest(TestCase):
    def test_global_and_reduce_ranges_point_at_original_bytes(self):
        data, pickled = reload_opcodes(
            [
                Proto.create(4),
                Global.create("os", "system"),
                Mark(),
                ShortBinUnicode("id"),
                Tuple(),
                Reduce(),
                Stop(),
            ]
        )
        results = check_safety(pickled, evidence=True)

        global_op = next(op for op in pickled if isinstance(op, Global))
        reduce_op = next(op for op in pickled if isinstance(op, Reduce))
        global_result = next(
            r
            for r in results.results
            if r.evidence is not None and r.location and r.location["opcode"] == "GLOBAL"
        )
        call_result = next(
            r
            for r in results.results
            if r.evidence is not None and r.location and r.location["opcode"] == "REDUCE"
        )

        self.assertEqual(global_result.location["range"], [global_op.pos, global_op.pos + len(global_op.data)])
        self.assertEqual(call_result.location["range"], [reduce_op.pos, reduce_op.pos + 1])
        self.assertEqual(data[global_result.location["start"] : global_result.location["end"]], global_op.data)
        self.assertEqual(data[call_result.location["start"] : call_result.location["end"]], b"R")

        module_source = next(s for s in global_result.evidence["sources"] if s["role"] == "module")
        attr_source = next(s for s in global_result.evidence["sources"] if s["role"] == "attribute")
        module_range = module_source["value_ranges"][0]
        attr_range = attr_source["value_ranges"][0]
        self.assertEqual(data[module_range[0] : module_range[1]], b"os")
        self.assertEqual(data[attr_range[0] : attr_range[1]], b"system")

        arg_source = next(s for s in call_result.evidence["sources"] if s["role"] == "argument[0]")
        arg_range = arg_source["value_ranges"][0]
        self.assertEqual(data[arg_range[0] : arg_range[1]], b"id")

        # JSON summary is serializable and retains the occurrence.
        encoded = json.dumps(results.to_dict())
        self.assertIn(global_result.occurrence_id, encoded)
        self.assertIn(call_result.occurrence_id, encoded)

    def test_stack_global_uses_pushed_module_and_attribute_ranges(self):
        payload_module = "fickling_evidence_fake_module"
        data, pickled = reload_opcodes(
            [
                Proto.create(4),
                ShortBinUnicode(payload_module),
                Memoize(),
                ShortBinUnicode("danger"),
                Memoize(),
                StackGlobal(),
                Stop(),
            ]
        )
        results = check_safety(pickled, evidence=True)
        import_result = next(
            r
            for r in results.results
            if r.location and r.location["opcode"] == "STACK_GLOBAL" and r.evidence is not None
        )
        self.assertEqual(data[import_result.location["start"]], ord("\x93"))
        module_source = next(s for s in import_result.evidence["sources"] if s["role"] == "module")
        attr_source = next(s for s in import_result.evidence["sources"] if s["role"] == "attribute")
        self.assertEqual(
            data[slice(*module_source["value_ranges"][0])], payload_module.encode()
        )
        self.assertEqual(data[slice(*attr_source["value_ranges"][0])], b"danger")
        self.assertGreaterEqual(len(import_result.evidence["trace_ranges"]), 1)


class MemoEvidenceTest(TestCase):
    def test_overwritten_memo_slot_does_not_rewrite_old_call_evidence(self):
        data, pickled = reload_opcodes(
            [
                Proto.create(2),
                Global.create("os", "system"),
                Put(1),
                ShortBinUnicode("old-value"),
                Put(0),
                Get(1),
                Mark(),
                Get(0),
                Tuple(),
                Reduce(),
                ShortBinUnicode("new-value"),
                Put(0),
                Get(1),
                Mark(),
                Get(0),
                Tuple(),
                Reduce(),
                Stop(),
            ]
        )
        results = check_safety(pickled, evidence=True)
        calls = unique_call_results(results)
        self.assertEqual(len(calls), 2)
        first, second = sorted(calls, key=lambda r: r.location["opcode_index"])

        first_arg = next(s for s in first.evidence["sources"] if s["role"] == "argument[0]")
        second_arg = next(s for s in second.evidence["sources"] if s["role"] == "argument[0]")
        first_value_range = first_arg["value_ranges"][0]
        second_value_range = second_arg["value_ranges"][0]
        self.assertEqual(data[slice(*first_value_range)], b"old-value")
        self.assertEqual(data[slice(*second_value_range)], b"new-value")

        put_zero_ops = [op for op in pickled if isinstance(op, Put) and op.arg == 0]
        first_put_range = [put_zero_ops[0].pos, put_zero_ops[0].pos + len(put_zero_ops[0].data)]
        second_put_range = [put_zero_ops[1].pos, put_zero_ops[1].pos + len(put_zero_ops[1].data)]
        self.assertIn(first_put_range, first.evidence["trace_ranges"])
        self.assertNotIn(second_put_range, first.evidence["trace_ranges"])
        self.assertIn(second_put_range, second.evidence["trace_ranges"])

        new_const = next(op for op in pickled if isinstance(op, ShortBinUnicode) and op.arg == "new-value")
        new_value_range = [new_const.pos + 2, new_const.pos + len(new_const.data)]
        self.assertNotIn(new_value_range, first.evidence["byte_ranges"])

    def test_put_get_memoize_chain_is_retained(self):
        data, pickled = reload_opcodes(
            [
                Proto.create(4),
                ShortBinUnicode("chain"),
                Memoize(),  # memo 0
                BinGet(0),
                Memoize(),  # memo 1
                BinGet(1),
                Memoize(),  # memo 2
                Pop(),
                Global.create("builtins", "print"),
                Mark(),
                BinGet(2),
                Tuple(),
                Reduce(),
                Stop(),
            ]
        )
        interpreter = Interpreter(pickled, evidence=True)
        interpreter.run()
        occurrence = next(o for o in interpreter.evidence.occurrences.values() if o.kind == "call")
        evidence = occurrence.to_dict(interpreter.evidence.store)
        opcode_names = {
            interpreter.evidence.store.nodes[node_id].opcode
            for node_id in range(len(interpreter.evidence.store.nodes))
        }
        self.assertIn("MEMOIZE", opcode_names)
        self.assertIn("BINGET", opcode_names)
        # Three MEMOIZE and three BINGET instructions contribute trace ranges.
        self.assertGreaterEqual(len(evidence["trace_ranges"]), 7)
        self.assertEqual(data[slice(*evidence["value_ranges"][0])], b"chain")


class AliasMutationEvidenceTest(TestCase):
    def test_aliased_list_mutation_before_call_is_included_and_later_edit_excluded(self):
        data, pickled = reload_opcodes(
            [
                Proto.create(4),
                # An unrelated constant with the same value as the real append.
                ShortBinUnicode("before"),
                Pop(),
                EmptyList(),
                Memoize(),
                BinGet(0),
                ShortBinUnicode("before"),
                Append(),
                Global.create("os", "system"),
                Mark(),
                BinGet(0),
                Tuple(),
                Reduce(),
                BinGet(0),
                ShortBinUnicode("after-call"),
                Append(),
                Stop(),
            ]
        )
        results = check_safety(pickled, evidence=True)
        call = unique_call_results(results)[0]
        arg = next(s for s in call.evidence["sources"] if s["role"] == "argument[0]")

        before_constants = [
            op for op in pickled if isinstance(op, ShortBinUnicode) and op.arg == "before"
        ]
        unrelated_range = [before_constants[0].pos + 2, before_constants[0].pos + len(before_constants[0].data)]
        actual_range = [before_constants[1].pos + 2, before_constants[1].pos + len(before_constants[1].data)]
        after_op = next(op for op in pickled if isinstance(op, ShortBinUnicode) and op.arg == "after-call")
        after_range = [after_op.pos + 2, after_op.pos + len(after_op.data)]

        self.assertIn(actual_range, arg["value_ranges"])
        self.assertNotIn(unrelated_range, arg["value_ranges"])
        self.assertNotIn(unrelated_range, call.evidence["byte_ranges"])
        self.assertNotIn(after_range, call.evidence["byte_ranges"])
        self.assertTrue(any(r[0] <= before_constants[1].pos < r[1] for r in arg["trace_ranges"]))
        self.assertFalse(any(r[0] <= after_op.pos < r[1] for r in call.evidence["trace_ranges"]))

    def test_aliased_dict_mutation_versions_are_snapshotted(self):
        data, pickled = reload_opcodes(
            [
                Proto.create(4),
                ShortBinUnicode("shared-key"),
                Pop(),
                EmptyDict(),
                Memoize(),
                BinGet(0),
                ShortBinUnicode("key"),
                ShortBinUnicode("before-call"),
                SetItem(),
                Global.create("os", "system"),
                Mark(),
                BinGet(0),
                Tuple(),
                Reduce(),
                BinGet(0),
                ShortBinUnicode("key2"),
                ShortBinUnicode("after-call"),
                SetItem(),
                Stop(),
            ]
        )
        results = check_safety(pickled, evidence=True)
        call = unique_call_results(results)[0]
        flat = call.evidence["byte_ranges"]

        before_value = next(
            op for op in pickled if isinstance(op, ShortBinUnicode) and op.arg == "before-call"
        )
        after_value = next(
            op for op in pickled if isinstance(op, ShortBinUnicode) and op.arg == "after-call"
        )
        unrelated = next(
            op for op in pickled if isinstance(op, ShortBinUnicode) and op.arg == "shared-key"
        )
        before_range = [before_value.pos + 2, before_value.pos + len(before_value.data)]
        after_range = [after_value.pos + 2, after_value.pos + len(after_value.data)]
        unrelated_range = [unrelated.pos + 2, unrelated.pos + len(unrelated.data)]

        self.assertIn(before_range, flat)
        self.assertNotIn(after_range, flat)
        self.assertNotIn(unrelated_range, flat)


class OccurrenceDedupTest(TestCase):
    def test_identical_code_text_keeps_two_locations(self):
        opcodes = [
            Proto.create(4),
            Global.create("os", "system"),
            Memoize(),
            ShortBinUnicode("id"),
            TupleOne(),
            Reduce(),
            Pop(),
            BinGet(0),
            ShortBinUnicode("id"),
            TupleOne(),
            Reduce(),
            Stop(),
        ]
        _, pickled = reload_opcodes(opcodes)

        off = check_safety(pickled)
        self.assertEqual(len(unique_call_results(off)), 0)  # evidence-less helper filters None
        off_system = [r for r in off.results if r.trigger == "system('id')"]
        self.assertEqual(len(off_system), 1)

        on = check_safety(pickled, evidence=True)
        calls = unique_call_results(on)
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0].occurrence_id, calls[1].occurrence_id)
        self.assertNotEqual(calls[0].location["start"], calls[1].location["start"])

        interpreter = Interpreter(pickled, evidence=True)
        interpreter.run()
        interpreted_call_ids = {
            oid for oid, occ in interpreter.evidence.occurrences.items() if occ.kind == "call"
        }
        analyzer_call_ids = {r.occurrence_id for r in calls}
        self.assertEqual(analyzer_call_ids, interpreted_call_ids)

        report = on.to_dict()
        finding_ids = {f["occurrence_id"] for f in report["findings"] if f.get("location", {}).get("kind") == "call"}
        self.assertTrue(analyzer_call_ids.issubset(finding_ids))
        self.assertEqual(set(report["evidence_by_occurrence"]), {
            r.occurrence_id for r in on.results if r.evidence is not None
        })

    def test_identical_import_text_keeps_two_locations(self):
        opcodes = [Proto.create(4)]
        for _ in range(2):
            opcodes.extend(
                [
                    ShortBinUnicode("definitely_not_std_evidence"),
                    ShortBinUnicode("func"),
                    StackGlobal(),
                    Pop(),
                ]
            )
        opcodes.extend([NoneOpcode(), Stop()])
        _, pickled = reload_opcodes(opcodes)

        off = [r for r in check_safety(pickled).results if r.analysis_name == "NonStandardImports"]
        on_report = check_safety(pickled, evidence=True)
        on = [r for r in on_report.results if r.analysis_name == "NonStandardImports"]
        self.assertEqual(len(off), 1)
        self.assertEqual(len(on), 2)
        self.assertNotEqual(on[0].occurrence_id, on[1].occurrence_id)

    def test_same_location_shared_by_rules_keeps_one_identity(self):
        _, pickled = reload_opcodes(
            [
                Proto.create(4),
                Global.create("builtins", "eval"),
                Mark(),
                ShortBinUnicode("1"),
                Tuple(),
                Reduce(),
                Stop(),
            ]
        )
        results = check_safety(pickled, evidence=True)
        call_ids = {
            r.occurrence_id
            for r in results.results
            if r.location and r.location["kind"] == "call" and r.trigger and "eval" in r.trigger
        }
        self.assertEqual(len(call_ids), 1)
        same_call = results_for_occurrence(results, next(iter(call_ids)))
        # BadCalls and OvertlyBadEvals both hit this REDUCE occurrence.
        self.assertGreaterEqual(len(same_call), 2)
        self.assertTrue(all(r.evidence is not None for r in same_call))

        import_ids = {
            r.occurrence_id
            for r in results.results
            if r.location and r.location["kind"] == "import" and r.trigger == "from builtins import eval"
        }
        self.assertEqual(len(import_ids), 1)
        same_import = results_for_occurrence(results, next(iter(import_ids)))
        self.assertGreaterEqual({r.analysis_name for r in same_import}, {"UnsafeImports", "UnsafeImportsML"})


class JsonCompatibilityTest(TestCase):
    def test_evidence_off_keeps_original_json_shape(self):
        dangerous = Pickled.load(pickle_dumps_dangerous())
        benign = Pickled.load(__import__("pickle").dumps([1, {"x": 2}, "ok"]))

        for pickled in (dangerous, benign):
            off = check_safety(pickled).to_dict()
            self.assertEqual(
                set(off),
                {"severity", "analysis", "detailed_results"},
            )
            text = json.dumps(off)
            self.assertNotIn("occurrence_id", text)
            self.assertNotIn("byte_ranges", text)

            on = check_safety(pickled, evidence=True)
            self.assertEqual(on.severity, check_safety(pickled).severity)
            on_dict = on.to_dict()
            self.assertIn("findings", on_dict)
            self.assertIn("evidence", on_dict)
            json.dumps(on_dict)

    def test_evidence_mode_does_not_change_severity_on_bypass_style_fixture(self):
        pickled = Pickled(
            [
                Proto.create(4),
                ShortBinUnicode("pty"),
                Memoize(),
                ShortBinUnicode("spawn"),
                Memoize(),
                StackGlobal(),
                Memoize(),
                ShortBinUnicode("id"),
                Memoize(),
                TupleOne(),
                Memoize(),
                Reduce(),
                Memoize(),
                Stop(),
            ]
        )
        off = check_safety(pickled)
        on = check_safety(pickled, evidence=True)
        self.assertEqual(on.severity, off.severity)
        self.assertGreater(on.severity, Severity.LIKELY_SAFE)
        self.assertTrue(any(r.evidence for r in on.results if r.analysis_name == "UnsafeImports"))


class StaticSafetySentinelTest(TestCase):
    def test_no_import_deserialization_or_payload_call(self):
        sentinel = Path(tempfile.gettempdir()) / "fickling-evidence-sentinel"
        if sentinel.exists():
            sentinel.unlink()
        payload_module = "fickling_evidence_import_sentinel_does_not_exist"
        data, pickled = reload_opcodes(
            [
                Proto.create(4),
                ShortBinUnicode(payload_module),
                ShortBinUnicode("load"),
                StackGlobal(),
                Mark(),
                ShortBinUnicode(f"touch {sentinel}"),
                Tuple(),
                Reduce(),
                Stop(),
            ]
        )

        real_import = builtins.__import__
        imported: list[str] = []

        def guarding_import(name, *args, **kwargs):
            imported.append(name)
            if name == payload_module:
                raise AssertionError("evidence analysis imported a pickle-declared module")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarding_import):
            with mock.patch("os.system") as system_call:
                results = check_safety(pickled, evidence=True)
                system_call.assert_not_called()
        self.assertNotIn(payload_module, imported)
        self.assertGreater(results.severity, Severity.LIKELY_SAFE)

        # A second unmocked run proves the static check itself did not execute
        # the `touch` payload.
        check_safety(Pickled.load(data), evidence=True)
        self.assertFalse(sentinel.exists())


class ScaleAndCycleEvidenceTest(TestCase):
    def test_cycles_complete_and_serialize(self):
        cyclic_list = Pickled(
            [Proto(2), EmptyList(), Memoize(), Get(0), Append(), Stop()]
        )
        cyclic_dict = Pickled(
            [
                Proto(2),
                EmptyDict(),
                Memoize(),
                ShortBinUnicode("self"),
                Get(0),
                SetItem(),
                Stop(),
            ]
        )
        cyclic_set = Pickled(
            [Proto(4), EmptySet(), Memoize(), Mark(), Get(0), AddItems(), Stop()]
        )
        for pickled in (cyclic_list, cyclic_dict):
            interpreter = Interpreter(pickled, evidence=True)
            interpreter.run()
            report = check_safety(pickled, evidence=True).to_dict()
            json.dumps(report)

        # A self-keyed/self-member set is the impossible-cycle fixture.  The
        # symbolic interpreter records the interpretation error, but evidence
        # mode must still let AnalysisResults/JSON generation complete.
        report = check_safety(cyclic_set, evidence=True).to_dict()
        json.dumps(report)
        normal = check_safety(cyclic_set)
        self.assertGreater(normal.severity, Severity.LIKELY_SAFE)
        self.assertTrue(any("malformed opcode" in (r.message or "") for r in normal.results))

    def test_1000_and_2000_memo_reuses_complete_with_linear_graph(self):
        metrics = []
        for n in (1000, 2000):
            pickled = self.chained_memo_pickle(n)
            started = time.perf_counter()
            interpreter = Interpreter(pickled, evidence=True)
            interpreter.run()
            elapsed = time.perf_counter() - started

            compact = json.dumps(interpreter.evidence.compact_dict())
            occurrence = next(
                occ for occ in interpreter.evidence.occurrences.values() if occ.kind == "call"
            )
            expanded = json.dumps(occurrence.to_dict(interpreter.evidence.store))
            trace_count = len(occurrence.to_dict(interpreter.evidence.store)["trace_ranges"])

            # A persistent DAG stores one node/opcode and one parent edge per
            # chain step.  The naive copy-every-history design would use O(n^2)
            # range slots; this records that comparison for the terminal demo.
            version_count = 2 * n + 2
            naive_copied_slots = version_count * (version_count + 1) // 2
            metrics.append(
                {
                    "memo_reuses": n,
                    "seconds": round(elapsed, 6),
                    "nodes": len(interpreter.evidence.store.nodes),
                    "compact_json_bytes": len(compact),
                    "expanded_call_json_bytes": len(expanded),
                    "expanded_trace_ranges": trace_count,
                    "persistent_parent_edges": version_count,
                    "naive_copied_history_slots": naive_copied_slots,
                }
            )
            self.assertLess(elapsed, 5.0)
            self.assertGreaterEqual(trace_count, 2 * n)
            self.assertLess(len(compact), 1_000_000)
            json.dumps(interpreter.evidence.compact_dict())

        print("\nEvidence storage comparison:")
        for row in metrics:
            print(json.dumps(row, sort_keys=True))

    @staticmethod
    def chained_memo_pickle(n: int) -> Pickled:
        opcodes = [Proto.create(4), ShortBinUnicode("source"), Memoize()]
        for i in range(n):
            opcodes.extend([BinGet(i), Memoize(), Pop()])
        opcodes.extend(
            [
                Global.create("os", "system"),
                Mark(),
                BinGet(n),
                Tuple(),
                Reduce(),
                Stop(),
            ]
        )
        return Pickled(opcodes)

    def test_same_slot_1000_and_2000_gets_with_high_evidence_limit(self):
        for n in (1000, 2000):
            opcodes = [Proto.create(4), ShortBinUnicode("x"), Memoize()]
            for _ in range(n):
                opcodes.extend([BinGet(0), Pop()])
            opcodes.append(Stop())
            interpreter = Interpreter(
                Pickled(opcodes),
                evidence=True,
                limits=InterpreterLimits(max_get_ratio=10**9),
            )
            interpreter.run()
            self.assertEqual(len(interpreter.evidence.store.nodes), n + 2)


class CliEvidenceTest(TestCase):
    def test_cli_evidence_output_and_exit_code(self):
        data, _ = reload_opcodes(
            [
                Proto.create(4),
                Global.create("os", "system"),
                Mark(),
                ShortBinUnicode("id"),
                Tuple(),
                Reduce(),
                Stop(),
            ]
        )
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as handle:
            handle.write(data)
            path = handle.name
        try:
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = cli.main(
                    ["fickling", "--check-safety", "--evidence", "--print-results", path]
                )
            output = stdout.getvalue()
            self.assertEqual(code, 1)
            self.assertIn('"occurrence_id"', output)
            self.assertIn('"byte_ranges"', output)
            self.assertIn("REDUCE", output)
        finally:
            Path(path).unlink()


def pickle_dumps_dangerous() -> bytes:
    import pickle

    class EvidencePayload:
        def __reduce__(self):
            return os.system, ("echo fickling-evidence-sample",)

    return pickle.dumps(EvidencePayload())


if __name__ == "__main__":
    main()
