"""Tests for the explicit shared-memo object-stream scanning mode."""

from __future__ import annotations

import ast
import json
import pickle
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import fickling.fickle as op
from fickling.analysis import Analyzer, Severity
from fickling.cli import main
from fickling.constants import EXIT_ERROR, EXIT_UNSAFE
from fickling.fickle import (
    Interpreter,
    Pickled,
    SharedMemoInterpreter,
    SharedMemoState,
    StackedPickle,
)
from fickling.loader import scan_file, scan_shared_memo_stream
from test.test_scan_api import Payload as RepositoryPayload

SIDE_EFFECTS: list[tuple] = []


def sentinel_callable(*args):
    """Static scans must never invoke this; tests use it as a side-effect probe."""
    SIDE_EFFECTS.append(args)
    return ("sentinel-result", args)


def pickle_segment(*opcodes) -> bytes:
    return Pickled(list(opcodes)).dumps()


def os_system_put_segment() -> bytes:
    return pickle_segment(
        op.Proto(4),
        op.Global.create("os", "system"),
        op.BinPut(0),
        op.Stop(),
    )


def os_system_call_segment(command: str = "echo shared-memo") -> bytes:
    return pickle_segment(
        op.Proto(4),
        op.BinGet(0),
        op.ShortBinUnicode(command),
        op.TupleOne(),
        op.Reduce(),
        op.Stop(),
    )


def memo_get_segment() -> bytes:
    return pickle_segment(op.Proto(4), op.BinGet(0), op.Stop())


class ImportBlocker:
    """Meta-path guard proving scanning does not import payload globals."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "fickling_static_scan_must_not_import":
            raise AssertionError(f"static scanner imported payload module {fullname}")


class TestSharedMemoSemantics(unittest.TestCase):
    def test_put_get_and_memoize_follow_python_311_memo_numbering(self):
        # An explicit PUT(5) adds one dict entry.  Python 3.11 MEMOIZE then
        # uses len(memo), hence key 1 rather than max-key + 1 = 6.
        first = pickle_segment(
            op.Proto(4),
            op.ShortBinUnicode("explicit-five"),
            op.BinPut(5),
            op.ShortBinUnicode("memoize-one"),
            op.Memoize(),
            op.Stop(),
        )
        second = pickle_segment(
            op.Proto(4),
            op.BinGet(1),
            op.BinGet(5),
            op.TupleTwo(),
            op.Stop(),
        )

        state = SharedMemoState()
        first_pickled = next(StackedPickle.iter_segments(BytesIO(first)))
        interpreter = state.interpreter(first_pickled)
        interpreter.run()
        self.assertEqual(set(state.memo), {1, 5})

        second_pickled = next(StackedPickle.iter_segments(BytesIO(second)))
        interpreter = state.interpreter(second_pickled)
        interpreter.run()
        rendered = ast.unparse(interpreter.to_ast())
        self.assertIn("memoize-one", rendered)
        self.assertIn("explicit-five", rendered)

    def test_interpreter_is_the_public_shared_state_implementation(self):
        state = SharedMemoState()
        pickled = Pickled([op.Proto(4), op.NoneOpcode(), op.Memoize(), op.Stop()])
        interpreter = state.interpreter(pickled)
        self.assertIsInstance(interpreter, SharedMemoInterpreter)
        self.assertIs(interpreter.memory, state.memo)
        self.assertIsInstance(interpreter, Interpreter)

    def test_cross_segment_call_is_reported_only_in_calling_segment(self):
        stream = os_system_put_segment() + os_system_call_segment()
        result = scan_shared_memo_stream(stream, graceful=True)

        self.assertEqual(len(result.results), 2)
        self.assertTrue(result.stream_complete)
        self.assertGreaterEqual(result.results[0].severity, Severity.LIKELY_UNSAFE)
        call_findings = [
            item for item in result.results[1].results if item.analysis_name == "OvertlyBadEval"
        ]
        self.assertTrue(call_findings)
        self.assertEqual(call_findings[0].trigger, "os.system")
        self.assertGreaterEqual(call_findings[0].severity, Severity.LIKELY_UNSAFE)

    def test_getting_inherited_value_without_call_is_control(self):
        stream = os_system_put_segment() + memo_get_segment()
        result = scan_shared_memo_stream(stream, graceful=True)

        self.assertEqual(len(result.results), 2)
        self.assertEqual(result.results[1].severity, Severity.LIKELY_SAFE)
        self.assertEqual(result.results[1].pickled.properties.calls, [])
        # The dangerous import remains a first-segment report only.
        self.assertTrue(
            any(item.analysis_name == "UnsafeImports" for item in result.results[0].results)
        )

    def test_retrieving_previous_call_result_does_not_duplicate_call(self):
        call_then_memoize = pickle_segment(
            op.Proto(4),
            op.Global.create("builtins", "len"),
            op.EmptyList(),
            op.TupleOne(),
            op.Reduce(),
            op.Memoize(),
            op.Stop(),
        )
        stream = call_then_memoize + memo_get_segment()
        result = scan_shared_memo_stream(stream, graceful=True)

        self.assertEqual(len(result.results[0].pickled.properties.calls), 1)
        self.assertEqual(result.results[1].pickled.properties.calls, [])
        self.assertEqual(result.results[1].severity, Severity.LIKELY_SAFE)

    def test_shared_list_and_dict_mutations_reach_later_alias_arguments(self):
        list_create = pickle_segment(op.Proto(4), op.EmptyList(), op.Memoize(), op.Stop())
        list_mutate = pickle_segment(
            op.Proto(4),
            op.BinGet(0),
            op.ShortBinUnicode("later-added"),
            op.Append(),
            op.Stop(),
        )
        list_consume = pickle_segment(
            op.Proto(4),
            op.Global.create("builtins", "tuple"),
            op.BinGet(0),
            op.TupleOne(),
            op.Reduce(),
            op.Stop(),
        )
        list_stream = list_create + list_mutate + list_consume
        result = scan_shared_memo_stream(list_stream, graceful=True)
        self.assertEqual(result.errors, [])
        self.assertEqual(ast.unparse(result.results[0].pickled.ast), "result = []")
        self.assertIn("later-added", ast.unparse(result.results[2].pickled.ast))

        # The hand-built stream is valid for a real sequential Unpickler too.
        unpickler = pickle.Unpickler(BytesIO(list_stream))
        real_values = [unpickler.load() for _ in range(3)]
        self.assertEqual(real_values[2], ("later-added",))

        dict_create = pickle_segment(op.Proto(4), op.EmptyDict(), op.Memoize(), op.Stop())
        dict_set_a = pickle_segment(
            op.Proto(4),
            op.BinGet(0),
            op.ShortBinUnicode("a"),
            op.ShortBinUnicode("1"),
            op.SetItem(),
            op.Stop(),
        )
        dict_set_b = pickle_segment(
            op.Proto(4),
            op.BinGet(0),
            op.ShortBinUnicode("b"),
            op.ShortBinUnicode("2"),
            op.SetItem(),
            op.Stop(),
        )
        dict_consume = pickle_segment(
            op.Proto(4),
            op.Global.create("builtins", "len"),
            op.BinGet(0),
            op.TupleOne(),
            op.Reduce(),
            op.Stop(),
        )
        dict_stream = dict_create + dict_set_a + dict_set_b + dict_consume
        result = scan_shared_memo_stream(dict_stream, graceful=True)
        self.assertEqual(result.errors, [])
        self.assertEqual(ast.unparse(result.results[0].pickled.ast), "result = {}")
        later_ast = ast.unparse(result.results[3].pickled.ast)
        self.assertIn("'a': '1'", later_ast)
        self.assertIn("'b': '2'", later_ast)

        unpickler = pickle.Unpickler(BytesIO(dict_stream))
        real_values = [unpickler.load() for _ in range(4)]
        self.assertEqual(real_values[3], 2)

    def test_cyclic_reference_can_be_created_across_segments(self):
        create = pickle_segment(op.Proto(4), op.EmptyList(), op.BinPut(0), op.Stop())
        append_self = pickle_segment(
            op.Proto(4),
            op.BinGet(0),
            op.BinGet(0),
            op.Append(),
            op.Stop(),
        )
        retrieve = pickle_segment(op.Proto(4), op.BinGet(0), op.Stop())
        result = scan_shared_memo_stream(create + append_self + retrieve, graceful=True)
        self.assertEqual(result.errors, [])
        self.assertIn("...", ast.unparse(result.results[1].pickled.ast))
        self.assertEqual(ast.unparse(result.results[0].pickled.ast), "result = []")

    def test_crash_cycle_fixtures_scan_in_shared_mode(self):
        # Same symbolic shapes as test/test_crashes.py's cyclic fixtures.
        cyclic_list = Pickled(
            [op.Proto(2), op.EmptyList(), op.Memoize(), op.Get(0), op.Append(), op.Stop()]
        )
        cyclic_dict = Pickled(
            [
                op.Proto(2),
                op.EmptyDict(),
                op.Memoize(),
                op.ShortBinUnicode("self"),
                op.Get(0),
                op.SetItem(),
                op.Stop(),
            ]
        )
        for pickled in (cyclic_list, cyclic_dict):
            result = scan_shared_memo_stream(pickled.dumps(), graceful=True)
            self.assertTrue(result.stream_complete)
            self.assertEqual(result.errors, [])
            self.assertIn("...", ast.unparse(result.results[0].pickled.ast))

        impossible_dict_key = Pickled(
            [
                op.Proto(2),
                op.EmptyDict(),
                op.Memoize(),
                op.Get(0),
                op.ShortBinUnicode("value"),
                op.SetItem(),
                op.Stop(),
            ]
        )
        result = scan_shared_memo_stream(impossible_dict_key.dumps(), graceful=True)
        self.assertFalse(result.stream_complete)
        self.assertTrue(result.errors)

    def test_memo_overwrite_changes_only_later_target_resolution(self):
        overwrite_safe = pickle_segment(
            op.Proto(4),
            op.Global.create("builtins", "int"),
            op.BinPut(0),
            op.Stop(),
        )
        safe_call = pickle_segment(
            op.Proto(4),
            op.BinGet(0),
            op.ShortBinUnicode("42"),
            op.TupleOne(),
            op.Reduce(),
            op.Stop(),
        )
        stream = os_system_put_segment() + os_system_call_segment() + overwrite_safe + safe_call
        result = scan_shared_memo_stream(stream, graceful=True)

        old_call = [
            item for item in result.results[1].results if item.analysis_name == "OvertlyBadEval"
        ]
        self.assertEqual(old_call[0].trigger, "os.system")
        self.assertGreaterEqual(old_call[0].severity, Severity.LIKELY_UNSAFE)
        self.assertEqual(result.results[3].severity, Severity.LIKELY_SAFE)
        self.assertIn("int('42')", ast.unparse(result.results[3].pickled.ast))
        target = result.shared_memo_state.memo[0]._fickling_callable_target
        self.assertEqual(target, ("builtins", "int"))

    def test_historical_segment_ast_is_frozen_after_later_mutation(self):
        create = pickle_segment(op.Proto(4), op.EmptyList(), op.Memoize(), op.Stop())
        mutate = pickle_segment(
            op.Proto(4), op.BinGet(0), op.ShortBinUnicode("future"), op.Append(), op.Stop()
        )
        result = scan_shared_memo_stream(create + mutate, graceful=True)
        first_report_before = result.results[0].to_dict()
        self.assertEqual(ast.unparse(result.results[0].pickled.ast), "result = []")
        # Serializing again after the whole scan must not observe the mutation.
        self.assertEqual(result.results[0].to_dict(), first_report_before)
        self.assertEqual(ast.unparse(result.results[0].pickled.ast), "result = []")

    def test_interpreter_and_analyzer_share_target_state(self):
        state = SharedMemoState()
        put_pickled = Pickled.load(BytesIO(os_system_put_segment()))
        put_interpreter = state.interpreter(put_pickled)
        put_pickled._ast = put_interpreter.to_ast()

        call_pickled = Pickled.load(BytesIO(os_system_call_segment()))
        call_interpreter = state.interpreter(call_pickled)
        call_pickled._ast = call_interpreter.to_ast()

        analyzer = Analyzer.default_instance
        put_result = analyzer.analyze(
            put_pickled, shared_memo_state=state, interpreter=put_interpreter
        )
        call_result = analyzer.analyze(
            call_pickled, shared_memo_state=state, interpreter=call_interpreter
        )
        self.assertGreater(put_result.severity, Severity.LIKELY_SAFE)
        self.assertTrue(any(item.trigger == "os.system" for item in call_result.results))


class TestSharedMemoGrowthAndSafety(unittest.TestCase):
    def test_1000_and_2000_get_only_segments_do_not_copy_history_into_state(self):
        first = pickle_segment(
            op.Proto(4),
            op.Global.create("builtins", "int"),
            op.BinPut(0),
            op.Stop(),
        )
        short = memo_get_segment()
        reports = {}
        for count in (1000, 2000):
            result = scan_shared_memo_stream(first + short * count, graceful=True)
            self.assertEqual(len(result.results), count + 1)
            report = result.shared_memo_state.size_report()
            reports[count] = report
            self.assertEqual(report["memo_entries"], 1)
            self.assertEqual(report["identity_groups"], 1)
            self.assertEqual(report["named_targets"], 0)
            self.assertEqual(report["segments_completed"], count + 1)
            self.assertEqual(result.severity, Severity.LIKELY_SAFE)

        # The explicit memo/auxiliary state stays constant while segment count
        # and total processed opcodes double.  ScanResult intentionally retains
        # one compact AST/report per segment as historical output.
        self.assertEqual(reports[1000]["memo_entries"], reports[2000]["memo_entries"])
        self.assertEqual(reports[1000]["get_count"], 1000)
        self.assertEqual(reports[2000]["get_count"], 2000)
        self.assertEqual(reports[2000]["total_opcodes"] - reports[1000]["total_opcodes"], 3000)

    def test_scanning_does_not_import_external_object_or_execute_callable(self):
        SIDE_EFFECTS.clear()
        blocker = ImportBlocker()
        sys.meta_path.insert(0, blocker)
        try:
            external = pickle_segment(
                op.Proto(4),
                op.Global.create("fickling_static_scan_must_not_import", "danger"),
                op.BinPut(0),
                op.Stop(),
            )
            local_call = pickle_segment(
                op.Proto(4),
                op.Global.create(__name__, "sentinel_callable"),
                op.BinPut(1),
                op.Stop(),
                # Separate object segment that retrieves and calls it.
            ) + pickle_segment(
                op.Proto(4),
                op.BinGet(1),
                op.Mark(),
                op.ShortBinUnicode("must-not-run"),
                op.Tuple(),
                op.Reduce(),
                op.Stop(),
            )
            result = scan_shared_memo_stream(external + local_call, graceful=True)
            self.assertEqual(SIDE_EFFECTS, [])
            self.assertGreater(result.severity, Severity.LIKELY_SAFE)
        finally:
            sys.meta_path.remove(blocker)

    def test_repository_dangerous_payload_shape_is_detected_in_shared_mode(self):
        # Reuse the os.system REDUCE fixture already used by
        # test/test_scan_api.py and representative of test/test_bypasses.py.
        result = scan_shared_memo_stream(pickle.dumps(RepositoryPayload()), graceful=True)
        self.assertFalse(result.is_safe)
        self.assertGreater(result.severity, Severity.LIKELY_SAFE)


class TestSharedMemoFileAndCli(unittest.TestCase):
    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as temp:
            self.path = temp.name

    def tearDown(self):
        Path(self.path).unlink(missing_ok=True)

    def test_scan_file_keyword_aliases(self):
        Path(self.path).write_bytes(pickle.dumps({"ok": True}))
        for kwargs in (
            {"shared_memo": True},
            {"mode": "shared-memo"},
            {"shared_memo_stream": True},
            {"stream": "shared_memo"},
        ):
            with self.subTest(kwargs=kwargs):
                result = scan_file(self.path, graceful=True, **kwargs)
                self.assertEqual(result.mode, "shared_memo")
                self.assertTrue(result.stream_complete)

    def test_default_mode_remains_independent_for_concatenated_pickles(self):
        values = ([1, 2, 3, 4], ["a", "b", "c", "d"], 1234567)
        data = b"".join(pickle.dumps(value) for value in values)
        Path(self.path).write_bytes(data)

        independent = scan_file(self.path)
        shared = scan_file(self.path, shared_memo=True)
        self.assertEqual(independent.mode, "independent")
        self.assertEqual(len(independent.results), 3)
        self.assertEqual(shared.mode, "shared_memo")
        self.assertEqual(len(shared.results), 3)
        self.assertTrue(independent.is_safe)
        self.assertTrue(shared.is_safe)

    def test_cli_shared_memo_json_orders_segments_and_total_severity(self):
        Path(self.path).write_bytes(os_system_put_segment() + os_system_call_segment())
        json_path = self.path + ".json"
        try:
            exit_code = main(
                [
                    "fickling",
                    self.path,
                    "--check-safety",
                    "--shared-memo",
                    "--json-output",
                    json_path,
                ]
            )
            self.assertEqual(exit_code, EXIT_UNSAFE)
            encoded = json.loads(Path(json_path).read_text())
            self.assertEqual(encoded["mode"], "shared_memo")
            self.assertEqual(encoded["severity"], "OVERTLY_MALICIOUS")
            self.assertTrue(encoded["stream_complete"])
            self.assertEqual([s["segment_index"] for s in encoded["segments"]], [0, 1])
            self.assertEqual(len(encoded["results"]), 2)
        finally:
            Path(json_path).unlink(missing_ok=True)

    def test_cli_failure_returns_error_and_marks_json_incomplete(self):
        Path(self.path).write_bytes(pickle.dumps([1, 2, 3]) + b"\x00bad-tail")
        json_path = self.path + ".json"
        try:
            exit_code = main(
                [
                    "fickling",
                    self.path,
                    "--check-safety",
                    "--shared-memo",
                    "--json-output",
                    json_path,
                ]
            )
            self.assertEqual(exit_code, EXIT_ERROR)
            encoded = json.loads(Path(json_path).read_text())
            self.assertFalse(encoded["stream_complete"])
            self.assertEqual(len(encoded["segments"]), 1)
            self.assertTrue(encoded["errors"])
        finally:
            Path(json_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
