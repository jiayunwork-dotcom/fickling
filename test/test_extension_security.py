"""Regression tests for EXT1/EXT2/EXT4 extension-reference security.

Coverage (see the accompanying design note in ``fickling/extensions.py``):

1. A stably registered extension gets the same severity as its GLOBAL encoding
   and round-trips through ``fickling.load``/``fickling.loads``.
2. Unregistered, illegal or unconfirmable extensions are explicitly rejected
   with the extension code and a reason; they never degrade to "safe".
3. A registry/cache identity disagreement is rejected, while a clean cache hit
   still loads; the process-wide tables are never mutated by check or load.
4. A table change between the check and the unpickle is caught by the loader's
   identity barrier and cannot cause a newly bound object to run.
5. Dangerous extensions and their GLOBAL equivalents carry the same severity.
6. Static checks never import the target module, read dynamic attributes, or
   construct the target, in either normal or evidence mode.
7. A ``Pickled`` instance re-checked after a registry change drops the old
   cached identity instead of reusing it.
8. Pickles without extensions keep their existing severity and load behavior.
"""

import copyreg
import io
import pickle
import struct
import sys
import tempfile
import threading
from ast import unparse
from contextlib import contextmanager
from pathlib import Path
from unittest import TestCase, mock

import fickling
from fickling.analysis import Severity, check_safety
from fickling.exception import UnsafeFileError
from fickling.extensions import (
    ExtensionBinding,
    ExtensionIdentityError,
    IllegalExtensionCodeError,
    UnregisteredExtensionError,
    resolve_extension,
    snapshot_extension_tables,
    verify_extension_bindings,
)
from fickling.fickle import Ext1, Ext2, Ext4, Pickled


def ext_pickle(code: int) -> bytes:
    """PROTO 2, EXTn(code), EMPTY_TUPLE, REDUCE, STOP."""
    if code <= 0xFF:
        head = bytes([0x80, 0x02, 0x82, code])
    elif code <= 0xFFFF:
        head = bytes([0x80, 0x02, 0x83]) + struct.pack("<H", code)
    else:
        head = bytes([0x80, 0x02, 0x84]) + struct.pack("<I", code)
    return head + bytes([0x29, 0x52, 0x2E])


GLOBAL_DEQUE = b"ccollections\ndeque\n)R."


@contextmanager
def registered_extension(module: str, name: str, code: int):
    copyreg.add_extension(module, name, code)
    try:
        yield
    finally:
        # Robust cleanup: a test may have rebound or removed the entry itself,
        # so never assume a single key is still present.
        copyreg._inverted_registry.pop(code, None)
        copyreg._extension_registry.pop((module, name), None)
        copyreg._extension_cache.pop(code, None)


class TestExtensionGLOBALParity(TestCase):
    """Requirement 1: GLOBAL and the three EXT encodings agree."""

    def test_severity_and_ast_parity(self):
        global_pickled = Pickled.load(io.BytesIO(GLOBAL_DEQUE))
        global_severity = check_safety(global_pickled).severity
        global_ast = unparse(global_pickled.ast)

        for code, opcode_cls in ((42, Ext1), (1000, Ext2), (100000, Ext4)):
            with (
                self.subTest(opcode=opcode_cls.name),
                registered_extension("collections", "deque", code),
            ):
                pickled = Pickled.load(io.BytesIO(ext_pickle(code)))
                self.assertTrue(any(isinstance(op, opcode_cls) for op in pickled))
                result = check_safety(pickled)
                self.assertEqual(result.severity, global_severity)
                self.assertEqual(result.severity, Severity.LIKELY_SAFE)
                # The EXT opcode must lower to the exact GLOBAL AST shape.
                self.assertEqual(unparse(pickled.ast), global_ast)
                binding = pickled.extension_bindings[code]
                self.assertEqual(binding.global_reference, ("collections", "deque"))

    def test_load_and_loads_return_the_checked_object(self):
        for code in (42, 1000, 100000):
            with self.subTest(code=code), registered_extension("collections", "deque", code):
                data = ext_pickle(code)
                loaded = fickling.loads(data)
                self.assertEqual(loaded, pickle.loads(data))
                self.assertEqual(type(loaded), type(pickle.loads(data)))

                from_path = fickling.load(io.BytesIO(data))
                self.assertEqual(from_path, pickle.loads(data))

    def test_safe_without_raising_allowed_severity(self):
        # The safe verdict must come from the actual analysis, not a relaxed
        # max_acceptable_severity: the default threshold already accepts it.
        with registered_extension("collections", "deque", 42):
            result = fickling.loads(ext_pickle(42))
            self.assertIsInstance(result, __import__("collections").deque)


class TestExtensionRejection(TestCase):
    """Requirement 2: bad extensions are rejected explicitly, with code + reason."""

    def test_unregistered_extension_reports_code_and_reason(self):
        pickled = Pickled.load(io.BytesIO(ext_pickle(999)))
        result = check_safety(pickled)
        self.assertGreater(result.severity, Severity.LIKELY_SAFE)
        ext_results = [r for r in result.results if r.analysis_name == "ExtensionReferenceAnalysis"]
        self.assertTrue(ext_results)
        self.assertEqual(ext_results[0].trigger, "999")
        self.assertIn("999", ext_results[0].message)
        self.assertIn("not registered", ext_results[0].message)
        with self.assertRaises(UnsafeFileError):
            fickling.loads(ext_pickle(999))

    def test_resolve_helpers_reject_unregistered_and_illegal(self):
        with self.assertRaises(UnregisteredExtensionError) as ctx:
            resolve_extension(999)
        self.assertEqual(ctx.exception.code, 999)

        for bad in (-1, 2**32):
            with self.subTest(bad=bad), self.assertRaises(IllegalExtensionCodeError):
                resolve_extension(bad)

    def test_malformed_registry_entry_rejected(self):
        with registered_extension("collections", "deque", 42):
            copyreg._inverted_registry[42] = ("collections",)  # malformed entry
            pickled = Pickled.load(io.BytesIO(ext_pickle(42)))
            result = check_safety(pickled)
            self.assertGreater(result.severity, Severity.LIKELY_SAFE)
            self.assertTrue(pickled.extension_errors)

    def test_rejection_never_swallows_into_safe(self):
        # Every unresolvable EXT must produce at least one non-safe result and a
        # recorded reason, regardless of how the rest of the pickle looks.
        pickled = Pickled.load(io.BytesIO(ext_pickle(999)))
        _ = pickled.ast  # force interpretation so the reason is recorded
        self.assertTrue(pickled.extension_errors)
        self.assertIn(999, pickled.extension_errors)
        self.assertTrue(pickled.has_interpretation_error)


class TestRegistryCacheIdentity(TestCase):
    """Requirement 3: registry/cache disagreement rejected; tables untouched."""

    def test_cache_pointing_at_another_class_rejected(self):
        class Good:
            pass

        class Bad:
            pass

        with registered_extension(__name__, "Good", 42):
            copyreg._extension_cache[42] = Bad  # cache holds a different class
            with self.assertRaises(ExtensionIdentityError):
                resolve_extension(42)
            pickled = Pickled.load(io.BytesIO(ext_pickle(42)))
            self.assertGreater(check_safety(pickled).severity, Severity.LIKELY_SAFE)
            with self.assertRaises(UnsafeFileError):
                fickling.loads(ext_pickle(42))

    def test_clean_cache_hit_loads_and_preserves_tables(self):
        with registered_extension("collections", "deque", 42):
            # Populate the cache exactly as CPython would on a first resolution.
            pickle.loads(ext_pickle(42))
            cached = copyreg._extension_cache[42]
            registry_entry = copyreg._inverted_registry[42]

            pickled = Pickled.load(io.BytesIO(ext_pickle(42)))
            self.assertEqual(check_safety(pickled).severity, Severity.LIKELY_SAFE)
            loaded = fickling.loads(ext_pickle(42))
            self.assertEqual(loaded, __import__("collections").deque())

            # Check and load neither cleared nor replaced the process tables.
            self.assertIs(copyreg._extension_cache[42], cached)
            self.assertEqual(copyreg._inverted_registry[42], registry_entry)

    def test_check_and_load_do_not_mutate_tables(self):
        with registered_extension("collections", "deque", 42):
            before_registry = dict(copyreg._inverted_registry)
            before_cache = dict(copyreg._extension_cache)
            check_safety(Pickled.load(io.BytesIO(ext_pickle(42))))
            fickling.loads(ext_pickle(42))
            self.assertEqual(copyreg._inverted_registry, before_registry)
            self.assertEqual(copyreg._extension_cache, before_cache)


class TestIdentityBarrier(TestCase):
    """Requirement 4: post-check table changes cannot reach the unpickler."""

    def test_rewritten_stream_pins_checked_identity(self):
        with registered_extension("collections", "deque", 42):
            pickled = Pickled.load(io.BytesIO(ext_pickle(42)))
            check_safety(pickled)
            rewritten = pickled.checked_dumps()
            self.assertIn(b"ccollections\ndeque\n", rewritten)
            self.assertNotIn(b"\x82", rewritten)  # EXT1 marker is gone

            # Rebind the code; the rewritten stream must still build the checked
            # deque and never consult the new binding.
            copyreg.remove_extension("collections", "deque", 42)
            copyreg.add_extension("collections", "Counter", 42)
            loaded = pickle.loads(rewritten)
            self.assertIsInstance(loaded, __import__("collections").deque)
            copyreg.remove_extension("collections", "Counter", 42)

    def test_loader_barrier_rejects_post_check_rebinding(self):
        import fickling.loader as loader_mod

        real_check = check_safety
        with registered_extension("collections", "deque", 42):

            def rebind_after_check(pickled, **kwargs):
                result = real_check(pickled, **kwargs)
                # Mutation occurs strictly after the safe check returned.
                copyreg.remove_extension("collections", "deque", 42)
                copyreg.add_extension("collections", "Counter", 42)
                return result

            with (
                mock.patch.object(loader_mod, "check_safety", side_effect=rebind_after_check),
                self.assertRaises(UnsafeFileError) as ctx,
            ):
                fickling.loads(ext_pickle(42))
            self.assertIn("extension_drift", ctx.exception.info)
            copyreg.remove_extension("collections", "Counter", 42)

    def test_concurrent_load_never_uses_a_rebound_object(self):
        # A concurrent mutation can only produce two valid outcomes: the load is
        # rejected by the barrier, or it completes using the checked deque.
        with registered_extension("collections", "deque", 42):
            data = ext_pickle(42)
            barrier = threading.Barrier(2)
            outcomes: list[tuple[str, str | None]] = []

            def mutator():
                barrier.wait()
                copyreg.remove_extension("collections", "deque", 42)
                copyreg.add_extension("collections", "OrderedDict", 42)

            def safe_loader():
                barrier.wait()
                try:
                    obj = fickling.loads(data)
                    outcomes.append(("loaded", type(obj).__name__))
                except UnsafeFileError:
                    outcomes.append(("rejected", None))

            threads = [threading.Thread(target=mutator), threading.Thread(target=safe_loader)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            self.assertEqual(len(outcomes), 1)
            kind, name = outcomes[0]
            self.assertIn(kind, ("loaded", "rejected"))
            if kind == "loaded":
                self.assertEqual(name, "deque")
            copyreg.remove_extension("collections", "OrderedDict", 42)

    def test_verify_bindings_detects_table_replacement(self):
        with registered_extension("collections", "deque", 42):
            binding = resolve_extension(42)
            snapshot = snapshot_extension_tables()
            original_registry = copyreg._inverted_registry
            try:
                copyreg._inverted_registry = {42: ("os", "system")}
                drift = verify_extension_bindings({42: binding}, snapshot)
                self.assertTrue(drift)
            finally:
                copyreg._inverted_registry = original_registry


class TestDangerousParity(TestCase):
    """Requirement 5: dangerous EXT is as severe as dangerous GLOBAL."""

    def test_nt_system_ext_matches_global_severity(self):
        global_pickled = Pickled.load(io.BytesIO(b"cnt\nsystem\n(S'echo hi'\ntR."))
        global_severity = check_safety(global_pickled).severity

        with registered_extension("nt", "system", 42):
            data = bytes([0x80, 0x02, 0x82, 42]) + b"\x8c\x07echo hi" + bytes([0x85, 0x52, 0x2E])
            ext_pickled = Pickled.load(io.BytesIO(data))
            self.assertEqual(check_safety(ext_pickled).severity, global_severity)


class TestNoImportNoExecution(TestCase):
    """Requirement 6: static checks must not import or execute the target."""

    SENTINEL_SOURCE = '''
"""Counting sentinel: every import, attribute read and construction is counted."""

import_count = 0
call_count = 0
attribute_access_count = 0


class CountingMeta(type):
    def __getattribute__(cls, name):
        global attribute_access_count
        attribute_access_count += 1
        return super().__getattribute__(name)


class CountingSentinel(metaclass=CountingMeta):
    def __init__(self):
        global call_count
        call_count += 1


import_count += 1
'''

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        Path(self._tmpdir.name, "counting_sentinel.py").write_text(self.SENTINEL_SOURCE)
        if self._tmpdir.name not in sys.path:
            sys.path.insert(0, self._tmpdir.name)
        sys.modules.pop("counting_sentinel", None)

    def tearDown(self):
        sys.modules.pop("counting_sentinel", None)
        if self._tmpdir.name in sys.path:
            sys.path.remove(self._tmpdir.name)

    def test_checks_leave_sentinel_counters_at_zero(self):
        import counting_sentinel as sentinel

        with registered_extension("counting_sentinel", "CountingSentinel", 200):
            data = ext_pickle(200)

            # Uncached normal check: only the registry is read.
            sys.modules.pop("counting_sentinel", None)
            check_safety(Pickled.load(io.BytesIO(data)))
            self.assertNotIn("counting_sentinel", sys.modules)
            # Importing now, after the check, is the only import that should happen.
            fresh = __import__("counting_sentinel")
            self.assertEqual(fresh.import_count, 1)

            self.assertEqual(sentinel.call_count, 0)
            self.assertEqual(sentinel.attribute_access_count, 0)

            # Cached check: descriptor reads must bypass the metaclass hook.
            copyreg._extension_cache[200] = sentinel.CountingSentinel
            sentinel.import_count = 0
            sentinel.call_count = 0
            sentinel.attribute_access_count = 0
            check_safety(Pickled.load(io.BytesIO(data)))
            self.assertEqual(
                (sentinel.import_count, sentinel.call_count, sentinel.attribute_access_count),
                (0, 0, 0),
            )

            # Evidence mode also stays purely static.
            copyreg._extension_cache.pop(200, None)
            sys.modules.pop("counting_sentinel", None)
            check_safety(Pickled.load(io.BytesIO(data)), evidence=True)
            self.assertNotIn("counting_sentinel", sys.modules)


class TestIdentityFreshness(TestCase):
    """Requirement 7: re-checking after a registry change drops old identities."""

    def test_recheck_uses_new_identity(self):
        with registered_extension("collections", "deque", 42):
            pickled = Pickled.load(io.BytesIO(ext_pickle(42)))
            first = check_safety(pickled)
            self.assertEqual(first.severity, Severity.LIKELY_SAFE)
            self.assertEqual(pickled.extension_bindings[42].qualified_name, "deque")

            copyreg.remove_extension("collections", "deque", 42)
            copyreg.add_extension("collections", "Counter", 42)
            second = check_safety(pickled)
            self.assertEqual(second.severity, Severity.LIKELY_SAFE)
            self.assertEqual(pickled.extension_bindings[42].qualified_name, "Counter")
            self.assertIn("Counter", unparse(pickled.ast))
            self.assertNotIn("deque", unparse(pickled.ast))
            copyreg.remove_extension("collections", "Counter", 42)

            third = check_safety(pickled)
            self.assertGreater(third.severity, Severity.LIKELY_SAFE)
            self.assertIn(42, pickled.extension_errors)

    def test_binding_dataclass_shape(self):
        with registered_extension("collections", "deque", 42):
            binding = resolve_extension(42)
            self.assertIsInstance(binding, ExtensionBinding)
            self.assertFalse(binding.was_cached)
            self.assertIsNone(binding.cached_object_id)


class TestNoExtensionUnchanged(TestCase):
    """Requirement 8: non-extension pickles keep existing behavior."""

    def test_plain_pickle_stays_safe_and_loads(self):
        data = pickle.dumps([1, 2, 3, {"key": "value"}])
        pickled = Pickled.load(io.BytesIO(data))
        self.assertFalse(pickled.has_extensions())
        self.assertEqual(check_safety(pickled).severity, Severity.LIKELY_SAFE)
        self.assertEqual(fickling.loads(data), [1, 2, 3, {"key": "value"}])
        # No extensions means checked_dumps is the identity transform.
        self.assertEqual(pickled.checked_dumps(), pickled.dumps())

    def test_dangerous_pickle_without_extension_still_rejected(self):
        import os

        class Payload:
            def __reduce__(self):
                return (os.system, ("echo malicious",))

        data = pickle.dumps(Payload())
        with self.assertRaises(UnsafeFileError):
            fickling.loads(data)
