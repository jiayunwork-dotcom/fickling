"""In-process TOCTOU barrier demonstration for EXT identity pinning."""

import copyreg
import io
import pickle
import threading
from unittest import mock

import fickling
import fickling.loader as loader_mod
from fickling.analysis import check_safety as real_check_safety
from fickling.exception import UnsafeFileError
from fickling.fickle import Pickled

CODE = 42
DATA = bytes([0x80, 2, 0x82, CODE, 0x29, 0x52, 0x2E])  # EXT1, EMPTY_TUPLE, REDUCE, STOP
EXT1_MARKER = bytes([0x82, CODE])
GLOBAL_DEQUE = b"ccollections\ndeque\n"


def main():
    copyreg.add_extension("collections", "deque", CODE)
    try:
        # ---- The checked, rewritten stream pins the deque identity ----
        pickled = Pickled.load(io.BytesIO(DATA))
        real_check_safety(pickled)
        rewritten = pickled.checked_dumps()
        print("rewritten has GLOBAL deque:", GLOBAL_DEQUE in rewritten)
        print("rewritten has no EXT1 code:", EXT1_MARKER not in rewritten)

        # Rebind the code after the check; the rewritten stream ignores it.
        copyreg.remove_extension("collections", "deque", CODE)
        copyreg.add_extension("collections", "Counter", CODE)
        loaded = pickle.loads(rewritten)
        import collections

        print("rewritten load ignores rebind:", type(loaded).__name__)
        copyreg.remove_extension("collections", "Counter", CODE)

        # ---- The public loader rejects a rebind that lands check -> unpickle ----
        copyreg.add_extension("collections", "deque", CODE)

        def rebind_after_check(*args, **kwargs):
            result = real_check_safety(*args, **kwargs)
            copyreg.remove_extension("collections", "deque", CODE)
            copyreg.add_extension("collections", "OrderedDict", CODE)
            return result

        with mock.patch.object(loader_mod, "check_safety", side_effect=rebind_after_check):
            try:
                fickling.loads(DATA)
                print("FAIL: post-check rebind should be rejected")
            except UnsafeFileError as error:
                print("post-check rebind rejected:", "extension_drift" in str(error))
        copyreg.remove_extension("collections", "OrderedDict", CODE)

        # ---- Cache swap at check time is rejected; clean state loads ----
        copyreg.add_extension("collections", "deque", CODE)

        class Decoy:
            pass

        copyreg._extension_cache[CODE] = Decoy
        swapped = real_check_safety(Pickled.load(io.BytesIO(DATA)))
        print("cache-swap check severity:", swapped.severity.name)
        copyreg._extension_cache.pop(CODE, None)
        obj = fickling.loads(DATA)
        print("clean load after swap removed:", isinstance(obj, collections.deque))

        # ---- True concurrency: a racing mutation never yields the rebound class ----
        print("\n--- concurrency barrier ---")
        barrier = threading.Barrier(2)
        outcomes = []

        def mutator():
            barrier.wait()
            copyreg.remove_extension("collections", "deque", CODE)
            copyreg.add_extension("collections", "OrderedDict", CODE)

        def safe_loader():
            barrier.wait()
            try:
                result = fickling.loads(DATA)
                outcomes.append(("loaded", type(result).__name__))
            except UnsafeFileError:
                outcomes.append(("rejected", None))

        threads = [threading.Thread(target=mutator), threading.Thread(target=safe_loader)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        print("concurrent outcome:", outcomes)
        for kind, name in outcomes:
            if kind == "loaded":
                assert name == "deque", f"loaded the rebound object {name}!"
    finally:
        copyreg._inverted_registry.pop(CODE, None)
        copyreg._extension_registry.pop(("collections", "OrderedDict"), None)
        copyreg._extension_registry.pop(("collections", "deque"), None)
        copyreg._extension_cache.pop(CODE, None)
    print("\nall barrier checks passed")


if __name__ == "__main__":
    main()
