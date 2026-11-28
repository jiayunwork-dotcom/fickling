import copyreg
import io

import fickling
from fickling.analysis import check_safety
from fickling.exception import UnsafeFileError
from fickling.extensions import ExtensionIdentityError, resolve_extension
from fickling.fickle import Pickled


def ext_bytes(code):
    # EXT1 + EMPTY_TUPLE + REDUCE + STOP
    return bytes([0x80, 2, 0x82, code, 0x29, 0x52, 0x2E])


class Good:
    def __init__(self):
        self.kind = "good"


class Bad:
    def __init__(self):
        self.kind = "bad"


def main():
    # Registry says code 42 denotes Good, but the cache was made to hold Bad.
    copyreg.add_extension(__name__, "Good", 42)
    copyreg._extension_cache[42] = Bad
    try:
        # Static resolution must spot the disagreement
        try:
            resolve_extension(42)
            print("resolve_extension SHOULD HAVE FAILED")
        except ExtensionIdentityError as error:
            print("resolve rejects mismatch:", error)

        p = Pickled.load(io.BytesIO(ext_bytes(42)))
        r = check_safety(p)
        print("swap severity:", r.severity.name)
        try:
            fickling.loads(ext_bytes(42))
            print("LOAD SHOULD HAVE FAILED")
        except UnsafeFileError:
            print("loads rejected OK")
    finally:
        copyreg.remove_extension(__name__, "Good", 42)
        copyreg._extension_cache.pop(42, None)

    # A consistent cache (deque in both registry and cache) must load normally
    copyreg.add_extension("collections", "deque", 42)
    try:
        p = Pickled.load(io.BytesIO(ext_bytes(42)))
        r = check_safety(p)
        print("consistent severity:", r.severity.name)
        obj = fickling.loads(ext_bytes(42))
        import collections

        print("consistent loads:", type(obj).__name__, isinstance(obj, collections.deque))
    finally:
        copyreg.remove_extension("collections", "deque", 42)
        copyreg._extension_cache.pop(42, None)


if __name__ == "__main__":
    main()
