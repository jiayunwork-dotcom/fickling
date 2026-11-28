"""Requirement 6: static EXT checks must never import the target module,
evaluate its dynamic attributes, or construct the target object.

The counting sentinel module is generated into a temporary directory at
runtime, so the demo is fully self-contained.
"""

import copyreg
import io
import sys
import tempfile
from pathlib import Path

from fickling.analysis import check_safety
from fickling.fickle import Pickled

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

CODE = 200
data = bytes([0x80, 2, 0x82, CODE, 0x29, 0x52, 0x2E])  # PROTO2 EXT1 EMPTY_TUPLE REDUCE STOP


def reset(sentinel):
    sentinel.import_count = 0
    sentinel.call_count = 0
    sentinel.attribute_access_count = 0


with tempfile.TemporaryDirectory() as tmpdir:
    Path(tmpdir, "counting_sentinel.py").write_text(SENTINEL_SOURCE)
    sys.path.insert(0, tmpdir)
    sys.modules.pop("counting_sentinel", None)

    copyreg.add_extension("counting_sentinel", "CountingSentinel", CODE)
    try:
        # ---- Uncached path: the checker only reads the registry, not the module ----
        pickled = Pickled.load(io.BytesIO(data))
        result = check_safety(pickled)
        assert "counting_sentinel" not in sys.modules, "check imported the target module!"
        import counting_sentinel as sentinel  # imported only *after* the check

        print("uncached severity:", result.severity.name)
        print(
            "import_count after check (expect 1, our explicit import only):", sentinel.import_count
        )
        print("call_count (expect 0):", sentinel.call_count)
        print("attribute_access_count (expect 0):", sentinel.attribute_access_count)
        assert sentinel.import_count == 1
        assert sentinel.call_count == 0
        assert sentinel.attribute_access_count == 0

        # ---- Cached path: pre-seed the cache, then verify a check adds zero work ----
        copyreg._extension_cache[CODE] = sentinel.CountingSentinel
        reset(sentinel)
        check_safety(Pickled.load(io.BytesIO(data)))
        print(
            "\ncached check counters (all expect 0):",
            sentinel.import_count,
            sentinel.call_count,
            sentinel.attribute_access_count,
        )
        assert (
            sentinel.import_count,
            sentinel.call_count,
            sentinel.attribute_access_count,
        ) == (0, 0, 0)

        # ---- Evidence mode, uncached again: still no import / execution ----
        copyreg._extension_cache.pop(CODE, None)
        del sys.modules["counting_sentinel"]
        result3 = check_safety(Pickled.load(io.BytesIO(data)), evidence=True)
        print("\nevidence severity:", result3.severity.name)
        print("module imported by evidence check:", "counting_sentinel" in sys.modules)
        assert "counting_sentinel" not in sys.modules

        # The non-stdlib module is honestly flagged (untrusted), but without import.
        assert result.severity.name != "LIKELY_SAFE"
        assert result3.severity.name != "LIKELY_SAFE"
    finally:
        copyreg.remove_extension("counting_sentinel", "CountingSentinel", CODE)
        copyreg._extension_cache.pop(CODE, None)
        sys.path.remove(tmpdir)
        sys.modules.pop("counting_sentinel", None)

print("\nrequirement 6 satisfied: no module import, no target execution in any mode")
