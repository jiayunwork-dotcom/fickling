# Extension-reference (EXT1/EXT2/EXT4) security demos

Each script is self-contained and exercises one facet of the extension fix.
Run them from the repository root with the project environment active, e.g.
`uv run python example/extension_security/<script>.py`.

| Script | Demonstrates |
|--------|--------------|
| `repro.py` | A stably registered `collections.deque` gets the same `LIKELY_SAFE` verdict and round-trips through `fickling.loads` whether encoded as GLOBAL, EXT1, EXT2 or EXT4. |
| `swap_classes.py` | A registry/cache identity disagreement is rejected with the extension code and reason; a consistent cache still loads. |
| `barrier.py` | The in-process TOCTOU barrier: a registry rebind landing between the check and deserialization is rejected, the rewritten byte stream pins the checked identity, and a racing thread can never make a load return the rebound object. |
| `no_exec.py` | A counting sentinel proves the static check (normal and evidence mode) never imports the target module, reads its dynamic attributes or constructs the target. |

The matching automated regression tests live in
`test/test_extension_security.py`.
