import copyreg
import io
import pickle
import struct

import fickling
from fickling.analysis import check_safety
from fickling.exception import UnsafeFileError
from fickling.fickle import Pickled


def make_ext(code):
    if code <= 0xFF:
        head = bytes([0x80, 0x02, 0x82, code])
    elif code <= 0xFFFF:
        head = bytes([0x80, 0x02, 0x83]) + struct.pack("<H", code)
    else:
        head = bytes([0x80, 0x02, 0x84]) + struct.pack("<I", code)
    return head + bytes([0x29, 0x52, 0x2E])


# GLOBAL-encoded deque, empty tuple, reduce
global_bytes = b"ccollections\ndeque\n)R."
p = Pickled.load(io.BytesIO(global_bytes))
r = check_safety(p)
print("GLOBAL check_safety:", r.severity.name)
print("real pickle loads:", pickle.loads(global_bytes))

for code, label in ((42, "EXT1"), (1000, "EXT2"), (100000, "EXT4")):
    copyreg.add_extension("collections", "deque", code)
    try:
        data = make_ext(code)
        p = Pickled.load(io.BytesIO(data))
        r = check_safety(p)
        print(f"{label} check_safety:", r.severity.name)
        try:
            obj = fickling.loads(data)
            print(f"{label} loads OK:", type(obj).__name__, obj == pickle.loads(data))
        except UnsafeFileError as e:
            print(f"{label} loads REJECTED: {type(e).__name__}: {str(e)[:200]}")
    finally:
        copyreg.remove_extension("collections", "deque", code)
        copyreg._extension_cache.pop(code, None)
