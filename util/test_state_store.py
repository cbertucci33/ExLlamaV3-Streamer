import os, sys, threading, tempfile, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from exllamav3.conversion.state_store import Pack
from exllamav3.conversion.hessian_store import _record_files
d = tempfile.mkdtemp()
p = Pack(d)
v = {"H": torch.arange(4, dtype=torch.float32), "finalized": False, "_finalize_lock": threading.Lock(), "n": 4}
rec = p.encode(v)
import json
out = json.loads(json.dumps(rec))
dec = Pack(d).decode(out)
print(sorted(dec.keys()), dec["n"], torch.equal(dec["H"], v["H"]))
assert "_finalize_lock" not in dec
print("ROUNDTRIP_OK")
