"""Run generated model code in a separate process. Usage: python -I sandbox_runner.py code.py data.json
Prints one JSON line. (Process isolation + timeout by caller; not a security boundary.)"""
import json, sys, time, warnings
_T0 = time.time()
warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np
from cvx_diag import diagnose

def arr(o):
    if isinstance(o, list):
        try:
            return np.array(o, dtype=float)
        except (ValueError, TypeError):
            return [arr(i) for i in o]
    if isinstance(o, dict):
        return {k: arr(v) for k, v in o.items()}
    return o

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o

try:
    ns = {}
    exec(open(sys.argv[1]).read(), ns)
    data = arr(json.load(open(sys.argv[2]))) if len(sys.argv) > 2 and sys.argv[2] != "-" else ns["example_data"]()
    if len(sys.argv) > 3:
        data = {**data, **json.load(open(sys.argv[3]))}
    scalars = {k: float(v) for k, v in data.items()
               if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)}
    if "solve" in ns:
        r = ns["solve"](data)
        out = {"status": r.get("status", "optimal"), "objective": float(r["value"]),
               "outer": {k: v for k, v in r.items() if k not in ("value", "status")}, "flags": []}
    else:
        out = diagnose(ns["build"], data, bisect_range=ns.get("bisect_range"))
    out["data_used"] = scalars
    out.setdefault("perf", {})["runner_total_s"] = round(time.time() - _T0, 4)
    print(json.dumps(clean(out), default=str))
except Exception as e:
    import traceback
    print(json.dumps({"status": f"ERROR {type(e).__name__}: {str(e)[:300]}",
                      "error": traceback.format_exc()[-1500:]}))
