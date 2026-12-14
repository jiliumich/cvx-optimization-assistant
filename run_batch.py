"""Run book problems through the pipeline. Usage: python run_batch.py 4.12 4.17 ..."""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
import assistant
from cvx_diag import diagnose

SYS = (assistant.CODE_SYS + " For quasiconvex problems either write a DQCP model (CVXPY solves it with solve(qcp=True)), or if you use bisection on a level, read the level from `data['gamma']`, make the objective Minimize(0) feasibility, and define `def bisect_range(data):` returning (lo, hi). If the exercise needs an outer procedure around the convex subproblem (e.g. a 1-D search over a parameter, then picking the best), also define `def solve(data):` that runs the whole procedure by calling build() repeatedly and returns a dict like {'value': float, 'best_param': ..., 'status': 'optimal'}. Also define `def example_data():` returning small, concrete, "
       "feasible example data (numpy arrays/floats) for the problem, since the book gives none. "
       "The problem statement comes from a PDF and equations may be garbled; infer the intended math.")
probs = {p["id"]: p["text"] for p in json.load(open("problems.json"))}

def attempt(prompt):
    reply = assistant.ask(SYS, prompt)
    code = re.search(r"```python\n(.*?)```", reply, re.S).group(1)
    ns = {}; exec(code, ns)
    data = ns["example_data"]()
    if "solve" in ns:
        r = ns["solve"](data)
        r = {"dcp": True, "status": r.get("status", "optimal"), "objective": float(r["value"]),
             "outer": {k: v for k, v in r.items() if k not in ("value", "status")}, "flags": []}
        return code, r
    return code, diagnose(ns["build"], data, bisect_range=ns.get("bisect_range"))

def run(pid, retries=2):
    text = re.sub(r"[ \t]+", " ", probs[pid])[:3500]
    base = f"Exercise {pid} from Boyd & Vandenberghe:\n{text}"
    prompt, tries, rep = base, 0, {}
    for tries in range(1, retries + 2):
        try:
            code, rep = attempt(prompt)
            if rep["status"] in ("optimal", "optimal_inaccurate"):
                break
            err = f"status={rep['status']} conflicts={rep.get('conflicts')}"
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:300]}"; rep = {"status": "ERROR " + err[:100]}
            code = ""
        prompt = (f"{base}\n\nYour previous code:\n```python\n{code}\n```\nFailed with: {err}. "
                  "Fix it (reformulate to be DCP/convex if needed, make example data feasible).")
    rep["tries"] = tries
    import os; os.makedirs("out", exist_ok=True); open(f"out/{pid}.py","w").write(code)
    return pid, rep

with ThreadPoolExecutor(4) as ex:
    for pid, rep in ex.map(run, sys.argv[1:]):
        rep = {k: v for k, v in rep.items() if k != "violations"}
        print(pid, rep, flush=True)
        with open("results.jsonl", "a") as f:
            f.write(json.dumps({"id": pid, **rep}, default=float) + "\n")
