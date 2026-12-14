"""Summarize logs/runs.jsonl: python summarize_log.py"""
import json, collections, os
from runlog import PATH
rows = [json.loads(l) for l in open(PATH)] if os.path.exists(PATH) else []
runs = collections.defaultdict(list)
for r in rows: runs[r["run_id"]].append(r)
ev = lambda rs, e: [r for r in rs if r["event"] == e]
print(f"{len(rows)} events, {len(runs)} runs")
status = collections.Counter(); errors = collections.Counter(); edits = collections.Counter(); fb = collections.Counter()
backends = collections.Counter(); secs = collections.defaultdict(list); flagged = []
for rid, rs in runs.items():
    for r in ev(rs, "run"):
        status[r.get("status", "?")[:40]] += 1
        if r.get("error"): errors[r["error"].strip().splitlines()[-1][:90]] += 1
        if r.get("flags") or r.get("relax_words"): flagged.append((rid, r.get("flags"), r.get("relax_words")))
    for r in ev(rs, "build"):
        edits["spec edited"] += bool(r.get("spec_edited")); edits["builds"] += 1
        backends[r.get("backend", "?")] += 1
    for r in rs:
        if "seconds" in r: secs[r["event"]].append(r["seconds"])
    for r in ev(rs, "feedback"): fb[r.get("value")] += 1
print("\nrun status:", dict(status))
print("builds / spec edited:", dict(edits), "| backends:", dict(backends))
print("feedback:", dict(fb))
def pct(v, q):
    v = sorted(v); return round(v[min(len(v) - 1, int(q * len(v)))], 2)
print("step seconds (median / p90 / max):", {k: (pct(v, .5), pct(v, .9), round(max(v), 2)) for k, v in secs.items()})
perf = [r["perf"] for r in rows if r["event"] == "run" and r.get("perf")]
if perf:
    for k in ("build_s", "solve_s", "solver_time_s", "infeasibility_diag_s", "bisect_s", "runner_total_s"):
        v = [p[k] for p in perf if p.get(k) is not None]
        if v: print(f"  {k}: median {pct(v, .5)}  p90 {pct(v, .9)}  max {round(max(v), 3)}  (n={len(v)})")
    sz = [(p.get("n_vars"), p.get("n_constraints"), p.get("solve_s")) for p in perf if p.get("n_vars") is not None]
    print("  slowest solves (vars, constraints, solve_s):", sorted(sz, key=lambda x: -(x[2] or 0))[:3])
tot = {rid: sum(r.get("seconds", 0) for r in rs) for rid, rs in runs.items()}
llm = {rid: sum(r.get("seconds", 0) for r in rs if r["event"] in ("spec", "build", "explain")) for rid, rs in runs.items()}
if tot:
    print("end-to-end seconds per run (sum of steps), median:", pct(list(tot.values()), .5),
          "| share spent in LLM calls:", f"{100 * sum(llm.values()) / max(sum(tot.values()), 1e-9):.0f}%")
    print("slowest runs:", sorted(tot.items(), key=lambda x: -x[1])[:3])
print("avg seconds:", {k: round(sum(v)/len(v), 1) for k, v in secs.items()})
print("\ntop errors:"); [print(f"  {n}x {m}") for m, n in errors.most_common(5)] or None
print("flagged runs:", flagged[:5])
