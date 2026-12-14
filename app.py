"""Client demo: plain-English optimization problem -> confirmed spec -> CVXPY model -> run + diagnose -> explanation.
Run: ~/venv/bin/streamlit run app.py"""
import json, os, re, subprocess, sys, tempfile
import streamlit as st
import assistant, runlog, time

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Optimization Assistant", layout="wide")
st.markdown("""
<style>
.stMarkdown table {border-collapse: separate; border-spacing: 0; width: 100%; margin: .6rem 0 1rem;
  border: 1px solid rgba(128,128,128,.35); border-radius: 10px; overflow: hidden; font-size: .93rem;}
.stMarkdown thead th {background: linear-gradient(135deg,#4f46e5,#7c3aed); color: #fff !important;
  text-align: left; padding: .6rem .8rem; font-weight: 600; letter-spacing: .02em;}
.stMarkdown tbody td {padding: .5rem .8rem; border-top: 1px solid rgba(128,128,128,.2);}
.stMarkdown tbody tr:nth-child(even) {background: rgba(128,128,128,.08);}
.stMarkdown tbody tr:hover {background: rgba(124,58,237,.14);}
.stMarkdown td:first-child {font-weight: 600;}
[data-testid="stSidebar"] [data-testid="stExpander"] {opacity:.7; font-size:.8rem; border-color: rgba(128,128,128,.25);}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {color: gray; padding: .25rem .5rem;}
[data-testid="stSidebar"] [data-testid="stExpander"] label, [data-testid="stSidebar"] [data-testid="stExpander"] p {font-size:.8rem;}
.badge {display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.8rem; font-weight:600; color:#fff;}
.badge.ok {background:#16a34a;} .badge.bad {background:#dc2626;} .badge.warn {background:#d97706;}
</style>
""", unsafe_allow_html=True)
st.title("Optimization Assistant")
st.caption("Describe a decision problem. Confirm the spec. We build, run and check the model.")

ss = st.session_state
ss.setdefault("run_id", runlog.new_run_id())
def _new_problem():
    for k in ("spec", "code", "report", "base", "whatif", "explain", "fb"): ss.pop(k, None)
    ss.run_id = runlog.new_run_id()
    ss.problem = ""; ss.example = "(pick an example)"
    ss.nonce = ss.get("nonce", 0) + 1          # new key -> clears the uploaded data file

with st.sidebar:
    st.button("➕ New problem", on_click=_new_problem, use_container_width=True, type="primary")
    st.divider()
    with st.expander("⚙ LLM backend", expanded=False):
        choice = st.radio("Backend", ["Claude CLI", "Anthropic API", "Custom command"],
                          index={"cli": 0, "api": 1, "cmd": 2}.get(assistant.BACKEND, 0))
        assistant.BACKEND = {"Claude CLI": "cli", "Anthropic API": "api", "Custom command": "cmd"}[choice]
        if choice == "Custom command":
            assistant.CMD = st.text_input("Command (prompt is appended as the last argument)",
                                          assistant.CMD, placeholder="copilot -p")
            assistant.CMD_STDIN = st.checkbox("Send the prompt on stdin instead", assistant.CMD_STDIN)
            st.caption("Any CLI that prints a reply to stdout works. Check its flags yourself.")
        elif choice == "Anthropic API":
            st.caption("Needs ANTHROPIC_API_KEY in the environment.")
EXAMPLES = {
 "(pick an example)": "",
 "Infeasible: factory capacity vs demand": "Two factories make widgets. Together they can produce at most 10 units. Each unit costs 1 to make. We must meet demand of 15 units. Minimize total cost.",
 "Production mix (LP)": "A workshop makes tables and chairs. A table earns $70 profit and needs 4 hours of carpentry and 2 hours of finishing. A chair earns $50 and needs 3 hours of carpentry and 1 hour of finishing. There are 240 carpentry hours and 100 finishing hours available per week. At most 40 chairs can be sold. Maximize weekly profit.",
 "Diet problem (LP)": "Choose daily quantities of oats, milk, and chicken. Costs per unit: oats 0.30, milk 0.50, chicken 2.00. Per unit calories: 110, 150, 250. Per unit protein (g): 4, 8, 30. Per unit fat (g): 2, 8, 9. We need at least 2000 calories, at least 60 g protein, and at most 70 g fat per day. Minimize cost.",
 "Infeasible: staffing": "A call center needs at least 12 agents on shift in the morning, 15 in the afternoon, and 10 at night. Each agent works exactly one shift. We only have 30 agents, each costs 100 per day, and at most 10 agents can be assigned to any single shift. Minimize cost.",
 "Portfolio (QP)": "Invest in 3 assets with expected returns 8%, 12%, and 15%, and return variances 0.04, 0.09, 0.16. Correlation between every pair is 0.3. Weights must be nonnegative and sum to 1. Minimize portfolio variance subject to expected return of at least 11%.",
 "Transportation (LP)": "Two warehouses with supplies 60 and 40 ship to three stores with demands 30, 35, and 25. Shipping cost per unit from warehouse 1 to stores: 4, 6, 9. From warehouse 2: 5, 3, 7. Minimize total shipping cost.",
 "Max-min fairness (quasiconvex)": "Three transmitters send power p1, p2, p3 (each at most 1) to three receivers. Gain matrix rows: [1.0, 0.1, 0.05], [0.08, 0.9, 0.1], [0.03, 0.07, 1.1]; noise power 0.1 at each receiver. SINR at receiver i is signal / (interference + noise). Maximize the minimum SINR across receivers.",
 "Estimation (maximum likelihood)": "Counts y = [3, 5, 2, 8] were recorded by 4 detectors. Detector j sees Poisson counts with mean sum_i P[j,i]*mu_i, where mu >= 0 are unknown source rates and P = [[0.5,0.1],[0.2,0.4],[0.1,0.3],[0.3,0.6]]. Find the maximum likelihood estimate of mu.",
}
def _load():
    ss.problem = EXAMPLES[ss.example]
    for k in ("spec", "code", "report", "explain"): ss.pop(k, None)
st.selectbox("Load an example", list(EXAMPLES), key="example", on_change=_load)
problem = st.text_area("1. Describe your problem", height=140, key="problem")
data_file = st.file_uploader("Data (optional JSON; lists become arrays)", type="json", key=f"data_{ss.get('nonce', 0)}")

if st.button("Draft spec", disabled=not problem.strip()):
    with st.spinner("Drafting spec..."):
        t0 = time.time()
        try:
            ss.spec = assistant.ask(assistant.SPEC_SYS, problem)
        except Exception as e:
            runlog.log(ss.run_id, "spec_error", backend=assistant.BACKEND, problem=problem, error=repr(e)[:500])
            st.error(f"LLM call failed: {e}"); st.stop()
        ss.spec_orig = ss.spec
        runlog.log(ss.run_id, "spec", backend=assistant.BACKEND, problem=problem, spec=ss.spec,
                   seconds=round(time.time() - t0, 1), t_start=round(t0, 3),
                   prompt_chars=len(problem), reply_chars=len(ss.spec))
    ss.pop("code", None); ss.pop("report", None)

if "spec" in ss:
    st.subheader("2. Confirm the spec")
    if st.toggle("✏️ Edit spec", key="edit_spec", help="Switch to raw text to change anything that's wrong"):
        ss.spec = st.text_area("Edit anything that's wrong before we build", ss.spec, height=320,
                               label_visibility="collapsed")
    else:
        with st.container(border=True):
            st.markdown(ss.spec)
        st.caption("Check this matches what you meant. Use Edit to fix anything before we build.")
    if st.button("Confirm and build model"):
        with st.spinner("Writing model..."):
            keys = list(json.load(data_file)) if data_file else []
            if data_file: data_file.seek(0)
            sysmsg = assistant.CODE_SYS + (" Also define `def example_data():` returning EXACTLY the numbers stated in the problem, even if "
                "that makes the problem infeasible; invent values only for quantities the problem does not state."
                                           if not data_file else "")
            t0 = time.time()
            try:
                reply = assistant.ask(sysmsg, f"Spec:\n{ss.spec}\n\nData keys: {keys}")
            except Exception as e:
                runlog.log(ss.run_id, "build_error", backend=assistant.BACKEND, error=repr(e)[:500])
                st.error(f"LLM call failed: {e}"); st.stop()
            m = re.search(r"```python\n(.*?)```", reply, re.S)
            ss.code = m.group(1) if m else reply
            ss.code_orig = ss.code
            runlog.log(ss.run_id, "build", backend=assistant.BACKEND, spec=ss.spec,
                       spec_edited=ss.spec != ss.get("spec_orig"), code=ss.code, code_found=bool(m),
                       seconds=round(time.time() - t0, 1), t_start=round(t0, 3),
                       prompt_chars=len(ss.spec), reply_chars=len(reply))
        ss.pop("report", None)

if "code" in ss:
    st.subheader("3. Model")
    if st.toggle("✏️ Edit code", key="edit_code"):
        ss.code = st.text_area("Generated CVXPY code", ss.code, height=360, label_visibility="collapsed")
    else:
        with st.expander("Show generated CVXPY code", expanded=False):
            st.code(ss.code, language="python")
    def run_model(overrides=None):
        with tempfile.TemporaryDirectory() as d:
            cp_, dp, op = (os.path.join(d, n) for n in ("model.py", "data.json", "over.json"))
            open(cp_, "w").write(ss.code)
            if data_file: open(dp, "wb").write(data_file.getvalue())
            args = [sys.executable, "-I", os.path.join(HERE, "sandbox_runner.py"), cp_, dp if data_file else "-"]
            if overrides:
                json.dump(overrides, open(op, "w")); args.append(op)
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=180)
                return json.loads(r.stdout.strip().splitlines()[-1])
            except Exception as e:
                return {"status": f"ERROR {type(e).__name__}"}
    if st.button("Run and check"):
        t0 = time.time()
        ss.report = run_model(); ss.base = ss.report; ss.pop("whatif", None); ss.pop("explain", None); ss.pop("fb", None)
        runlog.log(ss.run_id, "run", status=ss.report.get("status"), objective=ss.report.get("objective"),
                   flags=ss.report.get("flags"), conflicts=ss.report.get("conflicts"), error=ss.report.get("error"),
                   code_edited=ss.code != ss.get("code_orig"), seconds=round(time.time() - t0, 1),
                   relax_words=assistant.relaxation_words(ss.code, ss.spec), code=ss.code if ss.report.get("error") else None,
                   t_start=round(t0, 3), perf=ss.report.get("perf"), code_chars=len(ss.code))

if "report" in ss:
    rep = ss.report
    st.subheader("4. Result")
    ok = rep["status"] in ("optimal", "optimal_inaccurate")
    cls = "ok" if ok else ("bad" if rep["status"] in ("infeasible", "unbounded") or rep["status"].startswith("ERROR") else "warn")
    st.markdown(f'Status: <span class="badge {cls}">{rep["status"]}</span>', unsafe_allow_html=True)
    rw = assistant.relaxation_words(ss.code, ss.spec)
    if rw: st.warning("Model uses relaxation-style terms not in your spec: " + ", ".join(rw)
                      + ". It may be hiding an infeasibility.")
    if rep.get("flags"): st.warning("Check this result: " + ", ".join(rep["flags"]))
    import pandas as pd
    if rep.get("objective") is not None:
        st.metric("Objective value", f"{rep['objective']:.6g}")
    if rep.get("variables"):
        rows = []
        for name, val in rep["variables"].items():
            flat = pd.Series(val).explode().tolist() if isinstance(val, list) else [val]
            flat = [x for sub in flat for x in (sub if isinstance(sub, list) else [sub])]
            rows += [{"variable": f"{name}[{i}]" if len(flat) > 1 else name, "value": float(x)}
                     for i, x in enumerate(flat)]
        vdf = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        c1.subheader("Solution"); c1.dataframe(vdf.style.format({"value": "{:,.4f}"}).bar(subset=["value"], color="#93c5fd", vmin=0),
                                    hide_index=True, use_container_width=True)
        c2.subheader("Solution chart"); c2.bar_chart(vdf.set_index("variable")["value"])
    if rep.get("violations"):
        duals = rep.get("duals") or {}
        cdf = pd.DataFrame({"constraint": list(rep["violations"]),
                            "violation": list(rep["violations"].values())})
        has_duals = any(v is not None for v in duals.values())
        if has_duals:
            cdf["shadow price"] = pd.to_numeric([duals.get(k) for k in rep["violations"]], errors="coerce")
            cdf["binding"] = cdf["shadow price"].abs().fillna(0) > 1e-6
        st.subheader("Constraints" + (" (highlighted = binding: shadow price > 0 means it is limiting you)" if has_duals else ""))
        sty = cdf.style.format({"violation": "{:.2e}", "shadow price": "{:.4g}"}, na_rep="-")
        if has_duals:
            sty = (sty.apply(lambda r: ["background-color: rgba(124,58,237,.18); font-weight:600" if r["binding"] else "" for _ in r], axis=1)
                      .bar(subset=["shadow price"], color="#a78bfa", vmin=0))
        st.dataframe(sty, hide_index=True, use_container_width=True)
    if rep.get("conflicts"):
        st.subheader("Conflict chart (slack needed per constraint)")
        st.bar_chart(pd.Series(rep["conflicts"]))
        kdf = pd.DataFrame({"constraint": list(rep["conflicts"]), "slack needed": list(rep["conflicts"].values())})
        st.dataframe(kdf.style.format({"slack needed": "{:.3f}"}).bar(subset=["slack needed"], color="#fca5a5", vmin=0),
                     hide_index=True, use_container_width=True)
    if rep.get("data_used") and ss.get("base"):
        with st.expander("What-if: change an input and re-solve"):
            base = ss.base["data_used"]
            key = st.selectbox("Input", list(base))
            new_val = st.number_input("New value", value=float(base[key]), key=f"wi_{key}")
            if st.button("Re-solve"):
                ss.whatif = {"key": key, "new": new_val, "rep": run_model({key: new_val})}
                runlog.log(ss.run_id, "whatif", key=key, new=new_val, status=ss.whatif["rep"].get("status"),
                           objective=ss.whatif["rep"].get("objective"), perf=ss.whatif["rep"].get("perf"))
            w = ss.get("whatif")
            if w:
                wr = w["rep"]
                st.write(f"**{w['key']}**: {base[w['key']]:g} → {w['new']:g}")
                cmp = pd.DataFrame({"": ["status", "objective"],
                                    "base": [ss.base["status"], ss.base.get("objective")],
                                    "what-if": [wr["status"], wr.get("objective")]}).astype(str)
                st.dataframe(cmp, hide_index=True)
                if wr.get("conflicts"): st.bar_chart(pd.Series(wr["conflicts"]))
    with st.expander("Raw report"):
        st.json({k: v for k, v in rep.items() if k != "violations"})
    if st.button("Explain in plain English"):
        with st.spinner("Explaining..."):
            t0 = time.time()
            ss.explain = assistant.ask(
                "Explain this optimization result to a non-technical client in plain terms. If infeasible, "
                "name the conflicting constraints and suggest what to relax. Note that numbers from example "
                "data are illustrative.", f"Problem: {problem}\nSpec: {ss.spec}\nReport: {rep}")
            runlog.log(ss.run_id, "explain", chars=len(ss.explain), seconds=round(time.time() - t0, 1),
                       t_start=round(t0, 3), prompt_chars=len(str(rep)) + len(ss.spec) + len(problem), reply_chars=len(ss.explain))
if "explain" in ss:
    st.markdown(ss.explain)
if "report" in ss:
    st.divider()
    fb1, fb2, fb3 = st.columns([1, 1, 6])
    if fb1.button("👍", help="Result looked right"): ss.fb = "up"; runlog.log(ss.run_id, "feedback", value="up")
    if fb2.button("👎", help="Result looked wrong"): ss.fb = "down"; runlog.log(ss.run_id, "feedback", value="down")
    if ss.get("fb"): fb3.caption("Thanks, logged." if ss.fb == "up" else "Logged. What went wrong? Note it below.")
    if ss.get("fb") == "down":
        note = st.text_input("What went wrong? (optional)", key="fb_note")
        if note and st.button("Save note"): runlog.log(ss.run_id, "feedback_note", note=note); st.caption("Saved.")
