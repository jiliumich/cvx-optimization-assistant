"""Plain-English problem -> spec -> CVXPY code -> run + diagnose.

Usage: python assistant.py "problem text" [data.json]
Backend: CVX_BACKEND=cli (default, `claude -p`) | api (ANTHROPIC_API_KEY) | cmd (CVX_CMD="your-cli flags").
"""
import json, re, sys
import anthropic
from cvx_diag import diagnose

MODEL = "claude-opus-5-5"
import os, subprocess
# Backends: "cli" = `claude -p` (no API key) | "api" = Anthropic SDK | "cmd" = any CLI via CVX_CMD
BACKEND = os.environ.get("CVX_BACKEND", "cli")
CMD = os.environ.get("CVX_CMD", "")        # e.g. "copilot -p"  (prompt is appended as the last argument)
CMD_STDIN = os.environ.get("CVX_CMD_STDIN") == "1"   # pipe the prompt via stdin instead
_client = None

def get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client

SPEC_SYS = ("You are an optimization modeler. Turn the user's problem into a concise "
            "spec: variables (with units/bounds), objective, each constraint (named), "
            "data needed, and assumptions/ambiguities to confirm. No code.")
CODE_SYS = ("Write CVXPY code for the given spec. Output ONE python code block defining "
            "`def build(data):` returning `(objective, constraints)` where constraints is a "
            "dict {descriptive_name: cvxpy constraint}. Use only cvxpy and numpy; give every cp.Variable a descriptive `name=` (e.g. name='tables'); every "
            "constraint must be a separate named dict entry; read all numbers from `data`. "
            "Model the spec exactly: constraints the spec states are HARD. Never add slack, shortage, "
            "backlog, penalty or relaxation variables unless the spec explicitly lists them; if the data "
            "make the problem infeasible, that is the correct answer.")

RELAX = re.compile(r"shortage|slack|penalt|relax|unmet|backlog|overflow|deficit|violation", re.I)

def relaxation_words(code, spec):
    """Relaxation-style words used in the code but absent from the confirmed spec."""
    return sorted({w.lower() for w in RELAX.findall(code)} - {w.lower() for w in RELAX.findall(spec)})

def ask(system, user):
    if BACKEND == "cmd":
        import shlex
        prompt = f"{system}\n\n---\n\n{user}"      # most CLIs have no separate system-prompt flag
        argv = shlex.split(CMD) + ([] if CMD_STDIN else [prompt])
        r = subprocess.run(argv, input=prompt if CMD_STDIN else None, capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(r.stderr[:500])
        return r.stdout
    if BACKEND == "cli":
        r = subprocess.run(["claude", "-p", "--system-prompt", system, "--tools", ""],
                           input=user, capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(r.stderr)
        return r.stdout
    with get_client().messages.stream(model=MODEL, max_tokens=16000, system=system,
                                messages=[{"role": "user", "content": user}]) as s:
        msg = s.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError("model refused")
    return "".join(b.text for b in msg.content if b.type == "text")

def load_build(code):
    ns = {}
    exec(code, ns)  # NOTE: run in a sandbox for client-facing use
    return ns["build"]

def main():
    problem = sys.argv[1]
    data = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
    spec = ask(SPEC_SYS, problem)
    print("=== SPEC (confirm with client) ===\n", spec)
    code = re.search(r"```python\n(.*?)```", ask(CODE_SYS, f"Spec:\n{spec}\n\nData keys: {list(data)}"), re.S).group(1)
    print("=== CODE ===\n", code)
    report = diagnose(load_build(code), data)
    print("=== REPORT ===\n", report)
    print("=== EXPLANATION ===\n", ask(
        "Explain this optimization result to a non-technical client in plain terms. "
        "If infeasible, name the conflicting constraints and suggest what to relax.",
        f"Problem: {problem}\nSpec: {spec}\nReport: {report}"))

if __name__ == "__main__":
    main()
