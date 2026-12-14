import json, re, sys
from concurrent.futures import ThreadPoolExecutor
import assistant
probs = {p["id"]: p["text"] for p in json.load(open("problems.json"))}
ids = [i for i in json.load(open("word_problems.json")) if i not in sys.argv[1:]]
SYS = ("You are a strict grader of optimization models. Given a textbook exercise and a CVXPY model written for it, "
       "decide whether the model correctly captures what the exercise asks to formulate/solve. "
       "Verdict 'correct': math matches the intended formulation. 'partial': core step right but a required part missing. "
       "'wrong': mathematically different problem or invalid reformulation. Example data being invented is fine. "
       'Reply ONLY with JSON: {"verdict": "...", "reason": "one sentence"}')
def judge(pid):
    text = re.sub(r"[ \t]+", " ", probs[pid])[:3000]
    code = open(f"out/{pid}.py").read()
    out = assistant.ask(SYS, f"EXERCISE {pid}:\n{text}\n\nMODEL:\n{code[:5000]}")
    try:
        j = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
    except Exception:
        j = {"verdict": "unparsed", "reason": out[:100]}
    return pid, j
with ThreadPoolExecutor(4) as ex:
    res = dict(ex.map(judge, ids))
json.dump(res, open("judgments.json", "w"), indent=1)
for k, v in res.items(): print(k, v["verdict"], "-", v["reason"][:140])
