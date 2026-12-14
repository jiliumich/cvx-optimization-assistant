import json, re, assistant
ps = json.load(open("problems.json"))
lines = [f'{p["id"]}: {re.sub(r"\s+"," ",p["text"])[:260]}' for p in ps]
SYS = ("Classify textbook exercises. A 'word problem' is an applied scenario with a real-world setting "
       "(engineering, finance, statistics, logistics, control, etc.) that can be modeled and solved "
       "numerically with example data. Include applied estimation, fitting, design, control, finance, communications and placement problems, even if the statement is short. Exclude proofs, 'show that', pure theory, geometry-of-sets facts, "
       "and closed-form derivations. Output ONLY a JSON list of the qualifying ids as STRINGS exactly as written (e.g. \"4.20\", never 4.2).")
out = assistant.ask(SYS, "\n".join(lines))
ids = json.loads(re.search(r"\[.*\]", out, re.S).group(0))
json.dump(ids, open("word_problems.json", "w"))
print(len(ids), ids)
