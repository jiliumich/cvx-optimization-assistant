import re, json
lines = open("book.txt").read().split("\n")
starts = [i for i,l in enumerate(lines) if re.match(r"^\s*Exercises\s*$", l)]
bounds = starts[:10]
# each chapter's exercises run until the next chapter heading / bibliography
out = []
for k, s in enumerate(bounds):
    end = bounds[k+1] if k+1 < len(bounds) else len(lines)
    chunk = lines[s+1:end]
    ch = None; cur = None
    for l in chunk:
        m = re.match(r"^\s{0,12}(\d{1,2})\.(\d{1,2})\s+(\S.*)$", l)
        if m and (cur is None or int(m.group(1)) == ch):
            ch = int(m.group(1))
            cur = {"id": f"{m.group(1)}.{m.group(2)}", "text": m.group(3)}
            out.append(cur)
        elif cur is not None:
            cur["text"] += "\n" + l.rstrip()
json.dump(out, open("problems.json","w"), indent=1)
print(len(out))
from collections import Counter
print(sorted(Counter(p["id"].split(".")[0] for p in out).items(), key=lambda x:int(x[0])))
