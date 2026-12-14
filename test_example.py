import json, sys, logging
logging.disable(logging.CRITICAL)
sys.path.insert(0, "."); import assistant
from streamlit.testing.v1 import AppTest
i = int(sys.argv[1])
at = AppTest.from_file("app.py", default_timeout=600).run()
name = at.selectbox[0].options[i]
at.selectbox[0].select(name).run()
at.button[0].click().run(); at.button[1].click().run(); at.button[2].click().run()
ss = at.session_state
rep = ss.report if "report" in ss else {"status": "no report"}
out = {"example": name, "status": rep.get("status"), "objective": rep.get("objective"),
       "conflicts": rep.get("conflicts"), "flags": rep.get("flags"), "bisect": rep.get("bisect_gamma"),
       "relax_words": assistant.relaxation_words(ss.code, ss.spec) if "code" in ss else None,
       "app_warnings": [w.value[:80] for w in at.warning], "exceptions": len(at.exception)}
open(f"example_{i}.json", "w").write(json.dumps(out, default=float))
