# Optimization Assistant (prototype)

Turns a plain-English decision problem into a CVXPY model, runs it, and explains the result,
including **why a problem is infeasible**. Flow: problem -> editable spec -> CVXPY code -> run + checks -> explanation.

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
The LLM backend defaults to the **Claude Code CLI** (`claude -p`, uses your login, no API key).
To use the API instead: `export CVX_BACKEND=api ANTHROPIC_API_KEY=...`.

## Run the demo app
```bash
streamlit run app.py        # http://localhost:8501
```
Pick an example from the dropdown (or type your own), then: **Draft spec** -> edit/confirm ->
**Confirm and build model** -> **Run and check** -> optionally **Explain in plain English**.
Results show the objective, a solution table and chart, a constraints table with shadow prices,
and (if infeasible) a conflict chart. The *What-if* expander changes a scalar input and re-solves.

## Run log
Every app run is logged to `logs/runs.jsonl` (one JSON line per event: `spec`, `build`, `run`, `whatif`,
`explain`, `feedback`), grouped by `run_id`. It records the backend, problem, confirmed spec, generated code,
status, objective, flags, conflicts, any traceback, whether you edited the spec or code, timings, and 👍/👎 feedback.
Summarize with `python summarize_log.py` (failure rate, top errors, edit rate, feedback, flagged runs).
It stores problem text and numbers in plain text, so don't enable it for confidential client data without redaction.

## How the checks work (`cvx_diag.py`)
- Generated models follow one contract: `build(data) -> (objective, {name: constraint})`.
- **Infeasible:** each constraint gets a nonnegative slack; minimizing total slack shows which
  constraints conflict. The total is meaningful, the split between constraints is not unique.
- **Quasiconvex (DQCP):** solved with `solve(qcp=True)`, or by bisection on `data["gamma"]`
  when the model defines `bisect_range(data)`.
- **Suspicious optimum flags:** zero objective, all-zero solution, `nan` objective.
- The app warns if the code uses relaxation-style words (shortage, slack, penalty...) that are not in
  the confirmed spec, because an LLM can silently soften a hard constraint and hide an infeasibility.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit demo |
| `assistant.py` | LLM prompts + CLI/API backend; command-line pipeline |
| `cvx_diag.py` | Solve, verify constraints, slack analysis, bisection |
| `sandbox_runner.py` | Runs generated code in a separate process (timeout set by caller) |
| `extract_problems.py`, `classify.py` | Pull exercises from the Boyd & Vandenberghe PDF, pick word problems |
| `run_batch.py`, `judge.py` | Run problems through the pipeline; LLM-grade the generated models |
| `runlog.py`, `summarize_log.py` | Append-only run log and its summary |
| `test_diag.py`, `test_example.py` | Solver test; end-to-end app test for one example |

## Book benchmark (internal)
337 exercises extracted from *Convex Optimization* (`problems.json`); 29 selected as word problems
(`word_problems.json`). All 29 produced models that solve. Correctness is **not** established:
I hand-read 6 (5 correct, 1 partial, since fixed), a model graded 24 more (21 correct, 2 partial, 1 wrong: 7.9),
and the book has no answer key. Data in these runs is invented by the LLM, so numeric results are not comparable
to anything. `book.txt` and `problems.json` hold text from the book; they are git-ignored and not
included in this repo (see below to rebuild them from your own copy).

### Reproducing the benchmark
Needs your own copy of the book's PDF and a working LLM backend (see Setup).
```bash
# 1. PDF -> text. The original book.txt was made outside this repo; its page breaks are form feeds,
#    which is what poppler's pdftotext produces. Any extractor that keeps the "Exercises" headings
#    and the "4.12 ..." numbering should work, but equations come out garbled either way.
pdftotext -layout book.pdf book.txt

python extract_problems.py   # 2. book.txt -> problems.json (337 exercises, by "Exercises" heading + numbering)
python classify.py           # 3. LLM picks word problems -> word_problems.json (29 ids)
python run_batch.py $(python -c "import json;print(*json.load(open('word_problems.json')))")
                             # 4. LLM writes a model per exercise (up to 2 retries) -> out/<id>.py, results.jsonl
python judge.py              # 5. LLM grades each model -> judgments.json (correct / partial / wrong)
```
Notes:
- The backend is whatever `CVX_BACKEND` selects. The `cli` default does not pass `--model`, so it uses your
  Claude Code default; the `api` backend uses `MODEL` in `assistant.py`. Results differ by model.
- The model judging in step 5 is the same family that wrote the models, so treat its verdicts as a screen, not proof.
- The 6 hand-read exercises (5 correct, 1 partial, since fixed) are mentioned above but their notes are not kept.
- `judge.py` takes ids as arguments to *skip* (the hand-read ones); `run_batch.py` appends to `results.jsonl`.
- Steps 3-5 call the LLM once per problem or more, so they use quota.

## Known limitations
- Process isolation is not a security sandbox. Do not run untrusted input.
- Multi-part exercises: the model tends to cover the core step only (a `solve(data)` hook exists for outer loops).
- What-if only lists scalar inputs; models that keep all data in arrays show none.
- Only tested headlessly (Streamlit `AppTest`), not across browsers.
- The LLM can mis-state a problem; the spec-confirmation step is the main defense.
