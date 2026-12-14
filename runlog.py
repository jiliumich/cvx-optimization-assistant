"""Append-only JSONL run log. One line per event, grouped by run_id."""
import json, os, time, uuid
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "runs.jsonl")

def new_run_id():
    return uuid.uuid4().hex[:8]

MAX_BYTES = 5 * 1024 * 1024   # rotate at 5 MB
KEEP = 5                      # keep runs.jsonl plus runs.1.jsonl ... runs.5.jsonl

def _rotate():
    if os.path.exists(PATH) and os.path.getsize(PATH) >= MAX_BYTES:
        base = PATH[:-len(".jsonl")]
        for i in range(KEEP - 1, 0, -1):
            if os.path.exists(f"{base}.{i}.jsonl"):
                os.replace(f"{base}.{i}.jsonl", f"{base}.{i + 1}.jsonl")
        os.replace(PATH, f"{base}.1.jsonl")

def log(run_id, event, **fields):
    try:
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        _rotate()
        with open(PATH, "a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": run_id,
                                "event": event, **fields}, default=str) + "\n")
    except Exception:
        pass  # logging must never break the app
