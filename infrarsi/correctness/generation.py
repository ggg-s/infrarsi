"""Developer and sealed-set traffic checks. Return failure locations, never prompts."""
import http.client
import json
import time

from .. import benchmark
from . import Violation


def check_rows(rows, stage, expected):
    seen = set()
    for row in rows:
        index = row["index"]
        if index in seen or index < 0 or index >= expected:
            raise Violation(stage, "request identity mismatch", request=index)
        seen.add(index)
        if not row.get("correct"):
            raise Violation(stage, "request failed" if "error" in row else "output mismatch",
                            request=index, **row.get("mismatch", {}))
    if len(seen) != expected:
        raise Violation(stage, "missing response", expected=expected, actual=len(seen))


def replay(port, workload, split, interleaved=False):
    task = workload.task
    rows = list(reversed(task[split]))
    stage = "reordered"
    if interleaved:
        stage = "interleaved"
        rows = [rows[-1], *rows, rows[0], rows[-1]]
    concurrency = max(2, task.get("concurrency", 8)) if interleaved else 1
    replay_task = dict(task, repeat=1, concurrency=concurrency, **{split: rows})
    observed = benchmark.measure(port, replay_task, split, 0, workload.deadline)
    check_rows(observed["rows"], stage, len(rows))
    return len(rows)


def cancel(port, workload, split):
    task = workload.task
    sample = max(task[split], key=lambda row: row["tokens"])
    timeout = min(task.get("timeout_s", 60), workload.deadline - time.monotonic())
    if timeout <= 0:
        raise Violation("cancel", "deadline exceeded")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = dict(model=task["model"], prompt=sample["prompt"], temperature=0,
                   max_tokens=sample.get("max_tokens", sample["tokens"]), stream=True)
    try:
        conn.request("POST", "/v1/completions", json.dumps(payload),
                     {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status == 200:
                for line in response:
                    if time.monotonic() >= workload.deadline or line.strip() == b"data: [DONE]":
                        break
                    if line.startswith(b"data:") and any(
                            choice.get("text") for choice in json.loads(line[5:]).get("choices", [])):
                        return
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise Violation("cancel", "stream interrupted before first token") from exc
    finally:
        conn.close()
    raise Violation("cancel", "could not start cancellation probe")
