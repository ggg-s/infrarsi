"""Compare returned token IDs and generated-token distributions on both engines."""
import http.client
import json
import math
import time

from . import Violation


def read_scores(port, task, item, deadline, k):
    payload = dict(model=task["model"], prompt=item["prompt"], temperature=0, stream=False,
                   max_tokens=item.get("max_tokens", item["tokens"]), return_token_ids=True,
                   logprobs=k)
    timeout = min(task.get("timeout_s", 60), deadline - time.monotonic())
    if timeout <= 0:
        raise Violation("logprobs", "deadline exceeded")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/completions", json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise Violation("logprobs", "engine rejected token_ids/logprobs", status=response.status)
        choice, = json.loads(response.read())["choices"]
        ids = choice["token_ids"]
        values = choice["logprobs"]["token_logprobs"]
        tops = choice["logprobs"]["top_logprobs"]
        if (choice["text"] != item["expected"] or not choice.get("finish_reason") or
                any(not isinstance(v, list) or len(v) != item["tokens"] for v in (ids, values, tops))
                or any(type(i) is not int or i < 0 for i in ids)
                or not all(isinstance(row, dict) and row for row in tops)):
            raise Violation("logprobs", "text, IDs, or probability shape mismatch")
        for value in [*values, *(x for row in tops for x in row.values())]:
            if type(value) not in (float, int) or not math.isfinite(value):
                raise Violation("logprobs", "non-finite token score")
        return {"ids": ids, "values": values, "top": tops, "finish": choice["finish_reason"]}
    except Violation:
        raise
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException) as exc:
        raise Violation("logprobs", "missing or invalid completion fields") from exc
    finally:
        conn.close()


def compare(reference, actual, cfg):
    worst, overlap = 0, 1
    if len(reference) != len(actual):
        raise Violation("logprobs", "sample count mismatch")
    for index, (left, right) in enumerate(zip(reference, actual)):
        if left["ids"] != right["ids"] or left["finish"] != right["finish"]:
            raise Violation("token_ids", "generated token IDs or finish reason changed", request=index)
        for pos, (a, b) in enumerate(zip(left["values"], right["values"])):
            delta = abs(a - b)
            x, y = set(left["top"][pos]), set(right["top"][pos])
            fraction = len(x & y) / max(len(x), len(y))
            for token in x & y:
                delta = max(delta, abs(left["top"][pos][token] - right["top"][pos][token]))
            if delta > cfg["logprob_atol"] or fraction < cfg["min_overlap"]:
                raise Violation("logprobs", "distribution drift", request=index, token=pos,
                                abs_error=delta, overlap=fraction)
            worst, overlap = max(worst, delta), min(overlap, fraction)
    return {"max_logprob_error": worst, "min_overlap": overlap}


def verify(port, workload, split, cfg, log, original):
    key = "golden-scores-" + split
    reference = log.get(key)
    if reference is None and not original:
        raise Violation("logprobs", "original reference unavailable")
    actual = [read_scores(port, workload.task, row, workload.deadline, cfg["top_k"])
              for row in workload.task[split]]
    if reference is None:
        log.put(key, actual)
        reference = actual
    return compare(reference, actual, cfg)
