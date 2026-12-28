"""Client-side measurement for streaming OpenAI-compatible completions."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import math
import time


def samples(task, split):
    rows = task[split]
    if not rows:
        raise ValueError(f"Empty {split} workload")
    for row in rows:
        if not row["prompt"] or type(row["tokens"]) is not int or row["tokens"] <= 0:
            raise ValueError("Each sample needs prompt and a positive tokens value")
        if "expected" in row and not row["expected"]:
            raise ValueError("Omit expected to capture a baseline, or provide a nonempty string")
    return rows


def complete(port, model, item, timeout):
    payload = json.dumps({
        "model": model, "prompt": item["prompt"], "max_tokens": item.get("max_tokens", item["tokens"]),
        "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
    })
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    start = time.monotonic()
    first = last = None
    tokens = None
    chunks = []
    try:
        connection.request("POST", "/v1/completions", payload,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(240)!r}")
        for line in response:
            if time.monotonic() - start > timeout:
                raise TimeoutError("Completion deadline exceeded")
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            stream = json.loads(data)
            if stream.get("usage"):
                tokens = stream["usage"]["completion_tokens"]
            for choice in stream.get("choices", []):
                if choice["text"]:
                    last = time.monotonic()
                    if first is None:
                        first = last
                    chunks.append(choice["text"])
        else:
            raise ValueError("Missing [DONE]")
        if not first or type(tokens) is not int or tokens <= 0:
            raise ValueError("Empty stream or missing completion_tokens")
        if "expected" not in item:
            return {"output": "".join(chunks), "tokens": tokens}
        return {
            "correct": "".join(chunks) == item["expected"] and tokens == item["tokens"],
            "tokens": tokens, "ttft_ms": 1000 * (first - start),
            "tpot_ms": 1000 * (last - first) / max(tokens - 1, 1),
            "latency_ms": 1000 * (time.monotonic() - start),
        }
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        return {"error": str(exc)}
    finally:
        connection.close()


def measure(port, task, split, rate, deadline):
    workload = samples(task, split)
    count = len(workload) * task.get("repeat", 1)
    limit = task.get("concurrency", 8)
    start = time.monotonic()

    def send(index):
        item = workload[index % len(workload)]
        due = start + index / rate if rate else time.monotonic()
        now = time.monotonic()
        base = {"index": index, "class": item.get("class", "default"),
                "sent_s": now - start, "lag_ms": max(0, now - due) * 1000}
        if now >= deadline:
            return {**base, "error": "Budget exhausted"}
        response = complete(port, task["model"], item,
                            min(task.get("timeout_s", 60), deadline - now))
        return {**base, **response}

    futures = []
    with ThreadPoolExecutor(max_workers=limit) as pool:
        for index in range(count):
            if rate:
                due = start + index / rate
                if due >= deadline:
                    raise TimeoutError("Insufficient budget for the arrival window")
                time.sleep(max(0, due - time.monotonic()))
            futures.append(pool.submit(send, index))
    rows = [f.result() for f in futures]
    elapsed = time.monotonic() - start
    if time.monotonic() >= deadline:
        raise TimeoutError("Trial exceeded the run budget")
    return {"rows": rows, "elapsed_s": elapsed, "rate": rate}


def summarize(observation, task):
    rows = observation["rows"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["class"]].append(row)
    classes = {}
    total_good = total_errors = 0
    for name, group in groups.items():
        limits = {**task["slo"], **task.get("class_slo", {}).get(name, {})}
        good = sum(bool(r.get("correct")) and r["ttft_ms"] <= limits["ttft_ms"]
                   and r["tpot_ms"] <= limits["tpot_ms"] for r in group)
        errors = sum("error" in r for r in group)
        total_good += good
        total_errors += errors
        classes[name] = {"count": len(group), "attainment": good / len(group),
                         "errors": errors,
                         "passed": good / len(group) >= limits["attainment"]
                         and errors / len(group) <= limits.get("error_rate_max", 0)}
    window = len(rows) / observation["rate"] if observation["rate"] else observation["elapsed_s"]
    times = sorted(r["ttft_ms"] for r in rows if "ttft_ms" in r)
    token_times = sorted(r["tpot_ms"] for r in rows if "tpot_ms" in r and r.get("tokens", 2) > 1)
    lag = max(r["lag_ms"] for r in rows)
    quality = all(r.get("correct", True) for r in rows)
    valid = bool(times) and lag <= task.get("max_lag_ms", 100)
    return {
        "classes": classes, "quality": quality, "valid": valid, "errors": total_errors,
        "passed": valid and quality and all(c["passed"] for c in classes.values()),
        "max_lag_ms": lag, "rate": observation["rate"],
        "goodput_rps": total_good / window,
        "p99_ttft_ms": times[math.ceil(.99 * len(times)) - 1] if times else None,
        "p99_tpot_ms": token_times[math.ceil(.99 * len(token_times)) - 1] if token_times else None,
        "elapsed_s": observation["elapsed_s"],
    }


def score(reports, objective):
    """Prefer feasible trials. For discovery, rank near misses by worst class."""
    if any(not r["valid"] or not r["quality"] for r in reports):
        raise ValueError("Invalid load or incorrect model output")
    feasible = [r for r in reports if r["passed"]]
    if not feasible:
        return False, max(min(c["attainment"] for c in r["classes"].values()) for r in reports)
    if objective == "p99_ttft_ms":
        return True, -feasible[0]["p99_ttft_ms"]
    return True, max(r["goodput_rps"] for r in feasible)
