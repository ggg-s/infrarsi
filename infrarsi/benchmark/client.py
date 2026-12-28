"""Client-side measurement for streaming OpenAI-compatible completions."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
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
        output = "".join(chunks)
        correct = output == item["expected"] and tokens == item["tokens"]
        mismatch = {}
        if not correct:
            offset = next((i for i, (a, b) in enumerate(zip(output, item["expected"])) if a != b),
                          min(len(output), len(item["expected"])))
            mismatch = {"mismatch": {"first_diff_char": offset, "actual_tokens": tokens,
                                     "expected_tokens": item["tokens"]}}
        return {
            "correct": correct, **mismatch,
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
