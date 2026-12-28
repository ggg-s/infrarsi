"""Copied into an instrumented package snapshot for diagnostic runs only."""
from contextlib import contextmanager
import json
import os
import time


@contextmanager
def span(site, args=None, state=None):
    counts = {}
    if state:
        # Read only host-side collections. Avoid device sync from tensor conversions.
        owner = state.get("self")
        fields = getattr(owner, "__dict__", {})
        for name in ("waiting", "waiting_queue", "running", "running_reqs"):
            collection = fields.get(name)
            if collection is not None and hasattr(collection, "__len__"):
                counts[name] = len(collection)
        batch = state.get("running_batch")
        requests = getattr(batch, "reqs", None)
        if isinstance(requests, (list, tuple)):
            counts["running_batch"] = len(requests)
    start = time.perf_counter_ns()
    try:
        yield
    finally:
        row = {"site": site, "pid": os.getpid(), "rank": os.getenv("RANK"), "counts": counts,
               "host_ns": time.perf_counter_ns() - start}
        if args is not None:
            row["input"] = hash(args)
        with open(os.path.join(os.environ["INFRARSI_EVENTS"], f"{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
