"""Bounded sampling of engine gauges. Never retain Prometheus labels."""
from contextlib import contextmanager
import http.client
import math
import threading


def parse(body, gauges):
    sample = {}
    for line in body.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].strip().partition(" ")[0]
        metric = gauges.get(name)
        if not metric:
            continue
        try:
            value = float(line.rsplit("}", 1)[-1].split()[0] if "{" in line else line.split()[1])
        except (IndexError, ValueError):
            continue
        if math.isfinite(value):
            sample[metric] = max(value, sample.get(metric, value))
    return sample


def scrape(port, gauges):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/metrics")
        reply = conn.getresponse()
        if reply.status != 200:
            return {}
        return parse(reply.read(2 ** 22).decode("utf8", "replace"), gauges)
    except (OSError, http.client.HTTPException):
        return {}
    finally:
        conn.close()


@contextmanager
def sample_metrics(port, gauges):
    stop = threading.Event()
    summary = {"samples": 0, "missing": 0, "peaks": {},
               "semantics": "Peak across samples and label sets. Gauges can lag short runs."}

    def sample():
        while True:
            values = scrape(port, gauges)
            summary["samples" if values else "missing"] += 1
            for key, value in values.items():
                summary["peaks"][key] = max(value, summary["peaks"].get(key, value))
            if stop.wait(.2):
                break

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield summary
    finally:
        stop.set()
        worker.join(2)
