"""Repeated windows within a process, and paired inference across fresh processes."""
from math import comb, isfinite
from statistics import median


def settings(task, optimize):
    if "statistics" not in task:
        return None
    policy = task["statistics"]
    if not isinstance(policy, dict) or set(policy) != {"windows"}:
        raise ValueError("Provide statistics.windows")
    n = policy["windows"]
    if type(n) is not int or not 3 <= n <= 101 or not n % 2:
        raise ValueError("Use an odd number of windows from 3 to 101")
    if optimize:
        controls = task.get("aa_repeats", 2)
        pairs = task.get("holdout_pairs", 3)
        if controls < 3 or not controls % 2 or pairs < 6 or pairs % 2 or pairs > 100:
            raise ValueError("Require odd A/A count >=3 and even holdout pair count in [6,100]")
        if not isfinite(task.get("min_gain", .03)):
            raise ValueError("Expected finite min_gain")
    return {"windows": n, "unit": "fresh_process", "aggregation": "median",
            "slo": "every_window", "confidence": .95}


def filename(rate_index, window):
    return f"requests-{rate_index}" + (f"-w{window}" if window else "") + ".json"


def aggregate(rows):
    """All windows must be valid. A fast window cannot erase a missed SLO."""
    if len(rows) == 1:
        return rows[0]
    if not all(r["valid"] and r["quality"] for r in rows):
        raise ValueError("Invalid measurement window")
    out = {"rate": rows[0]["rate"], "windows": len(rows), "classes": {},
           "errors": sum(r["errors"] for r in rows),
           "max_lag_ms": max(r["max_lag_ms"] for r in rows),
           "elapsed_s": sum(r["elapsed_s"] for r in rows)}
    for key in ("passed", "valid", "quality"):
        out[key] = all(r[key] for r in rows)
    for key in ("p99_ttft_ms", "p99_tpot_ms", "goodput_rps"):
        values = [r[key] for r in rows]
        out[key] = median(values) if None not in values else None
    for name in rows[0]["classes"]:
        groups = [r["classes"][name] for r in rows]
        out["classes"][name] = {
            "count": sum(g["count"] for g in groups), "errors": sum(g["errors"] for g in groups),
            "attainment": min(g["attainment"] for g in groups),
            "passed": all(g["passed"] for g in groups),
            "limit_misses": {k: sum(g["limit_misses"][k] for g in groups)
                             for k in groups[0]["limit_misses"]}}
    return out


def distribution(values):
    center = median(values)
    return {"median": center, "mad": median(abs(x - center) for x in values),
            "min": min(values), "max": max(values)}


def inference(gains, threshold):
    """Exact one-sided sign test and distribution-free lower bound on median gain."""
    n = len(gains)
    if n < 6 or not all(isfinite(x) for x in gains):
        raise ValueError("Incomplete paired inference")
    wins = sum(x > threshold for x in gains)
    p = sum(comb(n, i) for i in range(wins, n + 1)) / 2**n
    tail = 0
    for k in range(n):
        if tail + comb(n, k) > .05 * 2**n:
            break
        tail += comb(n, k)
    return {**distribution(gains), "pairs": n, "above_threshold": wins, "sign_p": p,
            "lower_bound": sorted(gains)[k - 1], "coverage": 1 - tail / 2**n,
            "ab_median": median(gains[::2]), "ba_median": median(gains[1::2])}
