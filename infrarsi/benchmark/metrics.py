"""Pure scoring rules shared by online trials and offline audit."""
from collections import defaultdict
import math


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
        misses = {key: sum(key in r and r[key] > limits[key] for r in group)
                  for key in ("ttft_ms", "tpot_ms")}
        classes[name] = {"limit_misses": misses, "count": len(group), "attainment": good / len(group),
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
