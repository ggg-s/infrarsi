"""Planning, control validation and paired decisions, independent of the agent."""
import math
import statistics


def plan(loop, optimize):
    task = loop.task
    controls = task.get("aa_repeats", 2) if optimize else 0
    precheck = int(optimize and task.get("reference_mode") == "concurrent")
    rounds = task["agent"].get("rounds", 2) if optimize else 0
    reserved = loop.reserved if optimize else 0
    limit = loop.budget.get("config_trials", 8)
    for n in (controls, rounds, loop.holdout_pairs, loop.max_trials, limit,
              task.get("repeat", 1), task.get("concurrency", 8)):
        if type(n) is not int or n < 0:
            raise ValueError("Counts and budgets must be nonnegative integers")
    if optimize and controls < 2:
        raise ValueError("At least two independent control runs are required")
    checks = task.get("checks", {})
    for action, filename in checks.items():
        if action not in ("scheduler", "kernel") or not (loop.target.root / filename).is_file():
            raise ValueError(f"Expected a local Python check for {action}")
    if optimize and task["agent"]["mode"] == "openai":
        if not task["agent"].get("model") or not task["agent"].get("url"):
            raise ValueError("OpenAI-compatible agent requires url and model")
    for key, value in (("timeout", task.get("timeout_s", 60)),
                       ("device_hours", loop.budget.get("device_hours", 24)),
                       ("agent timeout", task.get("agent", {}).get("timeout_s", 240))):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {key}")
    space = math.prod(len(set([loop.target.base[k], *values]))
                      for k, values in loop.target.search.items())
    # A/A observations double as the original configuration's development runs.
    extra = max(0, controls - 1) + precheck
    minimum = extra + 1 + (3 if optimize else 0) + reserved
    if loop.max_trials < minimum:
        raise ValueError(f"Need at least {minimum} trials including A/A and holdout")
    configs = min(limit, space, loop.max_trials - minimum + 1)
    return {"target": loop.target.name, "controls": controls, "holdout_precheck": precheck,
            "grid_size": space,
            "configurations": configs, "requested_rounds": rounds, "reserved": reserved,
            "budgeted_code_rounds": min(rounds, (loop.max_trials - extra - configs - reserved) // 3),
            "max_trials": loop.max_trials, "device_hours": loop.budget.get("device_hours", 24)}


def calibration(trials, objective):
    failures = [r["trial"] for r in trials if "score" not in r or
                any(rep["errors"] for rep in r.get("reports", []))]
    values = [max(r["reports"], key=lambda rep: rep["goodput_rps"])[objective]
              for r in trials if "score" in r]
    spread = None
    if values and statistics.median(values) > 0:
        spread = (max(values) - min(values)) / statistics.median(values)
    return {"valid": not failures, "failed_trials": failures,
            "objective": objective, "values": values, "relative_range": spread}


def verdict(pairs, changed, threshold):
    deltas = []
    reasons = []
    reference_ok = True
    for i, pair in enumerate(pairs):
        if not changed and "challenger" not in pair:
            score = pair["reference"].get("score")
            reference_ok &= bool(score and score[0])
            if not score or not score[0]:
                reasons.append(f"reference_failed_{i + 1}")
            continue
        left, right = (pair[k].get("score") for k in ("reference", "challenger"))
        reference_ok &= bool(left and left[0])
        if not left or not right:
            reasons.append(f"invalid_pair_{i + 1}")
        elif not right[0]:
            reasons.append(f"challenger_slo_{i + 1}")
        elif left[0]:
            deltas.append((right[1] - left[1]) / max(abs(left[1]), 1e-9))
    if not changed:
        reasons.append("unchanged")
    if not reasons and deltas:
        if len(deltas) != len(pairs):
            reasons.append("inconsistent_reference_feasibility")
        elif min(deltas) <= threshold:
            reasons.append("insufficient_gain")
    accepted = bool(pairs) and not reasons
    return {"pairs": pairs, "gains": deltas, "min_gain": threshold, "accepted": accepted,
            "reasons": reasons, "median_gain": statistics.median(deltas) if deltas else None,
            "chosen": "candidate" if accepted else ("tuned" if reference_ok and pairs else None)}


def diagnosis(parent, profile, task):
    limits = task["slo"]
    windows = []
    for report in parent["reports"]:
        windows.append({"rate": report["rate"],
                        "failed_classes": [name for name, row in report["classes"].items()
                                           if not row["passed"]],
                        "ttft_p99_to_default_limit": report["p99_ttft_ms"] / limits["ttft_ms"],
                        "tpot_p99_to_default_limit": (report["p99_tpot_ms"] or 0) / limits["tpot_ms"]})
    kernels = profile.get("kernels", [])
    return {"windows": windows, "device_observed": bool(profile.get("device_ms")),
            "top_kernel_share": kernels[0]["device_ms"] / profile["device_ms"]
            if kernels and profile.get("device_ms") else None,
            "cost_warning": "Summed device work does not establish the latency critical path."}
