"""Control calibration, paired acceptance and interpretation of observed metrics."""
import statistics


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
        symptoms = []
        for name, group in report["classes"].items():
            limits_for_class = {**limits, **task.get("class_slo", {}).get(name, {})}
            misses = group.get("limit_misses", {})
            for key, phase in (("ttft_ms", "queue_or_prefill"), ("tpot_ms", "decode")):
                if misses.get(key, 0):
                    symptoms.append({"class": name, "signal": phase, "limit_ms": limits_for_class[key],
                                     "misses": misses[key], "count": group["count"]})
        windows.append({"rate": report["rate"], "symptoms": symptoms,
                        "failed_classes": [name for name, row in report["classes"].items()
                                           if not row["passed"]],
                        "ttft_p99_to_default_limit": report["p99_ttft_ms"] / limits["ttft_ms"],
                        "tpot_p99_to_default_limit": (report["p99_tpot_ms"] or 0) / limits["tpot_ms"]})
    kernels = profile.get("kernels", [])
    return {"windows": windows, "device_observed": bool(profile.get("device_ms")),
            "top_kernel_share": kernels[0]["device_ms"] / profile["device_ms"]
            if kernels and profile.get("device_ms") else None,
            "cost_warning": "Summed device work does not establish the latency critical path."}
