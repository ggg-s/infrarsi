"""Evidence for choosing among interventions. Timings from different probes stay separate."""
from ..benchmark.reliability import distribution


def attribute(best, task, observations):
    symptoms = []
    for report in best["reports"]:
        for name, group in report["classes"].items():
            limits = {**task["slo"], **task.get("class_slo", {}).get(name, {})}
            symptoms.append({"class": name, "rate": report["rate"],
                             "misses": group["limit_misses"],
                             "attainment": group["attainment"], "limits": limits})
    signals = []
    for obs in observations:
        if "error" in obs:
            continue
        row = {"id": obs["id"], "probe": obs["probe"], "rate": obs["profile_rate"]}
        if obs.get("metrics"):
            row["runtime_peaks"] = obs["metrics"]["peaks"]
        if obs.get("scheduler_state"):
            row["post_dispatch"] = obs["scheduler_state"]
            row["host"] = [{k: site.get(k) for k in ("site", "calls", "host_ms", "peak_counts")}
                           for site in obs["profile"][:6]]
        if obs.get("device_windows"):
            row["timelines"] = []
            for window in obs["device_windows"]:
                span = window["span_ms"]
                if span:
                    row["timelines"].append({
                        "file_index": window.get("file_index"), "pid": window.get("pid"),
                        "recorded_fraction": window["covered_ms"] / span,
                        "gap_before_submit_fraction": window.get("before_submit_ms", 0) / span,
                        "gap_after_submit_fraction": window.get("after_submit_ms", 0) / span,
                        "unlinked_fraction": window.get("unknown_gap_ms",
                                                        span - window["covered_ms"]) / span})
        if obs.get("device_ms"):
            row["hotspots"] = [
                {"kernel": k["name"], "source": k.get("jit_site") or k.get("launch_site"),
                 "calls": k["calls"], "mean_us": 1000*k["device_ms"]/k["calls"],
                 "device_share": k["device_ms"]/obs["device_ms"]}
                for k in obs["kernels"][:6]]
        signals.append(row)
    return {"slo": symptoms, "signals": signals,
            "interpretation": "Per trace rank. Before-submit is gap until next linked host API "
            "start. After-submit includes API execution, dispatch and dependencies. "
            "Unrecorded work, synchronization and probe overhead remain possible."}


def build(task, target, best, calibration, observations, remaining, inherited):
    processes = calibration.get("processes")
    noise = 0
    if processes and processes["median"]:
        noise = processes["mad"] / processes["median"]
    threshold = max(task.get("min_gain", .03), noise)
    costs = {}
    for action in ("config", "scheduler", "kernel"):
        actions = set(inherited) | {action}
        replay = "kernel" in actions and task.get("correctness", {}).get("kernel_mode", "replay") == "replay"
        cost = 1 + int(action != "config") + int(replay)
        if action == "config" and "scheduler" in actions and not target.cpu:
            cost += 1
        costs[action] = {"min_trials": cost, "affordable": cost <= remaining,
                         "requires_source_probe": action != "config"}
    return {"minimum_useful_gain": threshold, "relative_mad": noise, "costs": costs,
            "dev_windows": [distribution([w["goodput_rps"] for w in group])
                            for group in best.get("windows", [])],
            "attribution": attribute(best, task, observations),
            "require_observation": True}


def screen(proposal, context):
    policy = context.get("decision_policy")
    action = proposal["action"]
    if not policy or action in ("probe", "stop"):
        return
    if not set(proposal["evidence"]) - {"parent"}:
        raise ValueError("Collect and cite at least one diagnostic observation")
    if not policy["costs"][action]["affordable"]:
        raise ValueError("Insufficient development budget")
    if context["parent"]["score"][0] and proposal["expected_gain"][1] <= policy["minimum_useful_gain"]:
        raise ValueError("Expected upside does not clear noise and acceptance threshold")
