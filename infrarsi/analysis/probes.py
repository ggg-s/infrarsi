"""Capabilities available to the planner. No model-supplied commands."""
from math import isfinite


def policy(task, target):
    config = task.get("diagnostics", {})
    mode = config.get("mode", "fixed" if target.cpu else "adaptive")
    limit = config.get("max_probes", 2)
    if mode not in ("fixed", "adaptive") or type(limit) is not int or not 0 <= limit <= 8:
        raise ValueError("Expected fixed/adaptive diagnostics and max_probes in [0, 8]")
    if type(config.get("gain_driven", False)) is not bool:
        raise ValueError("gain_driven must be boolean")
    if config.get("gain_driven") and (
            mode != "adaptive" or not limit or task["agent"].get("source_experiment")):
        raise ValueError("Gain-driven decisions require adaptive probes and open intervention choice")
    if mode == "adaptive" and task["agent"]["mode"] == "offline":
        raise ValueError("The offline demo requires fixed diagnostics")
    return {"mode": mode, "max_probes": limit if mode == "adaptive" else 1}


def available(target):
    probes = {"scheduler": "Instrument configured Python sites for host time, queue peaks and scheduler/KV invariants"}
    if not target.cpu:
        if getattr(target.adapter, "gauges", None):
            probes["runtime"] = "Sample /metrics for running, waiting and cache pressure. No source hits"
        if target.options.get("native_profile", True):
            device = "CANN/NPU" if target.backend == "ascend" else "CUDA"
            probes["timeline"] = device + " kernel shares and activity gaps without stacks or shapes"
            probes["operators"] = device + " with stacks and op shapes for source attribution (costly)"
    return probes


def validate_request(proposal, choices):
    name, rate = proposal.get("probe"), proposal.get("rate")
    if (type(rate) not in (int, float) or not isfinite(rate) or
            not any(c["probe"] == name and rate in c["rates"] for c in choices)):
        raise ValueError("Unavailable, repeated or over-budget diagnostic probe/rate")
    if proposal.get("params") or proposal.get("edits"):
        raise ValueError("An observation cannot change the candidate")
    return name, rate
