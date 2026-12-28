"""Check the decision contract and evaluate a forecast on clean dev measurements."""
import math


def require_text(proposal, *keys):
    for key in keys:
        if not isinstance(proposal.get(key), str) or not proposal[key].strip():
            raise ValueError(f"Expected non-empty {key}")


def validate(proposal, observations, objective):
    action = proposal.get("action")
    if action == "stop":
        require_text(proposal, "stop")
        return
    if proposal.get("stop"):
        raise ValueError("Use action stop to abstain")
    require_text(proposal, "hypothesis", "prediction")
    if action == "probe":
        return
    if action not in ("config", "scheduler", "kernel"):
        raise ValueError("Unknown diagnostic action")
    require_text(proposal, "bottleneck", "alternatives", "basis")
    ids = proposal.get("evidence")
    valid = {"parent", *(o["id"] for o in observations if "error" not in o)}
    if not isinstance(ids, list) or "parent" not in ids or not set(ids) <= valid:
        raise ValueError("Cite parent and only successful observation IDs")
    if action == "config" and proposal.get("edits"):
        raise ValueError("Config cannot include edits")
    if action != "config" and proposal.get("source_probe") not in set(ids) - {"parent"}:
        raise ValueError("Source changes require one cited source_probe")
    if proposal.get("confidence") not in ("low", "medium", "high"):
        raise ValueError("Expected low, medium or high confidence")
    bounds = proposal.get("expected_gain")
    if (not isinstance(bounds, list) or len(bounds) != 2 or
            not all(type(x) in (float, int) and math.isfinite(x) for x in bounds)
            or bounds[0] > bounds[1] or (objective == "p99_ttft_ms" and bounds[1] > 1)):
        raise ValueError("Expected finite ordered relative expected_gain bounds")


def compare(parent, candidate, proposal, context):
    before, after = parent["score"], candidate.get("score")
    gain = None
    if after and before[0] and after[0] and before[1]:
        gain = (after[1] - before[1]) / abs(before[1])
    low, high = proposal["expected_gain"]
    return {"objective": context["objective"], "parent_trial": parent["trial"],
            "action": proposal["action"], "bottleneck": proposal["bottleneck"],
            "confidence": proposal["confidence"], "basis": proposal["basis"],
            "screening_reference": context["screening_reference"],
            "candidate_trial": candidate["trial"], "expected_gain": [low, high],
            "above_screening_reference_possible": high > context["screening_reference"],
            "observed_dev_gain": gain, "within_range": low <= gain <= high if gain is not None else None,
            "parent_feasible": before[0], "candidate_feasible": after[0] if after else None}
