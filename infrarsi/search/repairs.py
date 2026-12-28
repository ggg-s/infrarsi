"""Bounded retries from an unchanged parent. No holdout feedback enters this loop."""
from .. import agent
from ..analysis import forecast, decision
from ..correctness import Violation
from ..journal import write
from . import candidates, diagnostics


def attempt(executor, base, parent, proposal, profile, context, directory, key, seen, cfg):
    action = proposal.get("action", "scheduler")
    offline = executor.workload.task["agent"]["mode"] == "offline"
    try:
        child, edits = candidates.materialize(base, parent, proposal, context, directory, key, offline)
    except (SyntaxError, ValueError) as exc:
        raise Violation("edit", str(exc)[:300]) from exc
    if child.identity in seen:
        raise ValueError("Duplicate parameter and patch combination")
    seen.add(child.identity)
    child = candidates.preflight(executor, base, child, action, edits, profile, directory, key, cfg)
    comparison = candidates.validate(executor, child, action, edits, profile, directory, key)
    trial = executor.run(child, "candidate")
    if "error" in trial:
        failure = trial.get("verification", {}).get("failure")
        if failure:
            raise Violation(**failure)
        raise Violation("candidate", "candidate launch or measurement failed")
    return child, {"proposal": proposal, "result": trial, "comparison": comparison}


def run(executor, base, parent, proposal, profile, context, directory, index, seen, plan):
    cfg = plan["correctness"]
    settings = executor.workload.task["agent"]
    action = proposal.get("action", "scheduler")
    source = proposal.get("source_probe")
    cost = 1 + int(action != "config") + int(
        ("kernel" in parent.actions or action == "kernel") and cfg["kernel_mode"] == "replay")

    def cost_for(proposed):
        actions = parent.actions | {action}
        if action == "kernel" and any(e.get("site") in agent.eligible(context)["scheduler"]
                                      for e in proposed.get("edits", []) if isinstance(e, dict)):
            actions |= {"scheduler"}
        return cost + int(candidates.extra_state(executor.target, actions, action, profile))

    failures = []
    folder = directory
    for retry in range(cfg["repairs"] + 1):
        if executor.log.spent + cost_for(proposal) + plan["reserved"] > plan["max_trials"]:
            raise ValueError("Insufficient budget to validate candidate and preserve holdout")
        key = f"{index}-repair-{retry}" if retry else str(index)
        if retry:
            folder = directory / f"repair-{retry}"
            view = dict(context, repair={"attempt": retry, "failures": failures.copy(),
                                        "failed_proposal": proposal, "action": action})
            proposal = diagnostics.decide(executor.log, f"proposal-{key}", settings, parent,
                                          view, folder, executor.workload.deadline)
            if proposal.get("action") == "stop" and proposal.get("stop"):
                return None, {"proposal": proposal, "stopped": True, "failures": failures}
            if proposal.get("action", "scheduler") != action or proposal.get("source_probe") != source:
                raise ValueError("Repair cannot change intervention type or source probe")
            if not isinstance(proposal.get("root_cause"), str) or not proposal["root_cause"].strip():
                raise ValueError("Repair requires a root_cause")
            if "diagnostic_plan" in context:
                forecast.validate(proposal, context["observations"], context["objective"])
                decision.screen(proposal, context)
            if executor.log.spent + cost_for(proposal) + plan["reserved"] > plan["max_trials"]:
                raise ValueError("Insufficient budget for repaired candidate checks")
        try:
            child, item = attempt(executor, base, parent, proposal, profile, context,
                                  folder, key, seen, cfg)
            item["failures"] = failures
            write(directory / "resolution.json", {"attempt": retry, "variant": child.identity,
                                                  "trial": item["result"]["trial"]})
            return child, item
        except Violation as exc:
            failures.append(exc.failure)
            write(folder / "failure.json", exc.failure)
            if retry == cfg["repairs"] or settings["mode"] == "offline":
                raise
