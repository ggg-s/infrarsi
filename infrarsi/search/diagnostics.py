"""One resumable diagnostic conversation per parent, isolated from holdout."""
import time

from .. import agent, evaluation
from ..analysis import decision, forecast, probes
from ..analysis.opportunities import decision_context
from ..journal import write
from . import evidence


def decide(log, key, settings, parent, context, directory, deadline):
    directory.mkdir(exist_ok=True)
    write(directory / "evidence.json", context)
    saved = log.get(key)
    if saved is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Experiment budget exhausted")
        bounded = dict(settings, timeout_s=min(remaining, settings.get("timeout_s", 240)))
        try:
            saved = {"proposal": agent.propose(bounded, parent.root, context, directory)}
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            saved = {"error": str(exc)}
        log.put(key, saved)
    if "error" in saved:
        raise ValueError(saved["error"])
    filename = "probe.json" if saved["proposal"].get("action") == "probe" else "proposal.json"
    write(directory / filename, saved["proposal"])
    return saved["proposal"]


def diagnose(executor, parent, best, history, calibration, manifest, plan, hints, index, directory):
    task, target = executor.workload.task, executor.target
    policy = plan["diagnostics"]
    adaptive = policy["mode"] == "adaptive"
    key = f"proposal-{index}"
    rate = evidence.profile_rate(best)
    profile = {"profile_rate": None, "profile": []}
    if not adaptive:
        profile = executor.run(parent, "observe", profile=True, rate=rate)
        if "error" in profile:
            raise ValueError(profile["error"])
    context = evidence.build(task, target, manifest, best, profile, history, calibration, hints)
    context["verification_policy"] = {
        **plan["correctness"], "task_checks": sorted(task.get("checks", {})),
        "replay_sites": target.options.get("replay_sites", {}),
        "inherited_actions": sorted(parent.actions)}
    if not adaptive:
        proposal = decide(executor.log, key, task["agent"], parent, context, directory,
                          executor.workload.deadline)
        return proposal, profile, context

    context.update(decision_context(task, target, manifest, best, calibration))
    context["inspected_sources"] = {s: agent.source_context(parent.root, s, 3000)
                                    for s in target.sites[:6]}
    observations = context["observations"] = []
    remaining = plan["max_trials"] - plan["reserved"] - executor.log.spent
    replay_required = ("kernel" in parent.actions and
                       plan["correctness"]["kernel_mode"] == "replay")
    limit = min(policy["max_probes"], max(0, remaining - 2 - int(replay_required)))
    rates = [row["rate"] for row in best["reports"]]
    for step in range(limit + 1):
        choices = []
        if step < limit:
            for name, description in probes.available(target).items():
                unused = [r for r in rates if not any(o["probe"] == name and o["profile_rate"] == r
                                                       for o in observations)]
                if unused:
                    choices.append({"probe": name, "rates": unused, "purpose": description})
        context["diagnostic_plan"] = {"choices": choices, "preferred_rate": rate,
                                      "trials_before_holdout": remaining - step,
                                      "probes_left": limit - step if choices else 0}
        if task.get("diagnostics", {}).get("gain_driven"):
            context["decision_policy"] = decision.build(
                task, target, best, calibration, observations, remaining-step, parent.actions)
            context["screening_reference"] = context["decision_policy"]["minimum_useful_gain"]
        folder = directory if step == 0 else directory / f"decision-{step}"
        proposal = decide(executor.log, f"{key}-decision-{step}", task["agent"], parent,
                          context, folder, executor.workload.deadline)
        forecast.validate(proposal, observations, context["objective"])
        decision.screen(proposal, context)
        if context.get("source_experiment") and proposal["action"] == "config":
            raise ValueError("This experiment requires a source change or stop")
        if proposal["action"] != "probe":
            if proposal["action"] in ("scheduler", "kernel"):
                profile = next(o for o in observations if o["id"] == proposal["source_probe"])
                context = {**context, **profile}
            if "decision_policy" in context:
                write(directory / "decision-policy.json", context["decision_policy"])
            write(directory / "proposal.json", proposal)
            write(directory / "diagnosis.json", {"observations": observations, "decision": proposal,
                                                "parent_trial": best["trial"],
                                                "screening_reference": context["screening_reference"]})
            return proposal, profile, context
        name, selected = probes.validate_request(proposal, choices)
        result = executor.run(parent, "observe", profile=True, rate=selected, probe=name)
        obs = {**result, "id": f"p{step + 1}", "request": proposal}
        if "error" not in obs:
            obs["eligible"] = agent.eligible({**obs, "engine": target.engine})
            obs["diagnosis"] = evaluation.diagnosis(best, obs, task)
        observations.append(obs)
        write(directory / "observations.json", observations)
    raise ValueError("Diagnostic budget exhausted")
