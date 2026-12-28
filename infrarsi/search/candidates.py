"""Materialize one intervention and validate the code path it touches."""
from dataclasses import replace
import shutil

from .. import agent, runner, traces
from ..correctness import capture, replay, Violation
from ..execution.variant import Variant
from ..journal import write


def materialize(base, parent, proposal, evidence, directory, index, offline):
    action = proposal.get("action", "scheduler")
    if action == "config":
        params = agent.configure(proposal, parent.params, evidence["search_space"])
        return replace(parent, params=params, tensor_checked=False), set()
    if action not in ("scheduler", "kernel") or proposal.get("params"):
        raise ValueError("Expected a single config, scheduler or kernel intervention")
    child = base.parent / f"child-{index}"
    shutil.copytree(parent.root, child)
    eligible = agent.eligible(evidence)
    agent.apply_edits(child, proposal, eligible[action], offline)
    edits = {edit["site"] for edit in proposal["edits"]}
    sites = parent.sites | edits
    patch = agent.diff(base, child, sites)
    (directory / "engine.patch").write_text(patch)
    actions = parent.actions | {action}
    if edits.intersection(eligible["scheduler"]):
        actions |= {"scheduler"}
    # A caller can appear as both a scheduler and kernel site. Require both gates.
    if action == "scheduler" and edits.intersection(eligible["kernel"]):
        raise ValueError("Overlapping device site requires a kernel proposal")
    return Variant(child, parent.params, patch, sites, actions, parent.kernel_sites), edits


def run_check(executor, child, script, directory, index):
    key = f"check-{index}"
    validated = executor.log.get(key)
    if validated is None:
        try:
            runner.check_candidate(executor.target, child.root, script, directory,
                                   executor.workload.deadline, child.params)
            validated = {"passed": True}
        except (ValueError, OSError) as exc:
            validated = {"passed": False, "error": str(exc)}
        executor.log.put(key, validated)
    write(directory / "check.json", validated)
    if not validated["passed"]:
        raise Violation("external", validated["error"])


def preflight(executor, base, child, action, edits, profile, directory, index, cfg):
    for kind in sorted(child.actions - {"config"}):
        script = executor.workload.task.get("checks", {}).get(kind)
        if script:
            folder = directory if kind == action else directory / kind
            folder.mkdir(exist_ok=True)
            run_check(executor, child, script, folder, f"{index}-{kind}")
    if "kernel" in child.actions:
        if cfg["kernel_mode"] == "replay":
            if action == "kernel":
                new = capture.resolve(edits, profile, executor.target)
                child = replace(child, kernel_sites=tuple(sorted(set(child.kernel_sites + new))))
            rate = profile.get("profile_rate")
            if rate is None:
                rate = executor.workload.rates[0]
            replay.verify(executor, Variant(base, child.params), child, directory, index, rate, cfg)
        return replace(child, tensor_checked=True)
    return child


def extra_state(target, actions, action, profile):
    if "scheduler" not in actions or target.engine not in ("sglang", "vllm"):
        return False
    return action == "config" or profile.get("probe") != "scheduler"


def validate(executor, child, action, edits, profile, directory, index):
    if extra_state(executor.target, child.actions, action, profile):
        state = executor.run(child, "state-check", profile=True, rate=profile.get("profile_rate"),
                             probe="scheduler")
        check_state(state, directory)
    if not edits:
        return []
    check = executor.run(child, "hit-check", profile=True, rate=profile["profile_rate"],
                         probe=profile.get("probe"))
    if check.get("error"):
        failure = check.get("verification", {}).get("failure")
        if failure:
            raise Violation(**failure)
        raise Violation("hit-check", "candidate failed to start or reproduce diagnostic output")
    if (executor.target.engine in ("vllm", "sglang") and profile.get("probe") == "scheduler"):
        check_state(check, directory)
    hits = agent.eligible({**check, "engine": executor.target.engine})
    if not edits.issubset(hits[action]):
        raise Violation("hit-check", "Edited function not reached")
    comparison = traces.compare(profile, check, edits)
    write(directory / "comparison.json", comparison)
    return comparison


def check_state(result, directory):
    if result.get("error") or not result.get("scheduler_state"):
        failure = result.get("verification", {}).get("failure")
        if failure:
            raise Violation(**failure)
        raise Violation("scheduler_state", "unable to verify native scheduler state")
    write(directory / "state.json", result["scheduler_state"])
