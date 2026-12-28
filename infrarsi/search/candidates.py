"""Materialize one intervention and validate the code path it touches."""
from dataclasses import replace
import shutil

from .. import agent, runner, traces
from ..execution.variant import Variant
from ..journal import write


def materialize(base, parent, proposal, evidence, directory, index, offline):
    action = proposal.get("action", "scheduler")
    if action == "config":
        params = agent.configure(proposal, parent.params, evidence["search_space"])
        return replace(parent, params=params), set()
    if action not in ("scheduler", "kernel") or proposal.get("params"):
        raise ValueError("Expected a single config, scheduler or kernel intervention")
    child = base.parent / f"child-{index}"
    shutil.copytree(parent.root, child)
    agent.apply_edits(child, proposal, agent.eligible(evidence)[action], offline)
    edits = {edit["site"] for edit in proposal["edits"]}
    sites = parent.sites | edits
    patch = agent.diff(base, child, sites)
    (directory / "engine.patch").write_text(patch)
    return Variant(child, parent.params, patch, sites), edits


def run_check(executor, child, script, directory, index):
    key = f"check-{index}"
    validated = executor.log.get(key)
    if validated is None:
        try:
            runner.check_candidate(executor.target, child.root, script, directory,
                                   executor.workload.deadline)
            validated = {"passed": True}
        except (ValueError, OSError) as exc:
            validated = {"passed": False, "error": str(exc)}
        executor.log.put(key, validated)
    write(directory / "check.json", validated)
    if not validated["passed"]:
        raise ValueError(validated["error"])


def validate(executor, child, action, edits, profile, directory, index):
    script = executor.workload.task.get("checks", {}).get(action)
    if script:
        run_check(executor, child, script, directory, index)
    check = executor.run(child, "hit-check", profile=True, rate=profile["profile_rate"],
                         probe=profile.get("probe"))
    if check.get("error"):
        raise ValueError(check["error"])
    hits = agent.eligible({**check, "engine": executor.target.engine})
    if not edits.issubset(hits[action]):
        raise ValueError("Edited function not reached")
    comparison = traces.compare(profile, check, edits)
    write(directory / "comparison.json", comparison)
    return comparison
