"""Decide which development candidates to retain. No access to holdout scores."""
import time

from .. import agent
from ..execution.variant import Variant
from ..journal import write
from . import candidates, evidence


def decide(log, index, settings, parent, context, directory, deadline):
    key = f"proposal-{index}"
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
    write(directory / "proposal.json", saved["proposal"])
    return saved["proposal"]


def search(executor, base, baseline, manifest, plan, hints):
    task = executor.workload.task
    settings = task["agent"]
    history = list(baseline.history)
    seen = {row["variant"] for row in history}
    best = baseline.best
    parent = Variant(base, best["params"])
    last_failure = None
    for index in range(plan["requested_rounds"]):
        if executor.log.step + 3 + plan["reserved"] > plan["max_trials"]:
            break
        profile = executor.run(parent, "observe", profile=True, rate=evidence.profile_rate(best))
        if profile.get("error"):
            history.append(profile)
            last_failure = profile["error"]
            break
        context = evidence.build(task, executor.target, manifest, best, profile, history,
                                 baseline.calibration, hints)
        directory = executor.log.out / f"proposal-{index}"
        directory.mkdir(exist_ok=True)
        write(directory / "evidence.json", context)
        proposal = None
        try:
            proposal = decide(executor.log, index, settings, parent, context, directory,
                              executor.workload.deadline)
            if proposal.get("stop") or proposal.get("action") == "stop":
                last_failure = None
                break
            child, edits = candidates.materialize(base, parent, proposal, context, directory, index,
                                                  settings["mode"] == "offline")
            if child.identity in seen:
                raise ValueError("Duplicate parameter and patch combination")
            seen.add(child.identity)
            comparison = []
            if edits:
                action = proposal.get("action", "scheduler")
                comparison = candidates.validate(executor, child, action, edits, profile,
                                                 directory, index)
            trial = executor.run(child, "candidate")
            last_failure = None
            history.append({"proposal": proposal, "result": trial, "comparison": comparison})
            if "score" in trial and trial["score"] > best["score"]:
                parent, best = child, trial
        except (ValueError, SyntaxError, KeyError, IndexError, TypeError, OSError) as exc:
            last_failure = str(exc)
            history.append({"rejected": last_failure, "proposal": proposal})
            write(directory / "rejection.json", history[-1])
    if last_failure and not any("result" in item for item in history):
        raise RuntimeError(f"Agent did not complete an experiment: {last_failure}")
    return parent, best, history
