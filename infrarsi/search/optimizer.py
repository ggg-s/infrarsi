"""Select development candidates without access to holdout scores."""
from ..analysis import forecast
from ..execution.variant import Variant
from ..journal import write
from . import candidates, diagnostics


def search(executor, base, baseline, manifest, plan, hints):
    task = executor.workload.task
    settings = task["agent"]
    history = list(baseline.history)
    seen = {row["variant"] for row in history}
    best = baseline.best
    parent = Variant(base, best["params"])
    last_failure = None
    adaptive = plan["diagnostics"]["mode"] == "adaptive"
    for index in range(plan["requested_rounds"]):
        if executor.log.step + (1 if adaptive else 3) + plan["reserved"] > plan["max_trials"]:
            break
        directory = executor.log.out / f"proposal-{index}"
        directory.mkdir(exist_ok=True)
        proposal = None
        try:
            proposal, profile, context = diagnostics.diagnose(
                executor, parent, best, history, baseline.calibration, manifest, plan,
                hints, index, directory)
            if proposal.get("stop") or proposal.get("action") == "stop":
                last_failure = None
                if adaptive:
                    history.append({"proposal": proposal, "stopped": True})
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
            item = {"proposal": proposal, "result": trial, "comparison": comparison}
            if adaptive:
                item["forecast"] = forecast.compare(best, trial, proposal, context)
                write(directory / "forecast.json", item["forecast"])
            history.append(item)
            if "score" in trial and trial["score"] > best["score"]:
                parent, best = child, trial
        except (ValueError, SyntaxError, KeyError, IndexError, TypeError, OSError) as exc:
            last_failure = str(exc)
            history.append({"rejected": last_failure, "proposal": proposal})
            write(directory / "rejection.json", history[-1])
    if last_failure and not any("result" in item for item in history):
        raise RuntimeError(f"Agent did not complete an experiment: {last_failure}")
    return parent, best, history
