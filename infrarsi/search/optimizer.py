"""Select development candidates without access to holdout scores."""
import sys

from ..analysis import forecast
from ..execution.variant import Variant
from ..journal import write
from . import diagnostics, repairs


def search(executor, base, baseline, manifest, plan, hints):
    task = executor.workload.task
    history = list(baseline.history)
    seen = {row["variant"] for row in history}
    best = baseline.best
    parent = Variant(base, best["params"])
    last_failure = None
    adaptive = plan["diagnostics"]["mode"] == "adaptive"
    for index in range(plan["requested_rounds"]):
        if executor.log.spent + (1 if adaptive else 3) + plan["reserved"] > plan["max_trials"]:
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
            child, item = repairs.run(executor, base, parent, proposal, profile, context,
                                      directory, index, seen, plan)
            last_failure = None
            if item.get("stopped"):
                history.append(item)
                break
            trial, proposal = item["result"], item["proposal"]
            if adaptive:
                item["forecast"] = forecast.compare(best, trial, proposal, context)
                write(directory / "forecast.json", item["forecast"])
            history.append(item)
            improved = "score" in trial and trial["score"] > best["score"]
            if improved and context.get("decision_policy") and best["score"][0]:
                improved = item["forecast"]["observed_dev_gain"] > context["screening_reference"]
            if improved:
                parent, best = child, trial
        except (ValueError, SyntaxError, KeyError, IndexError, TypeError, OSError) as exc:
            last_failure = str(exc)
            history.append({"rejected": last_failure, "proposal": proposal})
            write(directory / "rejection.json", history[-1])
        finally:
            if task["agent"]["mode"] == "exchange" and sys.exc_info()[0] is None:
                write(directory / "done.json", {"complete": True})
    if last_failure and not any("result" in item for item in history):
        raise RuntimeError(f"Agent did not complete an experiment: {last_failure}")
    return parent, best, history
