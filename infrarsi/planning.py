"""Static experiment constraints and trial allocation. No live server or agent."""
import math

from . import benchmark
from .benchmark import reliability
from .analysis.probes import policy
from .correctness.policy import settings


def plan(task, target, optimize):
    correctness = settings(task)
    budget = task.get("budget_per_target", {})
    max_trials = budget.get("max_trials", 60)
    holdout_pairs = task.get("holdout_pairs", 3)
    reserved = holdout_pairs * 2 if optimize else 0
    objective = task.get("objective", "goodput_rps")
    rates = task.get("rates", [0])
    if objective not in ("goodput_rps", "p99_ttft_ms"):
        raise ValueError("Unsupported objective")
    if not rates or min(rates) < 0 or (len(rates) > 1 and
            (0 in rates or objective == "p99_ttft_ms")):
        raise ValueError("Use one rate for TTFT or closed-loop tests")
    if task.get("repeat", 1) < 1 or task.get("concurrency", 8) < 1:
        raise ValueError("Invalid repeat/concurrency")
    if task.get("reference_mode", "serial") not in ("serial", "concurrent"):
        raise ValueError("reference_mode must be serial or concurrent")
    warmups = task.get("warmup_rounds", 0)
    if type(warmups) is not int or warmups < 0:
        raise ValueError("warmup_rounds must be a nonnegative integer")
    benchmark.samples(task, "dev")
    for limits in [task["slo"], *task.get("class_slo", {}).values()]:
        merged = {**task["slo"], **limits}
        if (not 0 < merged["attainment"] <= 1 or merged["ttft_ms"] <= 0
                or merged["tpot_ms"] <= 0 or not 0 <= merged.get("error_rate_max", 0) < 1):
            raise ValueError("Invalid SLO")
    if optimize:
        dev = {r["prompt"] for r in task["dev"]}
        if any(r["prompt"] in dev for r in benchmark.samples(task, "holdout")):
            raise ValueError("Holdout prompts must be disjoint")
        mode = task["agent"]["mode"]
        if task["agent"].get("source_experiment") and (mode == "offline" or
                task.get("diagnostics", {}).get("mode", "fixed" if target.cpu else "adaptive") != "adaptive"
                or task.get("diagnostics", {}).get("max_probes", 2) == 0):
            raise ValueError("Source experiments need an adaptive agent with a probe budget")
        if mode not in ("offline", "openai", "codex", "exchange") or (
                mode == "offline" and not target.cpu):
            raise ValueError("Use codex, exchange or openai for real engines")
        if task["agent"].get("rounds", 2) < 1:
            raise ValueError("Positive number of Agent rounds required")
        if holdout_pairs < 2 or max_trials < reserved + 4:
            raise ValueError("Need at least two holdout pairs plus four development trials")
    if budget.get("config_trials", 8) < 1 or budget.get("device_hours", 24) <= 0:
        raise ValueError("Invalid budget")
    if task.get("min_gain", .03) < 0:
        raise ValueError("Invalid min_gain")

    controls = task.get("aa_repeats", 2) if optimize else 0
    precheck = int(optimize and task.get("reference_mode") == "concurrent")
    rounds = task["agent"].get("rounds", 2) if optimize else 0
    limit = budget.get("config_trials", 8)
    for n in (controls, rounds, holdout_pairs, max_trials, limit,
              task.get("repeat", 1), task.get("concurrency", 8)):
        if type(n) is not int or n < 0:
            raise ValueError("Counts and budgets must be nonnegative integers")
    if optimize and controls < 2:
        raise ValueError("At least two independent control runs are required")
    checks = task.get("checks", {})
    for action, filename in checks.items():
        if action not in ("scheduler", "kernel", "model") or not (target.root / filename).is_file():
            raise ValueError(f"Expected a local Python check for {action}")
    if optimize and task["agent"]["mode"] == "openai":
        if not task["agent"].get("model") or not task["agent"].get("url"):
            raise ValueError("OpenAI-compatible agent requires url and model")
    for key, value in (("timeout", task.get("timeout_s", 60)),
                       ("device_hours", budget.get("device_hours", 24)),
                       ("agent timeout", task.get("agent", {}).get("timeout_s", 240))):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {key}")
    space = math.prod(len(set([target.base[k], *values]))
                      for k, values in target.search.items())
    # A/A observations double as the original configuration's development runs.
    extra = max(0, controls - 1) + precheck
    diagnostics = policy(task, target) if optimize else None
    cap = diagnostics["max_probes"] if optimize else 0
    cost = 2 + cap + int(not target.cpu and correctness["kernel_mode"] == "replay")
    intervention = 3 if cap else int(optimize)
    minimum = extra + 1 + intervention + reserved
    if max_trials < minimum:
        raise ValueError(f"Need at least {minimum} trials including A/A and holdout")
    configs = min(limit, space, max_trials - minimum + 1)
    code_rounds = (max_trials - extra - configs - reserved) // cost if cap else 0
    return {"target": target.name, "controls": controls, "holdout_precheck": precheck,
            "correctness": correctness,
            "statistics": reliability.settings(task, optimize),
            "grid_size": space, "diagnostics": diagnostics,
            "configurations": configs, "requested_rounds": rounds, "reserved": reserved,
            "budgeted_code_rounds": min(rounds, code_rounds),
            "max_trials": max_trials, "device_hours": budget.get("device_hours", 24)}
