"""Validation strategy follows the cumulative change, including inherited edits."""
import math


def settings(task):
    cfg = {"repairs": 0 if task.get("agent", {}).get("mode") == "offline" else 1,
           "logprob_atol": .05, "top_k": 5, "min_overlap": .8,
           "atol": 1e-3, "rtol": 1e-3, "max_kl": 1e-4, "kernel_mode": "replay", "samples": 2}
    options = task.get("correctness", {})
    if not isinstance(options, dict) or options.keys() - cfg.keys():
        raise ValueError("Unknown correctness settings")
    cfg.update(options)
    for key, lo, hi in (("repairs", 0, 3), ("top_k", 1, 20), ("samples", 1, 8)):
        if type(cfg[key]) is not int or not lo <= cfg[key] <= hi:
            raise ValueError(f"Invalid correctness.{key}")
    for key in ("atol", "rtol", "max_kl", "logprob_atol", "min_overlap"):
        value = cfg[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid correctness.{key}")
    if not 0 < cfg["min_overlap"] <= 1:
        raise ValueError("Invalid correctness.min_overlap")
    if cfg["kernel_mode"] not in ("replay", "script") or (
            cfg["kernel_mode"] == "script" and not task.get("checks", {}).get("kernel")):
        raise ValueError("kernel_mode requires replay or script with checks.kernel")
    return cfg


def strategy(actions, cpu, cfg):
    checks = ["generation", "reordered"]
    if not cpu:
        checks.extend(["token_ids", "logprobs"])
    if "scheduler" in actions:
        checks.extend(["cancel_and_recover", "interleaved"])
    if "kernel" in actions:
        checks.append("tensor_" + cfg["kernel_mode"])
    return checks
