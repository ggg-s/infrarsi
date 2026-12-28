"""Measure reproducibility controls and select the strongest grid configuration."""
from dataclasses import dataclass

from .. import evaluation
from ..execution.variant import Variant
from ..journal import write


@dataclass
class Baseline:
    best: dict
    history: list
    calibration: dict


def tune(executor, base, plan):
    target = executor.target
    history = []
    calibration = {}
    winner = None
    if plan["holdout_precheck"]:
        precheck = executor.run(Variant(base, target.base), "precheck", split="holdout")
        if not precheck.get("reproducible"):
            write(executor.log.out / "calibration.json",
                  {"valid": False, "failed_trials": [precheck["trial"]]})
            raise RuntimeError("Original engine failed fresh-process holdout precheck")
    for i, params in enumerate(target.configurations()):
        if i >= plan["configurations"]:
            break
        variant = Variant(base, params)
        if i == 0 and plan["controls"]:
            controls = [executor.run(variant, "control") for _ in range(plan["controls"])]
            objective = executor.workload.task.get("objective", "goodput_rps")
            calibration = evaluation.calibration(controls, objective)
            write(executor.log.out / "calibration.json", calibration)
            if not calibration["valid"]:
                raise RuntimeError("Unreliable original engine. See calibration.json and control trials")
            trial = sorted(controls, key=lambda row: row["score"])[len(controls) // 2]
        else:
            trial = executor.run(variant, "config")
        history.append(trial)
        if "score" in trial and (not winner or trial["score"] > winner["score"]):
            winner = trial
    if winner is None:
        raise RuntimeError("No valid configuration. Inspect trial results.")
    return Baseline(winner, history, calibration)
