"""Build the agent view exclusively from development evidence."""
from .. import evaluation


def profile_rate(best):
    windows = sorted(best["reports"], key=lambda report: report["rate"])
    return next((row["rate"] for row in windows if not row["passed"]), windows[-1]["rate"])


def build(task, target, manifest, best, profile, history, calibration, hints):
    trace_fields = ("opportunities", "kernels", "device_windows", "device_ms",
                     "mapped_device_fraction", "unmatched_frames", "semantics")
    return {
        "source_experiment": bool(task["agent"].get("source_experiment", False)),
        "execution_modes": ({name: target.modes[name] for name in
                             [target.base["execution-mode"], *target.search["execution-mode"]]}
                            if "execution-mode" in target.search else {}),
        "engine": target.engine,
        "backend": target.backend,
        "model": target.model,
        "hardware": manifest["runtime"],
        "architecture": manifest.get("architecture", {}),
        "objective": task.get("objective", "goodput_rps"),
        "slo": task["slo"],
        "class_slo": task.get("class_slo", {}),
        "load": {"rates": task.get("rates", [0]), "concurrency": task.get("concurrency", 8),
                 "repeat": task.get("repeat", 1), "warmup_rounds": task.get("warmup_rounds", 0)},
        "workload": [{"class": item.get("class", "default"),
                      "prompt_chars": len(item["prompt"]), "tokens": item["tokens"]}
                     for item in task["dev"][:32]],
        "control": calibration,
        "prior_experiments": hints,
        "parent": best,
        "history": history[-6:],
        "search_space": {k: list(dict.fromkeys([target.base[k], *vs]))
                         for k, vs in target.search.items()},
        "diagnosis": evaluation.diagnosis(best, profile, task),
        "profile_rate": profile["profile_rate"],
        "profile": profile["profile"],
        **{k: profile[k] for k in trace_fields if k in profile},
    }
