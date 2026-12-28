"""Run extra traffic outside timed windows. The scorer only sees passed trials."""
from . import generation, policy, scores, Violation


def validate(executor, port, variant, split, label):
    workload = executor.workload
    cfg = policy.settings(workload.task)
    checks = policy.strategy(variant.actions, executor.target.cpu, cfg)
    result = {"checks": checks, "actions": sorted(variant.actions), "passed": False}
    if "kernel" in variant.actions and not variant.tensor_checked:
        raise Violation("tensor", "missing kernel validation")
    if "cancel_and_recover" in checks:
        generation.cancel(port, workload, split)
    result["serial_requests"] = generation.replay(port, workload, split)
    if "interleaved" in checks:
        result["mixed_requests"] = generation.replay(port, workload, split, interleaved=True)
    if "logprobs" in checks:
        original = (label in ("control", "precheck") or
                    (label == "config" and variant.params == executor.target.base and not variant.patch))
        result.update(scores.verify(port, workload, split, cfg, executor.log, original))
        if label == "control":
            try:
                scores.verify(port, workload, "holdout", cfg, executor.log, True)
            except Violation as exc:
                raise Violation("control", "sealed distribution is not reproducible") from exc
    result["passed"] = True
    return result
