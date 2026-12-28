"""Optional full-vocabulary check. The task supplies a deterministic logits producer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import Violation


def compare(left, right, max_kl):
    import torch

    if not all(isinstance(x, torch.Tensor) and x.is_floating_point() for x in (left, right)):
        raise ValueError("expected floating-point logits")
    if left.shape != right.shape or left.dtype != right.dtype or left.ndim < 2 or not left.numel():
        raise ValueError("logits shape or dtype mismatch")
    if not (torch.isfinite(left).all() and torch.isfinite(right).all()):
        raise ValueError("non-finite logits")
    flipped = (left.argmax(-1) != right.argmax(-1)).sum().item()
    a, b = left.double().log_softmax(-1), right.double().log_softmax(-1)
    divergence = (a.exp() * (a - b)).sum(-1)
    if not torch.isfinite(divergence).all():
        raise ValueError("invalid divergence")
    peak = max(0., divergence.max().item())
    return {"passed": not flipped and peak <= max_kl, "top1_flips": flipped, "max_kl": peak}


def verify(executor, variant, directory, label, cfg):
    from .. import runner

    workload, target = executor.workload, executor.target
    script = workload.task["checks"]["model"]
    output = directory / "logits.pt"
    reference = executor.log.get("model-logits")
    if reference is None and (label not in ("control", "config") or variant.patch or
                              variant.params != target.base):
        raise Violation("logits", "original model reference missing")
    try:
        runner.check_candidate(target, variant.root, script, directory, workload.deadline,
                               variant.params, output)
        golden = executor.log.out / reference if reference else output
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("INFRARSI_AGENT_KEY", None)
        cmd = [target.python, "-B", "-m", "infrarsi.correctness.logits",
               str(golden), str(output), str(cfg["max_kl"])]
        result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2], env=env, check=True,
                                capture_output=True, text=True,
                                timeout=max(.001, min(target.options.get("check_timeout_s", 120),
                                                       workload.deadline - time.monotonic())))
        metrics = json.loads(result.stdout)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise Violation("logits", "failed to produce or compare model logits") from exc
    if not metrics.pop("passed"):
        raise Violation("logits", "model logits changed", **metrics)
    if reference is None:
        executor.log.put("model-logits", str(output.relative_to(executor.log.out)))
    return metrics


if __name__ == "__main__":
    import torch

    tensors = [torch.load(path, map_location="cpu", weights_only=True) for path in sys.argv[1:3]]
    print(json.dumps(compare(*tensors, float(sys.argv[3])), allow_nan=False))
