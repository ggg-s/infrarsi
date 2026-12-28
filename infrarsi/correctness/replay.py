"""Invoke candidate code separately from the reference reader and comparator."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from ..journal import write
from . import Violation


def run_sample(target, root, sample, site, cfg, deadline, log):
    worker = Path(__file__).with_name("worker.py").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp)
        shutil.copyfile(sample / "inputs.pt", inputs / "inputs.pt")
        output = inputs / "actual.pt"
        for mode in ("replay", "compare"):
            replay = mode == "replay"
            env = target.env([root]) if replay else os.environ.copy()
            if not replay:
                env.pop("PYTHONPATH", None)
                env.pop("INFRARSI_AGENT_KEY", None)
            command = [target.python, "-B", str(worker), mode, str(inputs if replay else sample),
                       site, target.backend, str(output), str(cfg["atol"]), str(cfg["rtol"])]
            timeout = min(target.options.get("check_timeout_s", 120), deadline - time.monotonic())
            if timeout <= 0:
                raise Violation("tensor", "deadline exceeded")
            try:
                proc = subprocess.run(command, cwd=root if replay else tmp, env=env,
                                      stdout=log if replay else subprocess.PIPE, stderr=log,
                                      text=True, timeout=timeout, check=True)
            except (OSError, subprocess.SubprocessError) as exc:
                raise Violation("tensor", f"{mode} process failed", site=site) from exc
        try:
            result = json.loads(proc.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            raise Violation("tensor", "missing comparison result") from exc
        if result.pop("passed", False) is not True:
            raise Violation("tensor", result.pop("reason", "failed comparison"), site=site, **result)
        return result


def verify(executor, original, child, directory, index, rate, cfg):
    key = f"tensor-{index}"
    capture = executor.run(original, "capture", capture=child.kernel_sites, rate=rate)
    if "error" in capture or not capture.get("captures"):
        raise Violation("capture", "no verified original tensors")
    location = executor.log.out / f"{capture['trial']:03d}-capture" / "tensors"
    saved = executor.log.get(key)
    if saved is None:
        saved = {"passed": False, "capture_trial": capture["trial"], "samples": [],
                 "variant": child.identity}
        try:
            with (directory / "tensor.log").open("w") as log:
                for case in capture["captures"]:
                    metrics = run_sample(executor.target, child.root, location / case["sample"],
                                         case["site"], cfg, executor.workload.deadline, log)
                    saved["samples"].append({**case, **metrics})
            saved["passed"] = True
        except Violation as exc:
            saved["failure"] = exc.failure
        executor.log.put(key, saved)
    write(directory / "tensor.json", saved)
    if saved["variant"] != child.identity or saved["capture_trial"] != capture["trial"]:
        raise Violation("tensor", "replay identity mismatch")
    if not saved["passed"]:
        raise Violation(**saved["failure"])
