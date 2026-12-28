"""Own a single measurement from budget reservation to durable completion."""
import time

from .. import benchmark, runner
from ..benchmark import reliability
from ..correctness import gate, generation, logits, policy, Violation
from ..journal import digest, write
from .profiling import measure_profile
from .variant import Variant


class TrialExecutor:
    def __init__(self, target, workload, log, max_trials):
        self.target = target
        self.workload = workload
        self.log = log
        self.max_trials = max_trials

    def run(self, variant: Variant, label, split="dev", profile=False, rate=None, probe=None, capture=()):
        descriptor = [label, variant.params, split, profile, digest(variant.patch), rate, probe,
                      capture, sorted(variant.actions)]
        physical, cached = self.log.reserve(descriptor, self.max_trials)
        if cached:
            if "score" in cached:
                cached["score"] = tuple(cached["score"])
            return cached
        directory = self.log.out / f"{physical:03d}-{label}"
        directory.mkdir()
        start = time.monotonic()
        result = {"trial": physical, "label": label, "params": variant.params,
                  "split": split, "variant": variant.identity}
        try:
            if capture:
                from ..correctness.capture import collect

                result.update(collect(self, variant, capture, directory, rate))
            elif profile:
                result["probe"] = probe
                result["profile_rate"] = self.workload.rates[0] if rate is None else rate
                result.update(measure_profile(self.target, variant, self.workload, directory,
                                              split, result["profile_rate"], probe))
            else:
                self._measure(variant, directory, label, split, result)
        except Violation as exc:
            result["verification"] = {"passed": False, "failure": exc.failure}
            result["error"] = str(exc)
        except (ValueError, RuntimeError, OSError, SyntaxError) as exc:
            result["error"] = str(exc)
        if "verification" in result:
            write(directory / "verification.json", result["verification"])
        result["device_seconds"] = (time.monotonic() - start) * max(len(self.target.devices), 1)
        write(directory / "result.json", result)
        self.log.commit(result)
        print(f"{directory.name} {result.get('error', result.get('score', 'ok'))}", flush=True)
        return result

    def _measure(self, variant, directory, label, split, result):
        workload = self.workload
        model_metrics = None
        if label != "precheck" and workload.task.get("checks", {}).get("model"):
            model_metrics = logits.verify(self, variant, directory, label, policy.settings(workload.task))
        with runner.serve(self.target, variant.root, variant.params, directory,
                          workload.deadline) as port:
            workload.warmup(port, directory)
            if label == "precheck":
                workload.check_reference(port)
                result["reproducible"] = True
                return
            n = workload.task.get("statistics", {}).get("windows", 1)
            windows = [[] for _ in workload.rates]
            for w in range(n):
                for index, rate in enumerate(workload.rates):
                    observed = benchmark.measure(port, workload.task, split, rate, workload.deadline)
                    write(directory / reliability.filename(index, w), observed)
                    count = len(workload.task[split]) * workload.task.get("repeat", 1)
                    generation.check_rows(observed["rows"], "generation", count)
                    windows[index].append(benchmark.summarize(observed, workload.task))
            reports = [reliability.aggregate(rows) for rows in windows]
            if n > 1:
                result["windows"] = windows
            if label == "control":
                workload.check_reference(port)
            result["verification"] = gate.validate(self, port, variant, split, label)
        if model_metrics is not None:
            result["verification"]["checks"].append("full_logits")
            result["verification"]["logits"] = model_metrics
        result["reports"] = reports
        result["score"] = benchmark.score(reports, workload.task.get("objective", "goodput_rps"))
