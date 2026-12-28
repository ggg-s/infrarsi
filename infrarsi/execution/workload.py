"""Freeze the quality reference and reproduce the requested warmup sequence."""
import time

from .. import benchmark, runner
from ..correctness import Violation
from ..journal import write


class Workload:
    def __init__(self, task, deadline):
        self.task = task
        self.deadline = deadline
        self.rates = task.get("rates", [0])

    def capture_reference(self, target, base, out, optimize):
        """Freeze greedy outputs from the original configuration before any search."""
        splits = ("dev", "holdout") if optimize else ("dev",)
        missing = [row for key in splits for row in self.task[key] if "expected" not in row]
        if not missing:
            return
        directory = out / "reference"
        if directory.exists():
            directory.rename(out / f"aborted-reference-{time.time_ns()}")
        directory.mkdir()
        with runner.serve(target, base, target.base, directory, self.deadline) as port:
            if self.task.get("reference_mode") == "concurrent":
                for split in splits:
                    rows = self.task[split]
                    if all("expected" in row for row in rows):
                        continue
                    observed = benchmark.measure(port, self.task, split, self.rates[0], self.deadline)
                    frozen = {}
                    for reply in observed["rows"]:
                        index = reply["index"] % len(rows)
                        if "error" in reply or reply.get("correct") is False:
                            raise ValueError(f"Invalid reference response at {split}[{index}]")
                        if "expected" in rows[index]:
                            continue
                        value = (reply["output"], reply["tokens"])
                        if frozen.setdefault(index, value) != value:
                            raise ValueError(f"Inconsistent concurrent reference at {split}[{index}]")
                    for index, (output, tokens) in frozen.items():
                        row = rows[index]
                        row["max_tokens"] = row["tokens"]
                        row["tokens"], row["expected"] = tokens, output
                return
            for row in missing:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Budget expired while freezing outputs")
                reply = benchmark.complete(port, self.task["model"], row,
                                           min(remaining, self.task.get("timeout_s", 60)))
                if "error" in reply:
                    raise RuntimeError(f"Reference generation failed: {reply['error']}")
                row["max_tokens"] = row["tokens"]
                row["expected"] = reply["output"]
                row["tokens"] = reply["tokens"]

    def warmup(self, port, directory):
        # Never use the hidden workload for priming or candidate selection.
        warm = benchmark.complete(port, self.task["model"], self.task["dev"][0],
                                  min(self.task.get("timeout_s", 60),
                                      max(.001, self.deadline - time.monotonic())))
        if not warm.get("correct"):
            raise Violation("warmup", "request failed" if "error" in warm else "output mismatch",
                            request=0, **warm.get("mismatch", {}))
        for index in range(self.task.get("warmup_rounds", 0)):
            observed = benchmark.measure(port, self.task, "dev", self.rates[0], self.deadline)
            write(directory / f"warmup-{index}.json", observed)
            if not all(row.get("correct") for row in observed["rows"]):
                raise Violation("warmup", "concurrent output mismatch or failed request")

    def check_reference(self, port):
        for rate in self.rates:
            control = benchmark.measure(port, self.task, "holdout", rate, self.deadline)
            if not all(r.get("correct") for r in control["rows"]):
                raise ValueError("Original engine failed holdout reproducibility")
