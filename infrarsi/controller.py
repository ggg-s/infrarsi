"""Budgeted inner loop. Benchmarks, profiles and holdout trials use separate processes."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import statistics
import subprocess
import tempfile
import time

from . import agent, benchmark, runner, traces


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


class Loop:
    def __init__(self, task, target, out):
        self.task = deepcopy(task)
        self.target = target
        self.out = out
        self.objective = task.get("objective", "goodput_rps")
        self.rates = task.get("rates", [0])
        self.count = 0
        self.db = None
        self.history = []
        self.changed_sites = set()
        self.budget = task.get("budget_per_target", {})
        self.max_trials = self.budget.get("max_trials", 60)
        self.holdout_pairs = task.get("holdout_pairs", 3)
        self.reserved = self.holdout_pairs * 2
        self.deadline = 0

    def validate(self, optimize):
        if self.objective not in ("goodput_rps", "p99_ttft_ms"):
            raise ValueError("Unsupported objective")
        if not self.rates or min(self.rates) < 0 or (len(self.rates) > 1 and
                (0 in self.rates or self.objective == "p99_ttft_ms")):
            raise ValueError("Use one rate for TTFT or closed-loop tests")
        if self.task.get("repeat", 1) < 1 or self.task.get("concurrency", 8) < 1:
            raise ValueError("Invalid repeat/concurrency")
        if self.task.get("reference_mode", "serial") not in ("serial", "concurrent"):
            raise ValueError("reference_mode must be serial or concurrent")
        warmups = self.task.get("warmup_rounds", 0)
        if type(warmups) is not int or warmups < 0:
            raise ValueError("warmup_rounds must be a nonnegative integer")
        benchmark.samples(self.task, "dev")
        for limits in [self.task["slo"], *self.task.get("class_slo", {}).values()]:
            merged = {**self.task["slo"], **limits}
            if (not 0 < merged["attainment"] <= 1 or merged["ttft_ms"] <= 0
                    or merged["tpot_ms"] <= 0 or not 0 <= merged.get("error_rate_max", 0) < 1):
                raise ValueError("Invalid SLO")
        if optimize:
            dev = {r["prompt"] for r in self.task["dev"]}
            if any(r["prompt"] in dev for r in benchmark.samples(self.task, "holdout")):
                raise ValueError("Holdout prompts must be disjoint")
            mode = self.task["agent"]["mode"]
            if mode not in ("offline", "openai", "codex", "exchange") or (
                    mode == "offline" and not self.target.cpu):
                raise ValueError("Use codex, exchange or openai for real engines")
            if self.task["agent"].get("rounds", 2) < 1:
                raise ValueError("Positive number of Agent rounds required")
            if self.holdout_pairs < 2 or self.max_trials < self.reserved + 4:
                raise ValueError("Need at least two holdout pairs plus four development trials")
        if self.budget.get("config_trials", 8) < 1 or self.budget.get("device_hours", 24) <= 0:
            raise ValueError("Invalid budget")
        if self.task.get("min_gain", .03) < 0:
            raise ValueError("Invalid min_gain")

    def capture_reference(self, base, optimize):
        """Freeze greedy outputs from the original configuration before any search."""
        splits = ("dev", "holdout") if optimize else ("dev",)
        missing = [row for key in splits for row in self.task[key] if "expected" not in row]
        if not missing:
            return
        directory = self.out / "reference"
        directory.mkdir()
        with runner.serve(self.target, base, self.target.base, directory, self.deadline) as port:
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
            raise ValueError(f"Warmup failed: {warm}")
        for index in range(self.task.get("warmup_rounds", 0)):
            observed = benchmark.measure(port, self.task, "dev", self.rates[0], self.deadline)
            write(directory / f"warmup-{index}.json", observed)
            if not all(row.get("correct") for row in observed["rows"]):
                raise ValueError("Concurrent warmup failed")

    def trial(self, root, params, label, split="dev", profile=False):
        if self.count >= self.max_trials or time.monotonic() >= self.deadline:
            raise TimeoutError("Experiment budget exhausted")
        self.count += 1
        directory = self.out / f"{self.count:03d}-{label}"
        directory.mkdir()
        start = time.monotonic()
        result = {"trial": self.count, "label": label, "params": params, "split": split}
        try:
            if profile and not self.target.cpu and self.target.options.get("native_profile", True):
                output = directory / "traces"
                with runner.serve(self.target, root, params, directory, self.deadline,
                                  traces=output) as port:
                    self.warmup(port, directory)
                    with runner.capture(self.target, port, output, self.deadline):
                        measured = benchmark.measure(port, self.task, split, self.rates[0], self.deadline)
                        write(directory / "diagnostic.json", measured)
                if not all(r.get("correct") for r in measured["rows"]):
                    raise ValueError("Invalid diagnostic output")
                analysis = traces.analyze(output, {k: root / k for k in self.target.packages},
                                          self.target.sites)
                write(directory / "analysis.json", analysis)
                if not analysis["device_ms"] and not analysis["profile"]:
                    raise ValueError("Trace contained neither device work nor engine frames")
                result.update(analysis)
            elif profile:
                events = directory / "events"
                with tempfile.TemporaryDirectory(dir=self.work) as tmp:
                    instrumented = Path(tmp) / "profile"
                    shutil.copytree(root, instrumented)
                    runner.instrument(instrumented, self.target)
                    with runner.serve(self.target, instrumented, params, directory,
                                      self.deadline, events) as port:
                        measured = benchmark.measure(port, self.task, split, self.rates[0], self.deadline)
                        write(directory / "diagnostic.json", measured)
                if not all(r.get("correct") for r in measured["rows"]):
                    raise ValueError("Invalid diagnostic output")
                result["profile"] = runner.profile_summary(events)
                if not result["profile"]:
                    raise ValueError("No configured source site was executed")
            else:
                reports = []
                with runner.serve(self.target, root, params, directory, self.deadline) as port:
                    self.warmup(port, directory)
                    for index, rate in enumerate(self.rates):
                        observed = benchmark.measure(port, self.task, split, rate, self.deadline)
                        write(directory / f"requests-{index}.json", observed)
                        reports.append(benchmark.summarize(observed, self.task))
                result["reports"] = reports
                result["score"] = benchmark.score(reports, self.objective)
        except (ValueError, RuntimeError, OSError, SyntaxError) as exc:
            result["error"] = str(exc)
        finally:
            result["device_seconds"] = (time.monotonic() - start) * max(len(self.target.devices), 1)
            write(directory / "result.json", result)
            with self.db:
                self.db.execute("INSERT INTO trials VALUES (?, ?)", (self.count, json.dumps(result)))
            print(f"{directory.name} {result.get('error', result.get('score', 'profile'))}", flush=True)
        return result

    def tune(self, base, optimize):
        winner = None
        limit = self.budget.get("config_trials", 8)
        if optimize:
            limit = min(limit, self.max_trials - self.reserved - 3)
        for params in self.target.configurations():
            if self.count >= min(limit, self.max_trials):
                break
            trial = self.trial(base, params, "config")
            self.history.append(trial)
            if "score" in trial and (not winner or trial["score"] > winner["score"]):
                winner = trial
        if winner is None:
            raise RuntimeError("No valid configuration. Inspect trial results.")
        return winner

    def search(self, base, best):
        settings = self.task["agent"]
        parent = base
        last_failure = None
        for index in range(settings.get("rounds", 2)):
            if self.count + 3 + self.reserved > self.max_trials:
                break
            profile = self.trial(parent, best["params"], "observe", profile=True)
            if profile.get("error"):
                self.history.append(profile)
                last_failure = profile["error"]
                break
            evidence = {"engine": self.target.engine, "backend": self.target.backend,
                        "load": {"rates": self.rates, "concurrency": self.task.get("concurrency", 8),
                                 "repeat": self.task.get("repeat", 1),
                                 "warmup_rounds": self.task.get("warmup_rounds", 0)},
                        "class_slo": self.task.get("class_slo", {}),
                        "search_space": {k: list(dict.fromkeys([self.target.base[k], *vs]))
                                         for k, vs in self.target.search.items()},
                        **{k: profile[k] for k in ("kernels", "device_ms", "mapped_device_fraction",
                                                 "unmatched_frames", "semantics") if k in profile},
                        "model": self.target.model, "objective": self.objective,
                        "slo": self.task["slo"], "profile": profile["profile"],
                        "parent": best, "history": self.history[-6:],
                        "hardware": self.manifest["runtime"],
                        "architecture": self.manifest.get("architecture", {}),
                        "workload": [{"class": item.get("class", "default"),
                                      "prompt_chars": len(item["prompt"]), "tokens": item["tokens"]}
                                     for item in self.task["dev"][:32]]}
            directory = self.out / f"proposal-{index}"
            directory.mkdir()
            write(directory / "evidence.json", evidence)
            proposal = None
            try:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Experiment budget exhausted")
                bounded = dict(settings, timeout_s=min(remaining, settings.get("timeout_s", 240)))
                proposal = agent.propose(bounded, parent, evidence, directory)
                write(directory / "proposal.json", proposal)
                if proposal.get("stop") or proposal.get("action") == "stop":
                    last_failure = None
                    break
                action = proposal.get("action", "scheduler")
                child, params = parent, best["params"]
                edits = set()
                comparison = []
                if action == "config":
                    params = agent.configure(proposal, params, evidence["search_space"])
                elif action in ("scheduler", "kernel") and not proposal.get("params"):
                    child = self.work / f"child-{index}"
                    shutil.copytree(parent, child)
                    agent.apply_edits(child, proposal, agent.eligible(evidence)[action],
                                      settings["mode"] == "offline")
                    edits = {e["site"] for e in proposal["edits"]}
                    patch = agent.diff(base, child, self.changed_sites | edits)
                    (directory / "engine.patch").write_text(patch)
                    check = self.trial(child, params, "hit-check", profile=True)
                    if check.get("error") or not edits.issubset(agent.eligible(
                            {**check, "engine": self.target.engine})[action]):
                        raise ValueError(check.get("error") or "Edited function not reached")
                    comparison = traces.compare(profile, check, edits)
                    write(directory / "comparison.json", comparison)
                else:
                    raise ValueError("Expected a single config, scheduler or kernel intervention")
                trial = self.trial(child, params, "candidate")
                last_failure = None
                self.history.append({"proposal": proposal, "result": trial, "comparison": comparison})
                if "score" in trial and trial["score"] > best["score"]:
                    parent, best = child, trial
                    self.changed_sites.update(edits)
            except (ValueError, SyntaxError, KeyError, IndexError, TypeError, OSError) as exc:
                last_failure = str(exc)
                self.history.append({"rejected": last_failure, "proposal": proposal})
                write(directory / "rejection.json", self.history[-1])
        if last_failure and not any("result" in item for item in self.history):
            raise RuntimeError(f"Agent did not complete an experiment: {last_failure}")
        return parent, best

    def verify(self, base, tuned, selected, best):
        patch = agent.diff(base, selected, self.changed_sites)
        (self.out / "candidate.patch").write_text(patch)
        clean = self.work / "clean"
        shutil.copytree(base, clean)
        if patch:
            subprocess.run(["git", "apply", "--no-index", "-"], cwd=clean,
                           env={**os.environ, "GIT_CEILING_DIRECTORIES": str(self.work)},
                           input=patch, text=True, check=True)
            if agent.diff(base, clean, self.changed_sites) != patch:
                raise RuntimeError("Patch reconstruction mismatch")
        deltas = []
        pairs = []
        for index in range(self.holdout_pairs):
            order = [("reference", base, tuned), ("challenger", clean, best)]
            pair = {}
            for label, root, candidate in (order if index % 2 == 0 else reversed(order)):
                pair[label] = self.trial(root, candidate["params"], label, split="holdout")
            pairs.append(pair)
            left = pair["reference"].get("score")
            right = pair["challenger"].get("score")
            if not left or not right or not right[0]:
                continue
            if left[0]:
                deltas.append((right[1] - left[1]) / max(abs(left[1]), 1e-9))
        qualified = all(p["challenger"].get("score", [False])[0] for p in pairs)
        reference_ok = all(p["reference"].get("score", [False])[0] for p in pairs)
        newly_feasible = all(p["reference"].get("score") and
                             not p["reference"]["score"][0] for p in pairs)
        threshold = self.task.get("min_gain", .03)
        robust = len(deltas) == len(pairs) and min(deltas) > threshold
        changed = patch or tuned["params"] != best["params"]
        accepted = bool(changed and qualified and (robust or newly_feasible))
        return {"pairs": pairs, "gains": deltas, "min_gain": threshold, "accepted": accepted,
                "median_gain": statistics.median(deltas) if deltas else None,
                "chosen": "candidate" if accepted else ("tuned" if reference_ok else None)}

    def run(self, optimize):
        self.validate(optimize)
        self.out.mkdir(parents=True, exist_ok=False)
        with runner.lease(self.target), tempfile.TemporaryDirectory(dir=self.out) as tmp:
            self.work = Path(tmp)
            self.manifest = self.target.inspect()
            write(self.out / "manifest.json", self.manifest)
            base = self.work / "base"
            runner.snapshot(self.target, base)
            self.target.check_runtime([base] * len(self.target.packages))
            self.db = sqlite3.connect(self.out / "history.sqlite")
            self.db.execute("CREATE TABLE trials (id INTEGER PRIMARY KEY, result TEXT)")
            try:
                seconds = self.budget.get("device_hours", 24) * 3600
                self.deadline = time.monotonic() + seconds / max(1, len(self.target.devices))
                self.capture_reference(base, optimize)
                write(self.out / "task.json", self.task)
                tuned = self.tune(base, optimize)
                summary = {"objective": self.objective, "baseline": self.history[0], "tuned": tuned}
                if optimize:
                    selected, best = self.search(base, tuned)
                    summary["best_dev"] = best
                    summary["verdict"] = self.verify(base, tuned, selected, best)
                    if summary["verdict"]["accepted"] and (self.out / "candidate.patch").stat().st_size:
                        shutil.copyfile(self.out / "candidate.patch", self.out / "accepted.patch")
                summary["trials"] = self.count
                write(self.out / "report.json", summary)
                if (not optimize and tuned["score"][0]) or (optimize and summary["verdict"]["chosen"]):
                    chosen = best if optimize and summary["verdict"]["accepted"] else tuned
                    summary["selected_params"] = chosen["params"]
                    self.export(chosen["params"], (self.out / "accepted.patch").exists())
                    write(self.out / "report.json", summary)
                return summary
            finally:
                self.db.close()

    def export(self, params, apply_patch):
        """Recreate the selected variant under a fresh directory for each launch."""
        lines = ["#!/bin/sh", "set -eu", 'work=$(mktemp -d)', 'trap \'rm -rf "$work"\' EXIT']
        for name, path in self.target.packages.items():
            lines.append(f'cp -R {shlex.quote(str(path))} "$work/{name}"')
        lines.append('find "$work" -name "*.pyc" -type f -delete')
        if apply_patch:
            patch = shlex.quote(str(self.out / "accepted.patch"))
            lines.append(f'git -C "$work" apply --no-index {patch}')
        if not self.target.cpu:
            key = "ASCEND_RT_VISIBLE_DEVICES" if self.target.backend == "ascend" else "CUDA_VISIBLE_DEVICES"
            lines.append(f'export {key}={",".join(self.target.devices)}')
        if self.target.backend == "cuda" and self.target.options.get("cache_triton_autotuning"):
            lines.append("export TRITON_CACHE_AUTOTUNING=1")
        lines += ['cd "$work"', 'export PYTHONPATH="$work${PYTHONPATH:+:$PYTHONPATH}"',
                  shlex.join(self.target.command(params, 30000))]
        script = self.out / "launch.sh"
        script.write_text("\n".join(lines) + "\n")
        script.chmod(0o700)
