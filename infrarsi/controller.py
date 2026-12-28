"""Budgeted inner loop. Benchmarks, profiles and holdout trials use separate processes."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time

from . import agent, benchmark, runner, traces, evaluation, experience, journal
from .journal import digest, write


class Loop:
    def __init__(self, task, target, out):
        self.task = deepcopy(task)
        self.target = target
        self.out = out
        self.objective = task.get("objective", "goodput_rps")
        self.rates = task.get("rates", [0])
        self.count = 0
        self.seen = set()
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
        self.plan = evaluation.plan(self, optimize)
        self.memory = experience.snapshot(self.task)
        return self.plan

    def capture_reference(self, base, optimize):
        """Freeze greedy outputs from the original configuration before any search."""
        splits = ("dev", "holdout") if optimize else ("dev",)
        missing = [row for key in splits for row in self.task[key] if "expected" not in row]
        if not missing:
            return
        directory = self.out / "reference"
        if directory.exists():
            directory.rename(self.out / f"aborted-reference-{time.time_ns()}")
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

    def check_reference(self, port):
        for rate in self.rates:
            control = benchmark.measure(port, self.task, "holdout", rate, self.deadline)
            if not all(r.get("correct") for r in control["rows"]):
                raise ValueError("Original engine failed holdout reproducibility")

    def trial(self, root, params, label, split="dev", profile=False, rate=None):
        self.count += 1
        variant = self.variants[root]
        physical, cached = self.log.reserve([label, params, split, profile, variant, rate], self.max_trials)
        if cached:
            if "score" in cached:
                cached["score"] = tuple(cached["score"])
            return cached
        directory = self.out / f"{physical:03d}-{label}"
        directory.mkdir()
        start = time.monotonic()
        result = {"trial": physical, "label": label, "params": params, "split": split,
                  "variant": digest([params, variant])}
        if profile:
            result["profile_rate"] = self.rates[0] if rate is None else rate
        try:
            if profile and not self.target.cpu and self.target.options.get("native_profile", True):
                output = directory / "traces"
                with runner.serve(self.target, root, params, directory, self.deadline,
                                  traces=output) as port:
                    self.warmup(port, directory)
                    with runner.capture(self.target, port, output, self.deadline):
                        measured = benchmark.measure(port, self.task, split, result["profile_rate"], self.deadline)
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
                        measured = benchmark.measure(port, self.task, split, result["profile_rate"], self.deadline)
                        write(directory / "diagnostic.json", measured)
                if not all(r.get("correct") for r in measured["rows"]):
                    raise ValueError("Invalid diagnostic output")
                result["profile"] = runner.profile_summary(events)
                if not result["profile"]:
                    raise ValueError("No configured source site was executed")
            elif label == "precheck":
                # Match the final verifier's request history exactly. A control that first
                # scored development traffic can see a different cache and batch layout.
                with runner.serve(self.target, root, params, directory, self.deadline) as port:
                    self.warmup(port, directory)
                    self.check_reference(port)
                result["reproducible"] = True
            else:
                reports = []
                with runner.serve(self.target, root, params, directory, self.deadline) as port:
                    self.warmup(port, directory)
                    for index, rate in enumerate(self.rates):
                        observed = benchmark.measure(port, self.task, split, rate, self.deadline)
                        write(directory / f"requests-{index}.json", observed)
                        reports.append(benchmark.summarize(observed, self.task))
                    if label == "control":
                        # Check reproducibility before proposing anything. The agent never
                        # receives holdout samples or per-request control observations.
                        self.check_reference(port)
                result["reports"] = reports
                result["score"] = benchmark.score(reports, self.objective)
        except (ValueError, RuntimeError, OSError, SyntaxError) as exc:
            result["error"] = str(exc)
        result["device_seconds"] = (time.monotonic() - start) * max(len(self.target.devices), 1)
        write(directory / "result.json", result)
        self.log.commit(result)
        print(f"{directory.name} {result.get('error', result.get('score', 'ok'))}", flush=True)
        return result

    def tune(self, base, optimize):
        winner = None
        if self.plan["holdout_precheck"]:
            precheck = self.trial(base, self.target.base, "precheck", split="holdout")
            if not precheck.get("reproducible"):
                write(self.out / "calibration.json", {"valid": False, "failed_trials": [precheck["trial"]]})
                raise RuntimeError("Original engine failed fresh-process holdout precheck")
        for i, params in enumerate(self.target.configurations()):
            if i >= self.plan["configurations"]:
                break
            self.seen.add(digest([params, self.variants[base]]))
            if i == 0 and optimize:
                controls = [self.trial(base, params, "control") for _ in range(self.plan["controls"])]
                self.calibration = evaluation.calibration(controls, self.objective)
                write(self.out / "calibration.json", self.calibration)
                if not self.calibration["valid"]:
                    raise RuntimeError("Unreliable original engine. See calibration.json and control trials")
                trial = sorted(controls, key=lambda c: c["score"])[len(controls) // 2]
            else:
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
            windows = sorted(best["reports"], key=lambda r: r["rate"])
            rate = next((r["rate"] for r in windows if not r["passed"]), windows[-1]["rate"])
            profile = self.trial(parent, best["params"], "observe", profile=True, rate=rate)
            if profile.get("error"):
                self.history.append(profile)
                last_failure = profile["error"]
                break
            evidence = {"engine": self.target.engine, "backend": self.target.backend,
                        "control": self.calibration, "prior_experiments": self.hints,
                        "diagnosis": evaluation.diagnosis(best, profile, self.task),
                        "profile_rate": rate,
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
            directory.mkdir(exist_ok=True)
            write(directory / "evidence.json", evidence)
            proposal = None
            try:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Experiment budget exhausted")
                bounded = dict(settings, timeout_s=min(remaining, settings.get("timeout_s", 240)))
                key = f"proposal-{index}"
                saved = self.log.get(key)
                if saved is None:
                    try:
                        saved = {"proposal": agent.propose(bounded, parent, evidence, directory)}
                    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                        saved = {"error": str(exc)}
                    self.log.put(key, saved)
                if "error" in saved:
                    raise ValueError(saved["error"])
                proposal = saved["proposal"]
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
                    self.variants[child] = digest(patch)
                    (directory / "engine.patch").write_text(patch)
                else:
                    raise ValueError("Expected a single config, scheduler or kernel intervention")
                variant = digest([params, self.variants[child]])
                if variant in self.seen:
                    raise ValueError("Duplicate parameter and patch combination")
                self.seen.add(variant)
                if edits:
                    script = self.task.get("checks", {}).get(action)
                    if script:
                        check_key = f"check-{index}"
                        validated = self.log.get(check_key)
                        if validated is None:
                            try:
                                runner.check_candidate(self.target, child, script, directory, self.deadline)
                                validated = {"passed": True}
                            except (ValueError, OSError) as exc:
                                validated = {"passed": False, "error": str(exc)}
                            self.log.put(check_key, validated)
                        write(directory / "check.json", validated)
                        if not validated["passed"]:
                            raise ValueError(validated["error"])
                    check = self.trial(child, params, "hit-check", profile=True, rate=rate)
                    if check.get("error") or not edits.issubset(agent.eligible(
                            {**check, "engine": self.target.engine})[action]):
                        raise ValueError(check.get("error") or "Edited function not reached")
                    comparison = traces.compare(profile, check, edits)
                    write(directory / "comparison.json", comparison)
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
        threshold = self.task.get("min_gain", .03)
        if not patch and tuned["params"] == best["params"]:
            # No challenger survived development. Check the fallback alone.
            pairs = [{"reference": self.trial(base, tuned["params"], "reference", split="holdout")}
                     for _ in range(self.holdout_pairs)]
            return evaluation.verdict(pairs, False, threshold)
        clean = self.work / "clean"
        shutil.copytree(base, clean)
        if patch:
            subprocess.run(["git", "apply", "--no-index", "-"], cwd=clean,
                           env={**os.environ, "GIT_CEILING_DIRECTORIES": str(self.work)},
                           input=patch, text=True, check=True)
            if agent.diff(base, clean, self.changed_sites) != patch:
                raise RuntimeError("Patch reconstruction mismatch")
        self.variants[clean] = digest(patch)
        pairs = []
        for index in range(self.holdout_pairs):
            order = [("reference", base, tuned), ("challenger", clean, best)]
            pair = {}
            for label, root, candidate in (order if index % 2 == 0 else reversed(order)):
                pair[label] = self.trial(root, candidate["params"], label, split="holdout")
            pairs.append(pair)
        return evaluation.verdict(pairs, True, threshold)

    def run(self, optimize, resume=False):
        self.validate(optimize)
        if resume and not self.out.is_dir():
            raise ValueError("Specify an existing experiment with --out")
        self.out.mkdir(parents=True, exist_ok=resume)
        with runner.lease(self.target, self.out), tempfile.TemporaryDirectory(dir=self.out) as tmp:
            self.work = Path(tmp)
            self.manifest = self.target.inspect()
            fingerprint = journal.identity(self.target, self.manifest, self.task, optimize, self.memory)
            seconds = self.budget.get("device_hours", 24) * 3600 / max(1, len(self.target.devices))
            with journal.session(self.out, fingerprint, seconds, resume) as log:
                self.log = log
                self.deadline = time.monotonic() + log.deadline - time.time()
                final = log.get("final")
                if final:
                    write(self.out / "report.json", final)
                    return final
                if not resume:
                    write(self.out / "plan.json", self.plan)
                    write(self.out / "manifest.json", self.manifest)
                base = self.work / "base"
                self.variants = {base: digest("")}
                runner.snapshot(self.target, base)
                self.target.check_runtime([base] * len(self.target.packages))
                frozen = log.get("task")
                if frozen:
                    self.task = frozen
                else:
                    self.capture_reference(base, optimize)
                    log.put("task", self.task)
                write(self.out / "task.json", self.task)
                scope = experience.scope(self.manifest, self.task)
                self.hints = experience.retrieve(self.memory, scope)
                tuned = self.tune(base, optimize)
                summary = {"objective": self.objective, "baseline": self.history[0], "tuned": tuned,
                           "identity": fingerprint, "plan": self.plan}
                if optimize:
                    selected, best = self.search(base, tuned)
                    summary["calibration"] = self.calibration
                    summary["best_dev"] = best
                    summary["verdict"] = self.verify(base, tuned, selected, best)
                    summary["experience"] = experience.record(
                        scope, self.history, summary["verdict"], best["trial"], fingerprint)
                    if summary["verdict"]["accepted"] and (self.out / "candidate.patch").stat().st_size:
                        shutil.copyfile(self.out / "candidate.patch", self.out / "accepted.patch")
                summary["trials"] = log.attempts
                if (not optimize and tuned["score"][0]) or (optimize and summary["verdict"]["chosen"]):
                    chosen = best if optimize and summary["verdict"]["accepted"] else tuned
                    summary["selected_params"] = chosen["params"]
                    self.export(chosen["params"], (self.out / "accepted.patch").exists())
                log.put("final", summary)
                write(self.out / "report.json", summary)
                return summary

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
