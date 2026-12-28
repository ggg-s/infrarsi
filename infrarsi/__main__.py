import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile

from . import agent, traces, experience, audit
from .adapters import Target, read_task
from .controller import Loop
from .execution import state
from .journal import write


def main():
    parser = argparse.ArgumentParser(prog="infrarsi", description="Run local InfraRSI experiments")
    parser.add_argument("action", choices=["probe", "plan", "check-state", "baseline", "optimize", "analyze",
                                            "decide", "learn", "verify"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("task")
    parser.add_argument("--target", action="append", help="Select a named target, repeatable")
    parser.add_argument("--static", action="store_true", help="Inspect sources only (probe)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trace", type=Path, help="Chrome trace or rank directory for analyze")
    parser.add_argument("--agent", choices=["codex", "exchange", "offline", "openai"])
    args = parser.parse_args()
    if args.action == "verify":
        try:
            print(json.dumps(audit.verify(Path(args.task).resolve()), indent=2))
            return 0
        except Exception as exc:
            print(f"Verification failed: {exc}", file=sys.stderr)
            return 1
    if args.resume and (not args.out or args.action not in ("baseline", "optimize")):
        parser.error("Use --resume with baseline or optimize and --out")
    if args.action == "learn":
        if not Path(args.task).is_dir() or not args.out or args.out.exists():
            parser.error("Provide a run directory and a new --out experience.json")
        data = experience.collect(Path(args.task))
        write(args.out, data)
        print(len(data["entries"]), "observations")
        return 0
    if (args.action == "analyze") != bool(args.trace):
        parser.error("analyze requires --trace, which only applies to analyze")
    if args.action == "decide":
        if not args.out or args.out.exists():
            parser.error("Provide a new --out response.json")
        with tempfile.TemporaryDirectory() as tmp:
            reply = agent.codex({}, Path(tmp), json.loads(Path(args.task).read_text()))
        write(args.out, reply)
        return 0
    if args.static and args.action != "probe":
        parser.error("--static only applies to probe")
    task = read_task(args.task)
    if args.agent and args.agent != task.get("agent", {}).get("mode"):
        old = task.get("agent", {})
        task["agent"] = {"mode": args.agent, "rounds": old.get("rounds", 2),
                         "source_experiment": old.get("source_experiment", False)}
    out = (args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    failures = 0
    for name in args.target or task["targets"]:
        if Path(name).name != name or name in ("", ".."):
            parser.error("Invalid target name")
        dest = out / name
        try:
            target = Target(task, name)
            if args.action == "probe":
                print(json.dumps(target.inspect(not args.static), indent=2))
            elif args.action == "plan":
                print(json.dumps(Loop(task, target, dest).validate(True), indent=2))
            elif args.action == "check-state":
                Loop(task, target, dest).validate(False)
                report = state.validate(target, task, dest)
                print(name, json.dumps(report["scheduler_state"]))
            elif args.action == "analyze":
                dest.mkdir(parents=True)
                analysis = traces.analyze(args.trace, target.packages, target.sites)
                write(dest / "analysis.json", analysis)
                print(name, dest / "analysis.json", analysis["device_ms"], "device ms")
            else:
                print(f"{name} → {dest}", flush=True)
                result = Loop(task, target, dest).run(args.action == "optimize", args.resume)
                for row in result.get("forecasts", []):
                    low, high = row["expected_gain"]
                    gain = row["observed_dev_gain"]
                    actual = f"{gain:+.2%}" if gain is not None else "not comparable"
                    print(f"Trial {row['candidate_trial']} {row['action']} expected "
                          f"{low:+.2%} to {high:+.2%}, measured on dev {actual}")
                if result.get("stop_reason"):
                    print("Agent stopped:", result["stop_reason"])
                print("Selected configuration:", result.get("selected_params"))
                if "verdict" in result:
                    print("Holdout:", result["verdict"]["chosen"])
                    verdict = result["verdict"]
                    if verdict.get("statistics"):
                        stats = verdict["statistics"]
                        print(f"{stats['pairs']} pairs, median gain {stats['median']:+.2%}, "
                              f"one-sided lower bound {stats['lower_bound']:+.2%} "
                              f"({stats['coverage']:.2%} coverage), sign p={stats['sign_p']:.5g}")
                    if verdict["reasons"]:
                        print("Holdout decision:", ", ".join(verdict["reasons"]))
                if "selected_params" not in result:
                    failures += 1
        except Exception as exc:
            failures += 1
            print(f"{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            if dest.is_dir() and not isinstance(exc, FileExistsError):
                write(dest / "failure.json", {"error": str(exc)})
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
