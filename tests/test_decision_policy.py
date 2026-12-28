import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from infrarsi import experience, patches, traces
from infrarsi.execution.variant import Variant
from infrarsi.adapters import Target, read_task
from infrarsi.analysis import decision
from infrarsi.traces.windows import activity


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Analysis(unittest.TestCase):
    def test_vllm_compilation_variants(self):
        task = read_task(EXAMPLES / "qwen35-4b-stable.json")
        target = Target(task, "vllm-cuda")
        self.assertIn("--enforce-eager", target.command(target.base, 3000))
        for key in ["auto", "decode-graph-only", "full-graph-only", "compile-only"]:
            proposal = {"hypothesis": "h", "prediction": "p", "params": {"execution-mode": key}}
            params = patches.configure(proposal, target.base, target.search)
            cmd = target.command(params, 3000)
            self.assertNotIn("--execution-mode", cmd)
            self.assertNotIn("--enforce-eager", cmd)
            if key == "auto":
                self.assertNotIn("--compilation-config", cmd)
                continue
            option = json.loads(cmd[cmd.index("--compilation-config") + 1])
            self.assertEqual(option["mode"] == "NONE", key != "compile-only")
            self.assertEqual(option["cudagraph_mode"] == "NONE", key == "compile-only")
        target.base["enforce-eager"] = False
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            Target(task, target.name)

    def test_transfer_only_dev_failure(self):
        task = read_task(EXAMPLES / "qwen35-4b-stable.json")
        manifest = dict(engine="vllm", backend="cuda", runtime={"devices": ["gpu"]}, devices=[0])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, value in (("task", task), ("manifest", manifest),
                                ("report", {"identity": "a"*64, "experience": []})):
                (directory / f"{name}.json").write_text(json.dumps(value))
            params = {"enforce-eager": False}
            variant = Variant(directory, params)
            for trial, split in enumerate(("dev", "holdout")):
                folder = directory / f"{trial}-candidate"
                folder.mkdir()
                failure = {"stage": "logprobs", "token": 0, "reason": "sensitive"}
                item = dict(split=split, params=params, variant=variant.identity, trial=trial,
                            verification={"failure": failure})
                (folder / "result.json").write_text(json.dumps(item))
            entries = experience.collect(directory)["entries"]
            self.assertEqual(len(entries), 1)
            self.assertNotIn("sensitive", json.dumps(entries))
            hint, = experience.retrieve(entries, experience.scope(manifest, task))
            self.assertEqual(hint["failed_mode"], "auto")
            self.assertTrue(hint["first_token"])

    def test_only_linked_gaps_are_classified(self):
        def event(t, d, stream):
            return ("k", d, None, None, ((0, stream), t))

        events = [event(0, 100, 1), event(50, 80, 2), event(190, 10, 1),
                  event(220, 10, 2), event(250, 10, 2), event(300, 10, 2)]
        submissions = {events[i][-1]: v for i, v in [(2, 150), (3, 190), (5, 301)]}
        row, = activity(events, submissions)
        self.assertEqual(row["gaps"], 4)
        self.assertEqual(row["before_submit_ms"], .02)
        self.assertEqual(row["after_submit_ms"], .06)
        self.assertEqual(row["unknown_gap_ms"], .06)
        self.assertEqual(row["covered_ms"], .17)

    def test_ascend_flow_and_cuda_launch(self):
        for mode in ("cuda", "ascend"):
            first = dict(pid=0, tid=2, ts=0, ph="X", dur=50, name="first", cat="kernel")
            second = dict(first, ts=100, name="next")
            if mode == "ascend":
                start = dict(ts=75, pid=1, tid=3, ph="s", name="async_npu", id=4)
                events = [first, start, dict(start, ts=100, pid=0, tid=2, ph="f"), second]
            else:
                first["args"] = {"correlation": 1}
                second["args"] = {"correlation": 2}
                events = [first, dict(second, pid=1, tid=3, ts=75, cat="cuda_runtime"), second]
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "trace.json"
                path.write_text(json.dumps(events))
                obs = traces.analyze(path, {})
            obs.update(probe="timeline", profile_rate=0, id="p1")
            data = decision.attribute({"reports": []}, {}, [obs])
            row = data["signals"][0]["timelines"][0]
            self.assertAlmostEqual(row["gap_before_submit_fraction"], 1/6)
            self.assertAlmostEqual(row["gap_after_submit_fraction"], 1/6)

    def test_cost_noise_and_evidence(self):
        policy = decision.build({}, SimpleNamespace(cpu=False), {"reports": []},
                                {"processes": {"mad": 1, "median": 10}}, [], 2, {"config"})
        self.assertTrue(policy["costs"]["scheduler"]["affordable"])
        self.assertFalse(policy["costs"]["kernel"]["affordable"])
        context = {"decision_policy": policy, "parent": {"score": (True, 10)}}
        proposal = {"action": "config", "expected_gain": [.01, .08], "evidence": ["parent"]}
        with self.assertRaisesRegex(ValueError, "cite"):
            decision.screen(proposal, context)
        proposal["evidence"].append("p1")
        with self.assertRaisesRegex(ValueError, "noise"):
            decision.screen(proposal, context)
        proposal["expected_gain"][1] = .2
        decision.screen(proposal, context)
        with self.assertRaisesRegex(ValueError, "budget"):
            decision.screen(dict(proposal, action="kernel"), context)
        decision.screen({"action": "stop"}, context)

    def test_flag_types_and_cli(self):
        task = read_task(EXAMPLES / "engines.json")
        for name, opt in task["targets"].items():
            flag = "enforce-eager" if opt["engine"] == "vllm" else "disable-decode-cuda-graph"
            opt["parameters"][flag] = True
            opt["search"][flag] = [False]
            target = Target(task, name)
            proposal = {"hypothesis": "h", "prediction": "p", "params": {flag: False}}
            result = patches.configure(proposal, target.base, target.search)
            self.assertIn("--" + flag, target.command(target.base, 9000))
            self.assertNotIn("--" + flag, target.command(result, 9000))
            proposal["params"][flag] = 0
            with self.assertRaises(ValueError):
                patches.configure(proposal, target.base, target.search)
            opt["search"][flag] = [1]
            with self.assertRaises(ValueError):
                Target(task, name)
