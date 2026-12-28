import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from infrarsi import agent, relay, runner, traces
from infrarsi.adapters import Target, read_task
from infrarsi.controller import Loop


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.packages = {}
        for pkg in ("vllm", "vllm_ascend", "sglang", "sgl_kernel_npu"):
            path = self.root / pkg
            path.mkdir()
            (path / "ops.py").write_text("def launch(x):\n    return x\n\n"
                                         "@triton.jit\ndef fused(x):\n    return x\n")
            self.packages[pkg] = path

    def test_kineto_multirank_and_jit(self):
        host = dict(pid=1, tid=2, ph="X", ts=10, dur=3)
        frame = dict(host, cat="python_function", name="vllm/ops.py(1): launch")
        runtime = dict(host, cat="cuda_runtime", name="cudaLaunchKernel",
                       ts=11, args={"correlation": 3})
        kernel = dict(host, cat="kernel", name="fused", ts=50, dur=400,
                      args={"correlation": 3})
        # Reused IDs in another rank must not inherit this launch.
        outer = dict(frame, ts=9, dur=6, name="vllm/ops.py(5): fused")
        expired = dict(outer, ts=9.4, dur=.5)
        for i, rows in enumerate([[kernel, runtime, outer, expired, frame],
                                  [dict(kernel, name="unrelated")]]):
            with gzip.open(self.root / f"rank{i}.pt.trace.json.gz", "wt") as out:
                json.dump({"traceEvents": rows}, out)
        analysis = traces.analyze(self.root, {"vllm": self.packages["vllm"]})
        self.assertEqual(analysis["mapped_device_fraction"], .5)
        self.assertEqual(analysis["device_ms"], .8)
        first, second = analysis["kernels"]
        self.assertEqual(first["launch_site"], "vllm/ops.py:launch")
        self.assertEqual(first["jit_site"], "vllm/ops.py:fused")
        self.assertEqual(first["caller_chain"], ["vllm/ops.py:fused", "vllm/ops.py:launch"])
        self.assertIsNone(second["launch_site"])
        self.assertEqual(agent.eligible(dict(analysis, engine="vllm"))["kernel"],
                         ["vllm/ops.py:fused", "vllm/ops.py:launch"])
        changed = {"kernels": [dict(first, device_ms=.6, calls=2)]}
        comparison = traces.compare(analysis, changed, {"vllm/ops.py:launch"})
        self.assertAlmostEqual(comparison[0]["mean_duration_change"], -.25)

    def test_npu_flows_and_plugin_paths(self):
        for pkg in ("vllm_ascend", "sgl_kernel_npu", "sglang"):
            with self.subTest(pkg=pkg):
                flow = dict(name="torch_to_npu", cat="async_npu", id=41)
                rows = [
                    dict(ph="X", pid=4, tid=5, ts="7.0", dur=4, name="aten::op",
                         args={"Call stack": f'File "/pkg/{pkg}/ops.py", line 2, in launch',
                               "Input Dims": [[4, 2560]]}),
                    dict(flow, ph="s", pid=4, tid=5, ts="7.0"),
                    dict(flow, ph="f", pid=2, tid=7, ts="29.0"),
                    dict(ph="X", pid=2, tid=7, ts="29.0", dur="20", name="MatMul")]
                path = self.root / "trace_view.json"
                path.write_text(json.dumps(rows))
                hit = traces.analyze(path, self.packages)["kernels"][0]
                self.assertEqual(hit["link"], "flow")
                self.assertEqual(hit["op_shapes"], [("aten::op", "[[4, 2560]]")])
                self.assertEqual(hit["launch_site"], pkg + "/ops.py:launch")

    def test_source_drift_and_truncated_file(self):
        index = traces.Sources(self.packages)
        for frame in ("sglang/ops.py(9): launch", "sglang/ops.py(2): other",
                      "vllm/../sglang/ops.py(1): launch"):
            self.assertIsNone(index.resolve(frame))
        path = self.root / "broken.json"
        path.write_text('{"traceEvents":[{"ph":')
        with self.assertRaises(ValueError):
            traces.analyze(path, self.packages)

    def test_four_profiler_commands(self):
        task = read_task(EXAMPLES / "engines.json")
        for name in task["targets"]:
            target = Target(task, name)
            argv, body = runner.profile_options(target, self.root)
            if target.engine == "vllm":
                self.assertEqual(argv[0], "--profiler-config")
                self.assertEqual(json.loads(argv[1])["torch_profiler_dir"], str(self.root))
            else:
                self.assertEqual(body["activities"], ["CPU", "GPU"])
                self.assertTrue(body["with_stack"])
        qwen = Target(read_task(EXAMPLES / "qwen35-4b.json"), "vllm-cuda")
        self.assertEqual(qwen.env([])["TRITON_CACHE_AUTOTUNING"], "1")


class DecisionTests(unittest.TestCase):
    def test_reference_disagreement_fails_closed(self):
        task = read_task(EXAMPLES / "cpu.json")
        del task["dev"][0]["expected"]
        task["reference_mode"] = "concurrent"
        rows = [{"index": i, "output": str(i), "tokens": 2} for i in (0, 2)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "serve"), patch(
                "infrarsi.benchmark.measure", return_value={"rows": rows}):
            loop = Loop(task, Target(task, "cpu"), Path(tmp))
            with self.assertRaisesRegex(ValueError, "Inconsistent concurrent reference"):
                loop.capture_reference(Path(tmp), False)

    def test_exchange_relay(self):
        proposal = {"action": "stop", "stop": "no evidence"}
        with patch.object(relay.subprocess, "run") as run, patch.object(
                relay, "codex", return_value=proposal) as decide:
            run.return_value.stdout = '{"engine":"sglang"}'
            self.assertEqual(relay.relay("worker", "/tmp/proposal 0"), proposal)
            self.assertEqual(decide.call_args.args[2], {"engine": "sglang"})
            self.assertEqual(json.loads(run.call_args.kwargs["input"]), proposal)
            self.assertIn("BatchMode=yes", run.call_args.args[0])
        with self.assertRaises(ValueError):
            relay.relay("-bad", "/tmp/p")

    def test_denied_config(self):
        for value in (False, -1, 2, "1"):
            with self.assertRaises(ValueError):
                agent.configure({"params": {"x": value}, "hypothesis": "x", "prediction": "y"},
                                {"x": 3}, {"x": [0, 1]})

    def test_config_only_is_exported(self):
        task = read_task(EXAMPLES / "cpu.json")
        task["budget_per_target"]["config_trials"] = 1
        task["agent"] = {"mode": "codex", "rounds": 1}
        task["holdout_pairs"] = 2
        task["warmup_rounds"] = 1
        task["reference_mode"] = "concurrent"
        for row in task["dev"] + task["holdout"]:
            del row["expected"]
        decision = dict(action="config", params={"flush-ms": 0},
                        hypothesis="Remove artificial wait", prediction="Improved goodput")
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent, "codex", return_value=decision):
            out = Path(tmp) / "experiment"
            result = Loop(task, Target(task, "cpu"), out).run(True)
            self.assertTrue(result["verdict"]["accepted"])
            self.assertEqual({p.parent for p in out.glob("*/warmup-0.json")},
                             {p.parent for p in out.glob("*/result.json")})
            self.assertTrue((out / "001-precheck/result.json").is_file())
            self.assertIn("--flush-ms 0", (out / "launch.sh").read_text())
            self.assertFalse((out / "accepted.patch").exists())
