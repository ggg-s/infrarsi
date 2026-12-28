import json
from pathlib import Path
import unittest
from unittest.mock import patch

from infrarsi import evaluation, relay, runner
from infrarsi.adapters import Target, read_task
from infrarsi.analysis import forecast, probes
from infrarsi.analysis.opportunities import model_context, opportunities
from infrarsi.execution.metrics import parse, sample_metrics
from infrarsi.traces.windows import activity

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class AnalysisTests(unittest.TestCase):
    def test_device_windows_merge_streams_but_keep_pids_separate(self):
        def event(pid, tid, ts, dur):
            return ("op", dur, None, None, ((pid, tid), ts))

        first, second = activity([event(1, 0, 10, 100), event(1, 1, 80, 50),
                                  event(1, 2, 200, 10), event(2, 1, 80, 120)])
        self.assertEqual(first["covered_ms"], .13)
        self.assertEqual(first["uncovered_fraction"], .35)
        self.assertEqual(first["largest_gap_ms"], .07)
        self.assertEqual(second["uncovered_fraction"], 0)

    def test_matrix_and_optional_native_capture(self):
        task = read_task(EXAMPLES / "engines.json")
        for name in task["targets"]:
            target = Target(task, name)
            with self.subTest(name=name):
                self.assertEqual(set(probes.available(target)),
                                 {"runtime", "scheduler", "timeline", "operators"})
                for probe in ("operators", "timeline"):
                    args, body = runner.profile_options(target, EXAMPLES, probe)
                    if target.engine == "vllm":
                        cfg = json.loads(args[1])
                        flags = cfg["torch_profiler_record_shapes"], cfg["torch_profiler_with_stack"]
                    else:
                        flags = body["record_shapes"], body["with_stack"]
                        self.assertEqual(body["activities"], ["CPU", "GPU"])
                    self.assertEqual(flags, (probe == "operators",) * 2)
                target.options["native_profile"] = False
                self.assertEqual(set(probes.available(target)), {"runtime", "scheduler"})

    def test_metrics_ignore_labels_and_invalid_samples(self):
        task = read_task(EXAMPLES / "engines.json")
        raw = """# HELP test
vllm:num_requests_waiting{model_name="secret name",engine="0"} 2
vllm:num_requests_waiting{engine="1"} 4
vllm:num_requests_running 5
vllm:kv_cache_usage_perc NaN
sglang:num_queue_reqs{dp="0"} 8
sglang:token_usage 0.7
other:counter 999"""
        for name, expected in [("vllm-ascend", {"waiting": 4, "running": 5}),
                               ("sglang-ascend", {"waiting": 8, "token_usage": .7})]:
            target = Target(task, name)
            values = parse(raw, target.adapter.gauges)
            self.assertEqual(values, expected)
            with patch("infrarsi.execution.metrics.scrape", return_value=values):
                with sample_metrics(1234, target.adapter.gauges) as sample:
                    pass
                self.assertEqual(sample["peaks"], expected)

    def test_slo_and_hybrid_accounting(self):
        report = {"rate": 5, "p99_ttft_ms": 20, "p99_tpot_ms": 5,
                  "classes": {"short": {"passed": False, "count": 10, "limit_misses": {"ttft_ms": 3}}}}
        task = {"slo": {"ttft_ms": 30, "tpot_ms": 10}, "class_slo": {"short": {"ttft_ms": 15}}}
        result = evaluation.diagnosis({"reports": [report]}, {}, task)
        symptom, = result["windows"][0]["symptoms"]
        self.assertEqual((symptom["signal"], symptom["limit_ms"]), ("queue_or_prefill", 15))
        architecture = {"layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
                        "head_dim": 256, "num_key_value_heads": 4, "dtype": "bfloat16"}
        model = model_context(architecture, [0, 1], {})
        self.assertEqual(model["full_attention_kv_bytes_per_token"], 32768)
        self.assertNotIn("full_attention_kv_bytes_per_token",
                         model_context(dict(architecture, kv_lora_rank=128), [0], {}))
        costs = opportunities({"device_ms": 152.56347, "kernels": [{"device_ms": 3.25746}]})
        self.assertAlmostEqual(costs[0]["work_saved_if_10pct_shorter"], .0021352)

    def test_forecast_sign_and_feasibility(self):
        context = {"objective": "p99_ttft_ms", "screening_reference": .1}
        parent = {"score": (True, -100), "trial": 1}
        candidate = {"score": (True, -90), "trial": 4}
        proposal = {"expected_gain": [.08, .12], "action": "scheduler", "confidence": "low",
                    "bottleneck": "queueing", "basis": "measured queue peaks"}
        result = forecast.compare(parent, candidate, proposal, context)
        self.assertTrue(result["within_range"])
        candidate["score"] = (False, .9)
        self.assertIsNone(forecast.compare(parent, candidate, proposal, context)["observed_dev_gain"])

    def test_invalid_observations_cannot_authorize_edits(self):
        proposal = dict(action="kernel", bottleneck="attention", basis="op share",
                        hypothesis="underfilled tile", prediction="lower time", alternatives="none",
                        confidence="low", evidence=["parent", "p1"], source_probe="p1",
                        expected_gain=[0, .1])
        with self.assertRaisesRegex(ValueError, "successful"):
            forecast.validate(proposal, [{"id": "p1", "error": "missing"}], "goodput_rps")
        with self.assertRaisesRegex(ValueError, "ordered"):
            forecast.validate(dict(proposal, expected_gain=[.5, .1]), [{"id": "p1"}], "goodput_rps")
        with self.assertRaises(ValueError):
            probes.validate_request({"probe": "runtime", "rate": 0},
                                    [{"probe": "runtime", "rates": [5]}])

    def test_relay_follows_each_probe(self):
        with patch.object(relay, "exchange_once", side_effect=[
                {"action": "probe"}, {"action": "probe"}, {"action": "stop"}]) as send:
            self.assertEqual(relay.relay("worker", "/job")["action"], "stop")
        self.assertEqual([call.args[1] for call in send.call_args_list],
                         ["/job", "/job/decision-1", "/job/decision-2"])
