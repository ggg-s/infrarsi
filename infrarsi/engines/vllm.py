"""vLLM OpenAI server and the vllm-ascend platform plugin."""
import json

gauges = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting",
          "vllm:kv_cache_usage_perc": "kv_usage", "vllm:gpu_cache_usage_perc": "kv_usage"}
metrics_options = {}
flags = {"enforce-eager"}
# A single declared choice avoids contradictory CLI flags. These are vLLM
# compilation modes, not arbitrary JSON from the coding agent.
execution_modes = {
    "eager": {"enforce-eager": True},
    "auto": {},
    "decode-graph-only": {"compilation-config": '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}'},
    "full-graph-only": {"compilation-config": '{"mode":"NONE","cudagraph_mode":"FULL"}'},
    "compile-only": {"compilation-config": '{"mode":"VLLM_COMPILE","cudagraph_mode":"NONE"}'},
}
parameters = flags | {"max-num-seqs", "max-num-batched-tokens", "long-prefill-token-threshold",
                      "execution-mode"}
scheduler = "vllm/v1/core/sched/scheduler.py:Scheduler.schedule"
backends = ("cuda", "ascend")


def addon(backend, options):
    return "vllm_ascend" if backend == "ascend" else None


def launch(model, backend, count):
    return ["-m", "vllm.entrypoints.openai.api_server", "--model", model,
            "--tensor-parallel-size", str(count)]


def profile(directory, options):
    detailed = options.get("probe") != "timeline"
    config = {"profiler": "torch", "torch_profiler_dir": str(directory),
              "torch_profiler_with_stack": detailed, "torch_profiler_record_shapes": detailed}
    return ["--profiler-config", json.dumps(config)], {}
