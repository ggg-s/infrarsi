"""vLLM OpenAI server and the vllm-ascend platform plugin."""
import json

parameters = {"max-num-seqs", "max-num-batched-tokens", "long-prefill-token-threshold"}
scheduler = "vllm/v1/core/sched/scheduler.py:Scheduler.schedule"
backends = ("cuda", "ascend")


def addon(backend, options):
    return "vllm_ascend" if backend == "ascend" else None


def launch(model, backend, count):
    return ["-m", "vllm.entrypoints.openai.api_server", "--model", model,
            "--tensor-parallel-size", str(count)]


def profile(directory, options):
    config = {"profiler": "torch", "torch_profiler_dir": str(directory),
              "torch_profiler_with_stack": True, "torch_profiler_record_shapes": True}
    return ["--profiler-config", json.dumps(config)], {}
