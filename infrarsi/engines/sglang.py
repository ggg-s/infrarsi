"""SGLang SRT and optional Ascend extension."""
gauges = {"sglang:num_running_reqs": "running", "sglang:num_queue_reqs": "waiting",
          "sglang:token_usage": "token_usage", "sglang:cache_hit_rate": "cache_hit_rate"}
metrics_options = {"enable-metrics": True}
flags = {"disable-decode-cuda-graph", "disable-prefill-cuda-graph", "disable-cuda-graph"}
parameters = flags | {"max-running-requests", "chunked-prefill-size", "max-prefill-tokens"}
scheduler = "sglang/srt/managers/scheduler.py:Scheduler._get_new_batch_prefill_raw"
backends = ("cuda", "ascend")


def addon(backend, options):
    return "sgl_kernel_npu" if backend == "ascend" and options.get("addon") else None


def launch(model, backend, count):
    device = "npu" if backend == "ascend" else "cuda"
    return ["-m", "sglang.launch_server", "--model-path", model,
            "--tp-size", str(count), "--device", device]


def profile(directory, options):
    detailed = options.get("probe") != "timeline"
    # SRT maps GPU to ProfilerActivity.NPU under its Ascend backend.
    return [], {"output_dir": str(directory), "with_stack": detailed, "record_shapes": detailed,
                "activities": options.get("profile_activities", ["CPU", "GPU"])}
