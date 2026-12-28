"""SGLang SRT and optional Ascend extension."""
parameters = {"max-running-requests", "chunked-prefill-size", "max-prefill-tokens"}
scheduler = "sglang/srt/managers/scheduler.py:Scheduler._get_new_batch_prefill_raw"
backends = ("cuda", "ascend")


def addon(backend, options):
    return "sgl_kernel_npu" if backend == "ascend" and options.get("addon") else None


def launch(model, backend, count):
    device = "npu" if backend == "ascend" else "cuda"
    return ["-m", "sglang.launch_server", "--model-path", model,
            "--tp-size", str(count), "--device", device]


def profile(directory, options):
    # SRT maps GPU to ProfilerActivity.NPU under its Ascend backend.
    return [], {"output_dir": str(directory), "with_stack": True, "record_shapes": True,
                "activities": options.get("profile_activities", ["CPU", "GPU"])}
