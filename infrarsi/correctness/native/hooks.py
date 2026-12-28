"""Executed inside disposable serving processes. Persist counts, never request IDs."""
from functools import wraps
import json
import os
from pathlib import Path

from . import ascend, release, sglang, vllm


def observe(kind):
    def decorate(method):
        @wraps(method)
        def inspect(owner, *args, **kwargs):
            directory = Path(os.environ["INFRARSI_EVENTS"]) / "states"
            if not directory.is_dir():
                return method(owner, *args, **kwargs)
            value = args[0] if args else None
            post = None
            if kind == "vllm_free":
                post = release.vllm(owner, kwargs.get("request", value))
            elif kind == "sglang_free":
                post = release.sglang(owner, kwargs.get("req", value))
            if kind == "vllm" or post:
                output = method(owner, *args, **kwargs)
            try:
                if post:
                    row = post()
                elif kind == "vllm":
                    row = vllm.validate(owner, output)
                elif kind == "sglang":
                    row = sglang.validate(owner, kwargs.get("batch", value))
                elif kind == "ascend_worker":
                    row = ascend.worker(kwargs.get("scheduler_output", value))
                else:
                    row = ascend.attention(kwargs.get("forward_batch", value))
            except Exception as exc:
                row = {"failure": str(exc)[:160] if isinstance(exc, ValueError)
                       else type(exc).__name__}
            with (directory / f"{os.getpid()}.jsonl").open("a") as stream:
                stream.write(json.dumps({"kind": kind, **row}) + "\n")
            if kind == "vllm" or post:
                return output
            return method(owner, *args, **kwargs)
        return inspect
    return decorate
