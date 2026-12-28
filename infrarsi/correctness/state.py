"""Versioned scheduler boundaries for engine and optional Ascend plugins."""
import json
from pathlib import Path
import shutil

from ..patches import locate
from . import Violation


SITES = {
    "vllm_free": "vllm/v1/core/kv_cache_manager.py:KVCacheManager.free",
    "sglang_free": "sglang/srt/mem_cache/memory_pool.py:ReqToTokenPool.free",
    "vllm": "vllm/v1/core/sched/scheduler.py:Scheduler.schedule",
    "sglang": "sglang/srt/managers/scheduler.py:Scheduler.run_batch",
    "ascend_worker": "vllm_ascend/worker/worker.py:NPUWorker.execute_model",
    "ascend_attention": ("sglang/srt/hardware_backend/npu/attention/ascend_backend.py:"
                         "AscendAttnBackend.init_forward_metadata")
}


def boundaries(target):
    if target.engine not in ("vllm", "sglang"):
        return []
    kinds = [target.engine, target.engine + '_free']
    if target.backend == "ascend":
        kinds.append("ascend_worker" if target.engine == "vllm" else "ascend_attention")
    return kinds


def install(root, target):
    kinds = boundaries(target)
    if kinds:
        shutil.copytree(Path(__file__).with_name("native"), root / "_infrarsi_state",
                        ignore=shutil.ignore_patterns("__pycache__"))
    for kind in kinds:
        site = target.options.get("state_sites", {}).get(kind, SITES[kind])
        if site.split("/")[0] not in target.packages:
            raise ValueError("Scheduler boundary must be in a configured package")
        path, lines, func = locate(root, site)
        start = min(d.lineno for d in [func, *func.decorator_list]) - 1
        decorator = f"@__import__('_infrarsi_state.hooks', fromlist=['observe']).observe({kind!r})"
        lines.insert(start, " " * func.col_offset + decorator + "\n")
        code = "".join(lines)
        compile(code, str(path), "exec")
        path.write_text(code)
    return kinds


def summarize(events, kinds):
    report = {k: {"calls": 0, "active": 0, "peaks": {}} for k in kinds}
    for file in (events / "states").glob("*.jsonl"):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            kind = row.pop("kind")
            if "failure" in row:
                raise Violation("scheduler_state", row["failure"], boundary=kind)
            item = report[kind]
            item["calls"] += 1
            item["active"] += int(row["scheduled"] > 0)
            for key, value in row.items():
                item["peaks"][key] = max(value, item["peaks"].get(key, 0))
    for kind, item in report.items():
        if not item["active"]:
            raise Violation("scheduler_state", "missing live scheduler evidence", boundary=kind)
    return report
