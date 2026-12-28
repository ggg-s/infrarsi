"""Export bounded, code-free evidence from completed experiments."""
import json
from pathlib import Path

from .journal import digest


MECHANISMS = {
    "recurrent_attention": ("recurrent", "gated_delta", "gdn_", "mamba"),
    "matrix_multiplication": ("gemm", "linear.py", "matmul", "marlin"),
    "kv_cache": ("kv_cache", "radix_cache", "block_pool"),
    "attention": ("attention", "attn"),
    "prefill_budget": ("prefill", "batched-tokens"),
    "request_concurrency": ("num-seqs", "running-requests"),
    "scheduling": ("schedul", "/sched/"),
}


def mechanism(proposal):
    sites = [e["site"] for e in proposal.get("edits", [])]
    text = " ".join(sites + list(proposal.get("params", {}))).lower()
    return next((key for key, tags in MECHANISMS.items() if any(tag in text for tag in tags)),
                "other")


def scope(manifest, task):
    arch = manifest.get("architecture", {})
    return {"engine": manifest["engine"], "backend": manifest["backend"],
            "device": manifest["runtime"].get("devices", ["cpu"])[0],
            "model_type": arch.get("model_type", "unknown"),
            "attention": "hybrid" if len(set(arch.get("layer_types") or [])) > 1 else "other",
            "head_dim": arch.get("head_dim"), "dtype": arch.get("dtype", arch.get("torch_dtype")),
            "tp": len(manifest["devices"]), "slo": task["slo"],
            "objective": task.get("objective", "goodput_rps"),
            "concurrency": task.get("concurrency", 8)}


def collect(root):
    entries = {}
    for path in sorted(root.rglob("report.json")):
        report = json.loads(path.read_text())
        if "experience" not in report:
            continue
        for entry in report["experience"]:
            entries[digest(entry)] = entry
    return {"version": 1, "entries": list(entries.values())}


def record(scope_info, history, verdict, winner, run_id):
    rows = []
    for item in history:
        if "result" not in item:
            continue
        result = item["result"]
        action = item["proposal"].get("action", "scheduler")
        effect = [e["mean_duration_change"] for e in item["comparison"] if e["kind"] == "device"]
        selected = result["trial"] == winner
        outcome = ("invalid" if "error" in result else "not_selected" if not selected else
                   "validated_sequence" if verdict["accepted"] else "unconfirmed")
        rows.append({"scope": scope_info, "action": action, "outcome": outcome,
                     "mechanism": mechanism(item["proposal"]),
                     "device_mean_changes": effect[:4],
                     "variant": result["variant"],
                     "source": run_id[:16], "trial": result["trial"],
                     "local_speedup_observed": any(delta < 0 for delta in effect)})
    return rows


def snapshot(task):
    if "experience_file" not in task:
        return []
    data = json.loads((Path(task["root"]) / task["experience_file"]).read_text())
    if data.get("version") != 1 or not isinstance(data.get("entries"), list):
        raise ValueError("Expected an InfraRSI experience snapshot v1")
    return data["entries"]


def retrieve(entries, current):
    hints = []
    for row in entries:
        previous = row["scope"]
        if previous["objective"] != current["objective"]:
            continue
        if (previous["model_type"] != current["model_type"] and
                not previous["attention"] == current["attention"] == "hybrid"):
            continue
        same = previous == current
        if not same and current["model_type"] == "unknown":
            continue
        if row["action"] not in ("config", "scheduler", "kernel"):
            continue
        if row["outcome"] not in ("invalid", "not_selected", "validated_sequence", "unconfirmed"):
            continue
        hints.append({"action": row["action"], "outcome": row["outcome"],
                      "mechanism": row.get("mechanism") if row.get("mechanism") in MECHANISMS else "other",
                      "context": "matching" if same else "transfer_probe_only",
                      "local_speedup_observed": bool(row["local_speedup_observed"])})
    return sorted(hints, key=lambda h: h["context"])[:8]
