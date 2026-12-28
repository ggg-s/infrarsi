"""Evidence-based edit scope and bounded source snippets."""
from ..patches import locate


def source_context(root, site, limit=24000):
    _, lines, func = locate(root, site)
    body = "".join(lines[func.lineno - 1:func.end_lineno])
    if len(body) <= limit:
        return body
    return body[:limit // 2] + "\n# ... omitted ...\n" + body[-limit // 2:]


def eligible(evidence):
    scheduler = [r["site"] for r in evidence["profile"]
                 if "schedul" in r["site"] or "/sched/" in r["site"] or
                 evidence["engine"] == "cpu_engine"]
    kernel = []
    for k in evidence.get("kernels", []):
        kernel.extend(k[field] for field in ("jit_site", "launch_site") if k.get(field))
        if (k.get("launch_site") or "").endswith(".__torch_function__"):
            kernel.extend(k.get("caller_chain", [])[-2:-1])
    return {"scheduler": list(dict.fromkeys(scheduler))[:6],
            "kernel": list(dict.fromkeys(kernel))[:10]}
