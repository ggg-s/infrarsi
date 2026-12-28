"""Temporary Python instrumentation, used only for host diagnostics."""
import ast
import json
from pathlib import Path
import shutil

from ..patches import locate


def instrument(root, target):
    shutil.copyfile(Path(__file__).with_name("probe_hook.py"), root / "_infrarsi_probe.py")
    for site in target.sites:
        path, lines, node = locate(root, site)
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and len(node.body) > 1:
            first = node.body[1]
        start = first.lineno - 1
        indent = " " * first.col_offset
        args = ", state=locals()"
        if target.cpu:
            names = [arg.arg for arg in node.args.args]
            args = ", (" + ", ".join(names) + ",)"
        hook = f"{indent}with __import__('_infrarsi_probe').span({site!r}{args}):\n"
        body = ["    " + s for s in lines[start:node.end_lineno]]
        lines[start:node.end_lineno] = [hook, *body]
        text = "".join(lines)
        compile(text, str(path), "exec")
        path.write_text(text)


def profile_summary(directory):
    groups = {}
    for path in directory.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            group = groups.setdefault(event["site"], {"site": event["site"], "calls": 0,
                                      "host_ms": 0, "inputs": set(), "processes": set(),
                                      "peak_counts": {}})
            for metric, count in event.get("counts", {}).items():
                peaks = group["peak_counts"]
                peaks[metric] = max(peaks.get(metric, 0), count)
            group["calls"] += 1
            group["host_ms"] += event["host_ns"] / 1e6
            group["processes"].add(event["pid"])
            if "input" in event:
                group["inputs"].add(event["input"])
    for group in groups.values():
        group["distinct"] = len(group.pop("inputs"))
        group["processes"] = sorted(group["processes"])
    return list(groups.values())
