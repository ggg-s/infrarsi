"""Aggregate linked events and compare profiled variants."""
from collections import Counter, defaultdict

from ..analysis.opportunities import opportunities
from .attribution import join_file
from .sources import Sources


def analyze(path, packages, sites=()):
    paths = [path] if path.is_file() else sorted(
        p for p in path.rglob("*") if p.name.endswith(("trace.json.gz", "trace.json",
                                                       "trace_view.json", "trace_view.json.gz")))
    if not paths:
        raise ValueError(f"No profiler traces under {path}")
    sources = Sources(packages)
    host = defaultdict(lambda: [0, 0.0])
    kernels = defaultdict(lambda: [0, 0.0, Counter(), Counter()])
    unmatched = Counter()
    windows = []
    for index, file in enumerate(paths):
        rows = join_file(file, sources, host, kernels, unmatched)
        windows.extend(dict(row, file_index=index) for row in rows)
    jit = sources.triton({key[0] for key in kernels})
    total = sum(v[1] for v in kernels.values())
    mapped = 0
    hot = []
    for (name, site, line, via), (calls, us, ops, chains) in sorted(
            kernels.items(), key=lambda item: -item[1][1]):
        if site or name in jit:
            mapped += us
        if len(hot) < 24:
            hot.append({"name": name[:240], "calls": calls, "device_ms": round(us / 1000, 5),
                        "link": via, "launch_site": site, "trace_line": line,
                        "caller_chain": list(chains.most_common(1)[0][0]) if chains else [],
                        "jit_site": jit.get(name), "op_shapes": [op for op, _ in ops.most_common(2)]})
    ordered = sorted(host, key=lambda s: -host[s][1])
    sched = [s for s in ordered if "schedul" in s or "/sched/" in s]
    selected = dict.fromkeys([*sites, *sched[:10], *ordered[:12]])
    rows = [{"site": s, "calls": host[s][0], "host_ms": round(host[s][1] / 1000, 5)}
            for s in selected if s in host]
    summary = {
            "files": [p.name for p in paths], "profile": rows, "kernels": hot,
            "device_windows": windows,
            "device_ms": round(total / 1000, 5),
            "mapped_device_fraction": round(mapped / total, 8) if total else None,
            "unmatched_frames": unmatched.most_common(6),
            "semantics": ("Host times are inclusive. Device durations sum across ranks. "
                          "Gaps within first-to-last recorded device events can include "
                          "untraced activity. They do not establish hardware idle time.")}
    summary["opportunities"] = opportunities(summary)
    return summary


def compare(before, after, edited):
    """Describe mechanism changes separately from unprofiled acceptance criteria."""
    def extract(profile):
        result = {}
        for row in profile.get("profile", []):
            if row["site"] in edited:
                result[("host", row["site"], "")] = (row["calls"], row["host_ms"])
        for k in profile.get("kernels", []):
            for site in edited.intersection([k["jit_site"], k["launch_site"],
                                             *k.get("caller_chain", [])]):
                key = ("device", site, k["name"])
                count, ms = result.get(key, (0, 0))
                result[key] = (count + k["calls"], ms + k["device_ms"])
        return result

    old, new = extract(before), extract(after)
    rows = []
    for key in sorted(old.keys() & new.keys()):
        left, right = old[key], new[key]
        if not left[0] or not right[0] or not left[1]:
            continue
        rows.append({"kind": key[0], "site": key[1], "kernel": key[2],
                     "before_calls": left[0], "after_calls": right[0],
                     "before_ms": left[1], "after_ms": right[1],
                     "mean_duration_change": (right[1] / right[0]) / (left[1] / left[0]) - 1})
    return rows
