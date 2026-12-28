"""Associate device work with host operations in a single rank file."""
from collections import defaultdict

from .chrome import events
from .windows import activity


def join_file(path, sources, host, kernels, unmatched):
    frames = defaultdict(list)
    launches, operators, starts, ends = {}, {}, {}, {}
    flow_ops = {}
    device, other = [], {}
    for e in events(path):
        phase = e.get("ph")
        if phase not in ("X", "s", "f"):
            continue
        cat = str(e.get("cat", "")).lower()
        name, a = e.get("name", ""), e.get("args") or {}
        tid = (e.get("pid"), e.get("tid"))
        ts = float(e["ts"])
        if phase != "X":
            if "id" in e and any(k in cat + name.lower() for k in ("npu", "hosttodevice", "ac2g")):
                key = (cat, str(e["id"]))
                if phase == "s":
                    starts[key] = (tid, ts)
                else:
                    if (tid, ts) not in ends or cat == "async_npu":
                        ends[tid, ts] = key
            continue
        dur = float(e.get("dur", 0))
        corr = a.get("correlation", a.get("Correlation ID"))
        ext = a.get("External id")
        if cat in ("kernel", "npu_kernel", "ascend_hardware") or (
                "Task Type" in a and ("Stream Id" in a or "Stream ID" in a)):
            device.append((name, dur, corr, ext, (tid, ts)))
        elif cat in ("cuda_runtime", "cuda_driver", "npu_runtime") and corr is not None:
            launches[corr] = (tid, ts)
        elif cat in ("python_function", "python", "python function") or ".py(" in name:
            resolved = sources.resolve(name)
            if resolved:
                site, line = resolved
                frames[tid].append((ts, ts + dur, site, line))
                host[site][0] += 1
                host[site][1] += dur
            elif any(pkg + "/" in name for pkg in sources.packages):
                unmatched[name[-180:]] += 1
        else:
            if cat in ("", "task", "ascend hardware") and path.name.startswith("trace_view"):
                other[tid, ts] = (name, dur, corr, ext, (tid, ts))
            stack = a.get("Call stack") or a.get("Call Stack")
            if stack:
                resolved = sources.resolve(str(stack))
                if resolved:
                    frames[tid].append((ts, ts + dur, *resolved))
            dims = a.get("Input Dims", a.get("Input Shapes", a.get("Input Shape")))
            if ext is not None and cat == "cpu_op":
                operators[ext] = (tid, ts, name, str(dims if dims is not None else "")[:200])
            if dims is not None and path.name.startswith("trace_view"):
                key = (tid, ts)
                op = (tid, ts, name, str(dims)[:200])
                # Ambiguous host timestamps cannot identify a unique operator.
                flow_ops[key] = op if flow_ops.get(key, op) == op else None

    # Device timestamps are asynchronous. Only query host intervals at a linked launch.
    submissions = {}
    queries = defaultdict(list)
    device.extend(other[point] for point in ends if point in other)
    for name, dur, corr, ext, endpoint in device:
        op = operators.get(ext)
        if corr in launches:
            point, via = launches[corr], "correlation"
        elif ends.get(endpoint) in starts:
            point, via = starts[ends[endpoint]], "flow"
            op = op or flow_ops.get(point)
        elif op:
            point, via = op[:2], "external_id"
        else:
            point, via = (None, 0), "unlinked"
        if via in ("correlation", "flow"):
            submissions[endpoint] = point[1]
        queries[point[0]].append((point[1], name, dur, via, op[2:] if op else ("", "")))
    for tid, points in queries.items():
        spans = sorted(frames[tid], key=lambda x: (x[0], -x[1]))
        active = []
        cursor = 0
        for ts, name, dur, via, op in sorted(points):
            while cursor < len(spans) and spans[cursor][0] <= ts:
                if spans[cursor][1] > ts:
                    active.append(spans[cursor])
                cursor += 1
            active = [span for span in active if span[1] > ts]
            site, line = active[-1][2:] if active else (None, None)
            row = kernels[name, site, line, via]
            row[0] += 1
            row[1] += dur
            if op[0]:
                row[2][op] += 1
            if active:
                row[3][tuple(frame[2] for frame in active[-5:])] += dur
    return activity(device, submissions)
