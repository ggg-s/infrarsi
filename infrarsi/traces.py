"""Join Kineto / torch_npu Chrome events to engine Python frames and Triton JITs."""
import ast
from collections import Counter, defaultdict
import gzip
import json
import re


def events(path):
    """Stream a traceEvents array or a top-level array, retaining at most one large event."""
    decoder = json.JSONDecoder(strict=False)
    separator = re.compile(r"[\s,]*")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as stream:
        buf = ""
        pos = None
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                raise ValueError(f"Missing or truncated event array in {path.name}")
            buf = buf[pos:] + block
            if pos is None:
                start = re.search(r'(?:^\s*|"traceEvents"\s*:\s*)\[', buf)
                if not start:
                    if len(buf) > 16 << 20:
                        raise ValueError("Trace header too large")
                    continue
                pos = start.end()
            else:
                pos = 0
            while pos < len(buf):
                pos = separator.match(buf, pos).end()
                if pos == len(buf):
                    break
                if buf[pos] == "]":
                    return
                try:
                    event, pos = decoder.raw_decode(buf, pos)
                except ValueError:
                    if len(buf) - pos > 32 << 20:
                        raise ValueError("Invalid or oversized trace event")
                    break
                yield event


def functions(tree, prefix=""):
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from functions(node, prefix + node.name + ".")
        elif isinstance(node, ast.FunctionDef) and node.lineno < node.body[0].lineno:
            yield prefix + node.name, node


class Sources:
    def __init__(self, packages):
        self.packages = packages
        self.files = {}
        self.frames = {}
        self.pattern = re.compile(
            r'(?:^|[/\s"])((?:' + "|".join(map(re.escape, packages)) +
            r')/[\w./-]+\.py)(?:\(|:|", line )(\d+)\)?(?:\s*:|, in)?\s*([\w.]*)')

    def index(self, rel):
        if rel not in self.files:
            pkg, file = rel.split("/", 1)
            base = self.packages[pkg]
            path = (base / file).resolve()
            self.files[rel] = []
            if path.is_relative_to(base.resolve()) and path.is_file():
                try:
                    tree = ast.parse(path.read_text())
                except (SyntaxError, UnicodeError):
                    return []
                for symbol, node in functions(tree):
                    start = min(d.lineno for d in [node, *node.decorator_list])
                    jit = any(re.search(r"\b(?:triton\.)?jit\b", ast.unparse(d))
                              for d in node.decorator_list)
                    self.files[rel].append((rel + ":" + symbol, node.name, start,
                                            node.end_lineno, jit))
        return self.files[rel]

    def resolve(self, frame):
        if frame in self.frames:
            return self.frames[frame]
        answer = None
        for match in self.pattern.finditer(frame):
            rel, line, name = match.groups()
            matches = [(site, int(line)) for site, func, start, end, _ in self.index(rel)
                       if start <= int(line) <= end and (not name or func == name.split(".")[-1])]
            if len(matches) == 1:
                answer = matches[0]
                break
        self.frames[frame] = answer
        return answer

    def triton(self, names):
        # Match unique exported symbols only. Never guess from similar kernel names.
        names = {name for name in names if name.isidentifier()}
        hits = defaultdict(set)
        if names:
            for pkg, base in self.packages.items():
                for path in base.rglob("*.py"):
                    if not path.resolve().is_relative_to(base.resolve()):
                        continue
                    text = path.read_text(errors="ignore")
                    if "jit" not in text or not any("def " + n + "(" in text for n in names):
                        continue
                    for site, name, _, _, jit in self.index(pkg + "/" + path.relative_to(base).as_posix()):
                        if jit and name in names:
                            hits[name].add(site)
        return {name: next(iter(sites)) for name, sites in hits.items() if len(sites) == 1}


def join_file(path, sources, host, kernels, unmatched):
    frames = defaultdict(list)
    launches, operators, starts, ends = {}, {}, {}, {}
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
            if ext and cat == "cpu_op":
                operators[ext] = (tid, ts, name, str(a.get("Input Dims", ""))[:200])

    # Device timestamps are asynchronous. Only query host intervals at a linked launch.
    queries = defaultdict(list)
    device.extend(other[point] for point in ends if point in other)
    for name, dur, corr, ext, endpoint in device:
        op = operators.get(ext)
        if corr in launches:
            point, via = launches[corr], "correlation"
        elif ends.get(endpoint) in starts:
            point, via = starts[ends[endpoint]], "flow"
        elif op:
            point, via = op[:2], "external_id"
        else:
            point, via = (None, 0), "unlinked"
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
    for file in paths:
        join_file(file, sources, host, kernels, unmatched)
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
    return {"files": [p.name for p in paths], "profile": rows, "kernels": hot,
            "device_ms": round(total / 1000, 5),
            "mapped_device_fraction": round(mapped / total, 8) if total else None,
            "unmatched_frames": unmatched.most_common(6),
            "semantics": "Inclusive host times; summed device durations across ranks, not wall time."}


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
