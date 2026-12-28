"""Single-host package snapshots, process lifecycle and diagnostic probes."""
import ast
from contextlib import contextmanager, ExitStack
import fcntl
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time

from .adapters import locate


def snapshot(target, root):
    for name, package in target.packages.items():
        if root.is_relative_to(package):
            raise ValueError("Run directory cannot be inside an engine package")
        shutil.copytree(package, root / name, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", ".git", ".venv"))


def check_candidate(target, root, check, directory, deadline):
    """Only a task owner can configure the verifier. Agent output never becomes argv."""
    script = (target.root / check).resolve()
    timeout = min(target.options.get("check_timeout_s", 120), deadline - time.monotonic())
    if timeout <= 0:
        raise TimeoutError("No time remaining for candidate checks")
    with (directory / "check.log").open("w") as output:
        try:
            proc = subprocess.run([target.python, "-B", str(script)], cwd=root,
                                  env=target.env([root]), timeout=timeout,
                                  stdout=output, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Candidate check timed out") from exc
    if proc.returncode:
        raise ValueError(f"Candidate check failed ({proc.returncode})")


@contextmanager
def lease(target, directory=None):
    with ExitStack() as stack:
        locks = [Path(tempfile.gettempdir()) / f"infrarsi-{target.backend}-{device}.lock"
                 for device in sorted(target.devices)]
        if directory:
            locks.append(directory / ".controller.lock")
        for lock in locks:
            handle = stack.enter_context(lock.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another experiment holds {lock}") from exc
        yield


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


def ready(port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def stop_process_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def profile_options(target, directory):
    if target.engine == "vllm":
        config = {"profiler": "torch", "torch_profiler_dir": str(directory),
                  "torch_profiler_with_stack": True, "torch_profiler_record_shapes": True}
        return ["--profiler-config", json.dumps(config)], {}
    # SGLang SRT maps its GPU activity to ProfilerActivity.NPU on Ascend.
    return [], {"output_dir": str(directory), "with_stack": True, "record_shapes": True,
                "activities": target.options.get("profile_activities", ["CPU", "GPU"])}


@contextmanager
def capture(target, port, directory, deadline):
    def post(route, body):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Profiler deadline exceeded")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=min(300, remaining))
        try:
            conn.request("POST", "/" + route, json.dumps(body), {"Content-Type": "application/json"})
            reply = conn.getresponse()
            data = reply.read(500)
            if not 200 <= reply.status < 300:
                raise RuntimeError(f"{route} failed ({reply.status}): {data!r}")
        except http.client.HTTPException as exc:
            raise RuntimeError(f"{route}: {exc}") from exc
        finally:
            conn.close()

    post("start_profile", profile_options(target, directory)[1])
    try:
        yield
    finally:
        post("stop_profile", {})
    if target.backend == "ascend":
        # SGLang daemon workers may submit CANN analysis in the background.
        end = min(deadline, time.monotonic() + target.options.get("trace_wait_s", 180))
        previous = None
        while time.monotonic() < end:
            sizes = {f: f.stat().st_size for f in directory.rglob("trace_view.json")}
            if len(sizes) >= len(target.devices) and all(sizes.values()) and sizes == previous:
                break
            previous = sizes
            time.sleep(2)
        else:
            raise TimeoutError("Waiting for Ascend trace_view.json files timed out")


@contextmanager
def serve(target, root, params, directory, deadline, events=None, traces=None):
    env = target.env([root])
    if events:
        events.mkdir()
        env["INFRARSI_EVENTS"] = str(events)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = target.command(params, port)
    if traces:
        traces.mkdir()
        command.extend(profile_options(target, traces)[0])
    (directory / "command.json").write_text(json.dumps(command))
    startup = min(deadline, time.monotonic() + target.options.get("startup_s", 900))
    with (directory / "server.log").open("w") as log:
        launched = time.monotonic()
        proc = subprocess.Popen(command, cwd=root, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        marker = directory / "server.pid"
        try:
            marker.write_text(str(proc.pid))
            while time.monotonic() < startup:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited ({proc.returncode}), see {directory}/server.log")
                if ready(port):
                    (directory / "startup.json").write_text(json.dumps(
                        {"ready_s": time.monotonic() - launched}))
                    yield port
                    return
                time.sleep(.04 if target.cpu else 1)
            raise TimeoutError("Engine readiness timed out")
        finally:
            stop_process_group(proc)
            marker.unlink(missing_ok=True)
