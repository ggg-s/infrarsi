"""Single-host package snapshots, process lifecycle and diagnostic probes."""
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

from .execution.probes import instrument, profile_summary


def snapshot(target, root):
    for name, package in target.packages.items():
        if root.is_relative_to(package):
            raise ValueError("Run directory cannot be inside an engine package")
        shutil.copytree(package, root / name, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", ".git", ".venv"))


def check_candidate(target, root, check, directory, deadline, params=None, logits=None):
    """Only a task owner can configure the verifier. Agent output never becomes argv."""
    script = (target.root / check).resolve()
    timeout = min(target.options.get("check_timeout_s", 120), deadline - time.monotonic())
    if timeout <= 0:
        raise TimeoutError("No time remaining for candidate checks")
    env = target.env([root])
    env.update(INFRARSI_MODEL=target.model, INFRARSI_BACKEND=target.backend,
               INFRARSI_ENGINE=target.engine, INFRARSI_PARAMS=json.dumps(params or {}))
    if logits is not None:
        env["INFRARSI_LOGITS"] = str(logits)
    with (directory / "check.log").open("w") as output:
        try:
            proc = subprocess.run([target.python, "-B", str(script)], cwd=root,
                                  env=env, timeout=timeout,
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


def profile_options(target, directory, probe=None):
    return target.adapter.profile(directory, dict(target.options, probe=probe))


@contextmanager
def capture(target, port, directory, deadline, probe=None):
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

    post("start_profile", profile_options(target, directory, probe)[1])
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
def serve(target, root, params, directory, deadline, events=None, traces=None, probe=None,
          capture_env=None):
    env = target.env([root])
    env.update(capture_env or {})
    if events:
        events.mkdir()
        env["INFRARSI_EVENTS"] = str(events)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = target.command(params, port)
    if traces:
        traces.mkdir()
        command.extend(profile_options(target, traces, probe)[0])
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
