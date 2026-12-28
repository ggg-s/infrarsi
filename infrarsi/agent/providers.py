"""Coding backends. Only structured replies cross this boundary."""
import json
import os
import time
import urllib.request

from ..patches import locate
from .protocol import SYSTEM, parse


def offline(evidence, root):
    """Small local policy for the CPU example: memoize a repeated immutable lookup."""
    for row in sorted(evidence["profile"], key=lambda item: item["host_ms"], reverse=True):
        key = row["site"]
        if row["calls"] < 2 or row["distinct"] >= row["calls"]:
            continue
        _, lines, func = locate(root, key)
        if func.decorator_list:
            continue
        # The demonstration engine guarantees pure functions with immutable inputs.
        header = lines[func.lineno - 1]
        return {"hypothesis": f"Repeated inputs to {key} consume {row['host_ms']:.2f} host ms",
                "prediction": "Fewer calls inside the pure lookup and shorter request latency",
                "edits": [{"site": key, "old": header,
                           "new": "from functools import lru_cache\n\n\n@lru_cache(maxsize=256)\n" + header}]}
    return {"stop": "No remaining repeated pure lookup"}


def codex(settings, root, context):
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        reply = Path(tmp) / "reply.json"
        command = [settings.get("executable", "codex"), "exec", "--sandbox", "read-only",
                   "--ephemeral", "--skip-git-repo-check", "--no-read-memories",
                   "--no-subagents", "--web-search", "disabled", "--ignore-user-config",
                   "--output-last-message", str(reply)]
        if settings.get("model"):
            command.extend(["--model", settings["model"]])
        prompt = SYSTEM + "\n" + json.dumps(context, ensure_ascii=False)
        try:
            proc = subprocess.run([*command, "-"], cwd=root, input=prompt, capture_output=True,
                                  text=True, timeout=settings.get("timeout_s", 240))
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("Codex timed out") from exc
        if proc.returncode or not reply.exists():
            raise ValueError("Codex failed: " + proc.stderr[-600:])
        return parse(reply.read_text())


def exchange(settings, directory, context):
    # GPU worker need not have access to the coding service or its credentials.
    request = directory / "request.json"
    tmp = request.with_suffix(".tmp")
    tmp.write_text(json.dumps(context, ensure_ascii=False))
    tmp.replace(request)
    end = time.monotonic() + settings.get("timeout_s", 600)
    reply = directory / "response.json"
    while time.monotonic() < end:
        if reply.is_file():
            return parse(reply.read_text())
        time.sleep(1)
    raise TimeoutError("Waiting for a coding agent response timed out")


def openai(settings, context):
    headers = {"Content-Type": "application/json"}
    if os.getenv("INFRARSI_AGENT_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["INFRARSI_AGENT_KEY"]
    payload = {"model": settings["model"], "temperature": 0,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]}
    request = urllib.request.Request(settings["url"], json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(request, timeout=settings.get("timeout_s", 90)) as response:
        reply = json.load(response)["choices"][0]["message"]["content"].strip()
    return parse(reply)
