"""SSH bridge for a remote exchange-mode trial and a local Codex login."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

from .agent import codex


def relay(host, directory, port=22, control_path=None, wait_s=900):
    for step in range(9):
        remote = directory if not step else f"{directory}/decision-{step}"
        proposal = exchange_once(host, remote, port, control_path, wait_s)
        if proposal.get("action") != "probe":
            return proposal
    raise ValueError("Too many diagnostic steps")


def exchange_once(host, directory, port, control_path, wait_s):
    if not directory.startswith("/") or not host or host.startswith("-") or wait_s < 1:
        raise ValueError("Specify a host, absolute proposal directory and positive timeout")
    ssh = ["ssh", "-o", "BatchMode=yes", "-p", str(port)]
    if control_path:
        ssh.extend(["-S", control_path])
    ssh.append(host)
    path = shlex.quote(directory)
    # The worker publishes request.json by rename. Do not reuse an existing reply.
    fetch = f"""for i in $(seq 1 {int(wait_s)}); do
  if test -f {path}/request.json; then
    cd {path} && test ! -e response.json && cat request.json
    exit $?
  fi
  sleep 1
done
exit 124"""
    request = subprocess.run([*ssh, fetch], capture_output=True, text=True,
                             check=True, timeout=wait_s + 30)
    context = json.loads(request.stdout)
    with tempfile.TemporaryDirectory() as root:
        proposal = codex({}, Path(root), context)
    publish = f"""set -eu
cd {path}
tmp=$(mktemp .response.XXXXXX)
trap 'rm -f "$tmp"' EXIT
cat > "$tmp"
ln "$tmp" response.json"""
    subprocess.run([*ssh, publish], input=json.dumps(proposal), text=True,
                   check=True, timeout=30)
    return proposal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("directory", help="Absolute path to remote proposal-N")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--control-path")
    parser.add_argument("--wait-s", type=int, default=900)
    proposal = relay(**vars(parser.parse_args()))
    print("Delivered", proposal.get("action", "proposal"))


if __name__ == "__main__":
    main()
