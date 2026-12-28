"""Emit a standalone startup script for the selected parameters and patch."""
import shlex


def export(target, out, params, apply_patch):
    """Recreate the selected variant under a fresh directory for each launch."""
    lines = ["#!/bin/sh", "set -eu", 'work=$(mktemp -d)', 'trap \'rm -rf "$work"\' EXIT']
    for name, path in target.packages.items():
        lines.append(f'cp -R {shlex.quote(str(path))} "$work/{name}"')
    lines.append('find "$work" -name "*.pyc" -type f -delete')
    if apply_patch:
        patch = shlex.quote(str(out / "accepted.patch"))
        lines.append(f'git -C "$work" apply --no-index {patch}')
    for key, value in target.device_env().items():
        lines.append(f"export {key}={shlex.quote(value)}")
    lines += ['cd "$work"', 'export PYTHONPATH="$work${PYTHONPATH:+:$PYTHONPATH}"',
              shlex.join(target.command(params, 30000))]
    script = out / "launch.sh"
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o700)
