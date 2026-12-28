"""Streaming Chrome event input for Kineto and Ascend."""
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
