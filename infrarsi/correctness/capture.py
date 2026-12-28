"""Capture original tensor arguments, return values and post-call state."""
from pathlib import Path
import shutil
import tempfile

from .. import benchmark, runner
from ..patches import locate
from .contracts import family
from . import generation, policy, Violation


def resolve(edits, observation, target):
    mapped = target.options.get("replay_sites", {})
    sites = []
    for site in sorted(edits):
        wrapper = mapped.get(site)
        if not wrapper:
            launches = {k["launch_site"] for k in observation.get("kernels", [])
                        if k.get("jit_site") == site and k.get("launch_site")}
            if len(launches) > 1:
                raise Violation("capture", "ambiguous JIT caller, configure replay_sites")
            wrapper = next(iter(launches), site)
        if wrapper.split("/")[0] not in target.packages or (
                "." in wrapper.split(":")[-1] and family(wrapper) not in ("srt_rms", "ascend_rms")):
            raise Violation("capture", "requires a top-level tensor wrapper or trusted kernel script",
                            site=site)
        sites.append(wrapper)
    return tuple(sorted(set(sites)))


def instrument(root, sites):
    shutil.copyfile(Path(__file__).with_name("hook.py"), root / "_infrarsi_capture.py")
    shutil.copyfile(Path(__file__).with_name("contracts.py"), root / "_infrarsi_contracts.py")
    for index, site in enumerate(sites):
        file, lines, node = locate(root, site)
        hook = f"@__import__('_infrarsi_capture').capture({index}, {site!r})"
        lines.insert(node.lineno - 1, " " * node.col_offset + hook + "\n")
        text = "".join(lines)
        compile(text, str(file), "exec")
        file.write_text(text)


def collect(executor, original, sites, directory, rate):
    workload, target = executor.workload, executor.target
    samples = policy.settings(workload.task)["samples"]
    tensors = directory / "tensors"
    tensors.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        root = Path(tmp) / "capture"
        shutil.copytree(original.root, root)
        instrument(root, sites)
        env = {"INFRARSI_CAPTURE": str(tensors), "INFRARSI_SAMPLE_COUNT": str(samples)}
        with runner.serve(target, root, original.params, directory, workload.deadline,
                          capture_env=env) as port:
            workload.warmup(port, directory)
            (tensors / "active").touch()
            data = benchmark.measure(port, workload.task, "dev", rate, workload.deadline)
            generation.check_rows(data["rows"], "capture", len(workload.task["dev"]) *
                                  workload.task.get("repeat", 1))
    files = []
    for index, site in enumerate(sites):
        matches = sorted(tensors.glob(f"site-{index}-*"))
        if not matches or any(not (d / "complete").is_file() for d in matches):
            raise Violation("capture", "missing or incomplete original tensor capture", site=site)
        files.extend({"site": site, "sample": d.name} for d in matches)
    return {"captures": files}
