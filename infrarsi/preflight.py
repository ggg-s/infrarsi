"""Runs in the target interpreter before starting a server."""
import importlib.util
from importlib import metadata
import json
from pathlib import Path
import sys


def main():
    engine, backend, count, *packages = sys.argv[1:]
    imports = {}
    for package in packages:
        spec = importlib.util.find_spec(package)
        if not spec or not spec.origin:
            raise RuntimeError(f"Cannot resolve {package}")
        imports[package] = str(Path(spec.origin).parent)

    result = {"python": sys.version.split()[0], "imports": imports, "distributions": {}}
    for name in packages:
        try:
            result["distributions"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass  # A source checkout may have no installed distribution metadata.
    if backend != "cpu":
        import torch

        result["torch"] = torch.__version__
        if backend == "ascend":
            import torch_npu

            result["torch_npu"] = torch_npu.__version__
            device = torch.npu
        else:
            device = torch.cuda
            result["cuda"] = torch.version.cuda
        if not device.is_available() or device.device_count() < int(count):
            raise RuntimeError(f"Insufficient visible {backend} devices")
        result["devices"] = [device.get_device_name(i) for i in range(int(count))]
        properties = []
        for i in range(int(count)):
            try:
                props = device.get_device_properties(i)
                fields = ("total_memory", "multi_processor_count", "major", "minor")
                properties.append({key: getattr(props, key) for key in fields
                                   if isinstance(getattr(props, key, None), int)})
            except (AttributeError, RuntimeError, NotImplementedError):
                properties.append({})
        result["device_properties"] = properties
        if engine == "vllm":
            from vllm.platforms import current_platform

            result["platform"] = str(type(current_platform))
            expected = "npu" if backend == "ascend" else "cuda"
            if current_platform.device_type != expected:
                raise RuntimeError(f"Incorrect vLLM platform: {current_platform}")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
