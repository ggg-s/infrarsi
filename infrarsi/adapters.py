"""Resolve package roots and translate target-specific serving options."""
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .engines import REGISTRY
from .patches import locate


def read_task(filename):
    path = Path(filename).resolve()
    body = path.read_text()
    if path.suffix == ".json":
        task = json.loads(body)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("YAML requires PyYAML. JSON has no dependencies.") from exc
        task = yaml.safe_load(body)
    task["root"] = str(path.parent)
    return task


def revision(path):
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() or None


class Target:
    def __init__(self, task, name):
        self.name = name
        self.options = task["targets"][name]
        self.root = Path(task["root"])
        self.engine = self.options["engine"]
        self.backend = self.options["backend"]
        self.python = self.options.get("python", sys.executable)
        self.model = task["model"]
        self.cpu = self.backend == "cpu"
        self.adapter = REGISTRY.get(self.engine)
        if not self.adapter or self.backend not in self.adapter.backends:
            raise ValueError(f"Unsupported target {self.engine}/{self.backend}")
        self.devices = [str(d) for d in self.options.get("devices", [])]
        if not self.cpu and (not self.devices or not all(d.isdecimal() for d in self.devices)
                             or len(set(self.devices)) != len(self.devices)):
            raise ValueError("List distinct physical device IDs in devices")
        self.packages = {self.engine: (self.root / self.options["package"]).resolve()}
        addon = self.adapter.addon(self.backend, self.options)
        if addon:
            if not self.options.get("addon"):
                raise ValueError(f"Missing addon path for {addon}")
            self.packages[addon] = (self.root / self.options["addon"]).resolve()
        self.sites = self.options.get("sites") or [self.adapter.scheduler]
        if not all(site and site.split("/")[0] in self.packages
                   and ".." not in Path(site).parts for site in self.sites):
            raise ValueError("Each site must be inside a configured package")
        self.base = self.options.get("parameters", {})
        self.search = self.options.get("search", {})
        self.modes = getattr(self.adapter, "execution_modes", {}) if self.backend == "cuda" else {}
        if "execution-mode" in self.base:
            if (not isinstance(self.base["execution-mode"], str)
                    or self.base["execution-mode"] not in self.modes):
                raise ValueError("Unsupported execution-mode for this engine/backend")
            if {"enforce-eager", "compilation-config", "optimization-level"} & self.base.keys():
                raise ValueError("Conflicting execution-mode settings")
        for key, values in self.search.items():
            if (key not in self.adapter.parameters or not isinstance(values, list)
                    or not values or key not in self.base):
                raise ValueError(f"Unsupported or uninitialized tuning dimension: {key}")
            if key == "execution-mode":
                if any(type(v) is not str or v not in self.modes for v in values):
                    raise ValueError("Unknown execution-mode")
                continue
            if key in getattr(self.adapter, "flags", ()):
                if any(type(v) is not bool for v in (self.base[key], *values)):
                    raise ValueError(f"Expected boolean values for {key}")
                continue
            if any(type(v) is not int or v < 0 for v in values):
                raise ValueError(f"Invalid grid: {key}")
        reserved = {"host", "port", "model", "model-path", "device", "tp-size",
                    "tensor-parallel-size", "served-model-name", "device-ids"}
        for key in self.base:
            if key in reserved or not re.fullmatch("[a-z][a-z0-9-]*", key):
                raise ValueError(f"Invalid or managed option: {key}")

    def configurations(self):
        # Try individual interventions before combinations.
        yield self.base
        for size in range(1, len(self.search) + 1):
            for keys in itertools.combinations(self.search, size):
                choices = [[v for v in self.search[k] if v != self.base[k]] for k in keys]
                for values in itertools.product(*choices):
                    yield {**self.base, **dict(zip(keys, values))}

    def command(self, params, port):
        args = self.adapter.launch(self.model, self.backend, len(self.devices))
        args.extend(["--host", "127.0.0.1", "--port", str(port)])
        if "execution-mode" in params:
            expanded = {}
            for key, value in params.items():
                if key == "execution-mode":
                    expanded.update(self.modes[value])
                else:
                    expanded[key] = value
            params = expanded
        for key, value in params.items():
            if value is False or value is None:
                continue
            args.append("--" + key)
            if value is not True:
                args.append(str(value))
        return [self.python, "-B", *args]

    def env(self, roots):
        env = os.environ.copy()
        paths = list(map(str, roots))
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
        env.pop("INFRARSI_AGENT_KEY", None)
        env.update(self.device_env())
        return env

    def device_env(self):
        env = {}
        if not self.cpu:
            key = "ASCEND_RT_VISIBLE_DEVICES" if self.backend == "ascend" else "CUDA_VISIBLE_DEVICES"
            env[key] = ",".join(self.devices)
        if self.backend == "cuda" and self.options.get("cache_triton_autotuning"):
            env["TRITON_CACHE_AUTOTUNING"] = "1"
        return env

    def inspect(self, runtime=True):
        report = {"engine": self.engine, "backend": self.backend, "devices": self.devices,
                  "command": self.command(self.base, 30000), "packages": {}, "sites": {}}
        config_file = Path(self.model) / "config.json"
        if config_file.is_file():
            model_config = json.loads(config_file.read_text())
            model_config = model_config.get("text_config") or model_config
            fields = ("model_type", "architectures", "num_hidden_layers", "hidden_size",
                      "num_attention_heads", "num_key_value_heads", "head_dim",
                      "n_routed_experts", "num_experts", "num_experts_per_tok",
                      "kv_lora_rank", "max_position_embeddings", "torch_dtype", "dtype",
                      "layer_types", "full_attention_interval", "linear_num_key_heads",
                      "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")
            report["architecture"] = {k: model_config[k] for k in fields if k in model_config}
        for package, path in self.packages.items():
            if path.name != package or not (path / "__init__.py").is_file():
                raise ValueError(f"Expected importable package directory {package} at {path}")
            report["packages"][package] = {"path": str(path), "commit": revision(path)}
        for site in self.sites:
            package = site.split("/")[0]
            path, _, node = locate(self.packages[package].parent, site)
            if not path.is_relative_to(self.packages[package]):
                raise ValueError(f"Outside package: {site}")
            report["sites"][site] = [node.lineno, node.end_lineno]
        if runtime:
            report["runtime"] = self.check_runtime([p.parent for p in self.packages.values()])
        return report

    def check_runtime(self, roots):
        proc = subprocess.run(
            [self.python, "-B", str(Path(__file__).with_name("preflight.py")),
             self.engine, self.backend, str(len(self.devices)), *self.packages],
            env=self.env(roots), text=True, capture_output=True, timeout=120,
        )
        if proc.returncode:
            raise RuntimeError(f"Engine preflight failed: {proc.stderr[-1400:]}")
        data = json.loads(proc.stdout.splitlines()[-1])
        for name, root in zip(self.packages, roots):
            if Path(data["imports"][name]).resolve() != (root / name).resolve():
                raise RuntimeError(f"Wrong package loaded: {data['imports']}")
        return data
