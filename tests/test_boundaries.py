"""Protect extension points and keep lower layers independent of orchestration."""
import ast
from dataclasses import replace
from importlib.util import resolve_name
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from infrarsi.adapters import Target, read_task
from infrarsi.engines import REGISTRY
from infrarsi.execution.variant import Variant
from infrarsi.runner import profile_options


ROOT = Path(__file__).resolve().parents[1]


def imports(path):
    """Resolve both absolute and package-relative imports of project modules."""
    package = ".".join(path.parent.relative_to(ROOT).parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield module + "." + alias.name


class Boundaries(unittest.TestCase):
    def test_dependency_direction(self):
        forbidden = {
            "controller": {"agent", "benchmark", "traces", "engines", "patches"},
            "execution": {"controller", "search", "agent"},
            "search": {"controller", "engines", "benchmark"},
            "agent": {"controller", "execution", "search", "benchmark", "evaluation"},
            "traces": {"controller", "execution", "agent", "search", "engines"},
            "engines": {"controller", "execution", "agent", "search", "runner"},
            "benchmark": {"controller", "execution", "agent", "search", "engines"},
        }
        for path in (ROOT / "infrarsi").rglob("*.py"):
            group = path.relative_to(ROOT / "infrarsi").parts[0].split(".")[0]
            for dependency in imports(path):
                if dependency.startswith("infrarsi."):
                    name = dependency.split(".")[1]
                    self.assertNotIn(name, forbidden.get(group, set()),
                                     f"{path.name} imports {dependency}")

    def test_new_engine_supplies_its_own_launcher_and_profiler(self):
        task = read_task(ROOT / "examples/engines.json")
        task["targets"]["sample"] = {
            "engine": "sample", "backend": "ascend", "devices": [2, 3], "package": "sample",
            "addon": "plugin", "parameters": {"size": 4}, "search": {"size": [8]},
        }
        adapter = SimpleNamespace(
            backends=("ascend",), scheduler="sample/sched.py:next_batch", parameters={"size"},
            addon=lambda backend, options: "plugin",
            launch=lambda model, backend, count: ["-m", "sample", "--tp", str(count)],
            profile=lambda directory, options: (["--trace-dir", str(directory)], {"activity": "NPU"}),
        )
        with patch.dict(REGISTRY, sample=adapter):
            target = Target(task, "sample")
            self.assertEqual(list(target.configurations()), [{"size": 4}, {"size": 8}])
            self.assertIn("plugin", target.packages)
            self.assertEqual(target.command(target.base, 1234)[2:6], ["-m", "sample", "--tp", "2"])
            self.assertEqual(target.device_env(), {"ASCEND_RT_VISIBLE_DEVICES": "2,3"})
            self.assertEqual(profile_options(target, ROOT),
                             (["--trace-dir", str(ROOT)], {"activity": "NPU"}))

    def test_variant_identity_tracks_changes_across_snapshots(self):
        sites = frozenset({"sample/model.py:forward"})
        original = Variant(Path("base"), {"size": 2})
        edited = replace(original, root=Path("child"), patch="diff", sites=sites)
        tuned = replace(edited, params={"size": 4})
        self.assertEqual(tuned.sites, sites)
        self.assertEqual(tuned.identity, replace(tuned, root=Path("clean")).identity)
        self.assertEqual(len({original.identity, edited.identity, tuned.identity}), 3)
