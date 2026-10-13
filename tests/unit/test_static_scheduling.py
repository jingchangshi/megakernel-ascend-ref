"""Exercise production graph-cache/prewarm control flow without an NPU runtime."""

import __future__
import ast
import dataclasses
import importlib.util
import pathlib
import os
from pathlib import Path
import sys
import time
import traceback
import types
import unittest
from unittest.mock import patch

root = pathlib.Path(__file__).resolve().parents[2]
fake_torch = types.SimpleNamespace(
    Tensor=object,
    npu=types.SimpleNamespace(memory_allocated=lambda: 0, synchronize=lambda: None),
)
spec = importlib.util.spec_from_file_location(
    "cache_under_test", root / "python/blockrt/models/model_cache.py"
)
cachemod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cachemod

with patch.dict(sys.modules, {"torch": fake_torch}):
    spec.loader.exec_module(cachemod)
ns = dict(
    dataclass=dataclasses.dataclass,
    field=dataclasses.field,
    torch=fake_torch,
    time=time,
    traceback=traceback,
    GraphCacheKey=cachemod.GraphCacheKey,
    compute_graph_cache_key=cachemod.compute_graph_cache_key,
    _dist_barrier=lambda: None,
)
# Extract the production prewarm method; avoid importing the GLM model and SHMEM.
tree = ast.parse((root / "python/blockrt/models/glm_5_2/prewarm.py").read_text())
parts = [
    n
    for n in tree.body
    if isinstance(n, ast.ClassDef) and n.name in ("PrewarmEntry", "PrewarmReport")
]
cls = next(
    (
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "Glm52GraphPrewarmer"
    )
)
method = next(
    (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "prewarm")
)
parts.append(method)
exec(
    compile(
        ast.Module(body=parts, type_ignores=[]),
        str(root / "python/blockrt/models/glm_5_2/prewarm.py"),
        "exec",
        flags=__future__.annotations.compiler_flag,
    ),
    ns,
)


class Graph:

    def __init__(self, static):
        self._static_scheduling = static
        self.calibrations = 0
        self.runs = 0
        self.report = None

    def _warmup_static(self):
        if self.report is None:
            self.calibrations += 1
            self.report = {"selected": True}
        return self.report

    def run(self):
        self.runs += 1


class Model:

    def __init__(self, static):
        self.static = static
        self.model_cache = cachemod.ModelCache()
        self.created = []

    def _prepare_runtime_weights(self):
        pass

    def build_graph_for(self, fbi, ids, positions):
        key = cachemod.compute_graph_cache_key(fbi, ids)
        g = Graph(self.static)
        self.created.append(g)
        self.model_cache.insert_graph(key, g)
        return (g, key)


class Warmer:
    prewarm = ns["prewarm"]

    def __init__(self, static):
        self._model = Model(static)
        self._entries = {}
        self._tokens_per_request = 1
        self._model.model_cache.set_evict_callback(lambda k: self._entries.pop(k, None))

    def _synthesize(self, n):
        return (
            types.SimpleNamespace(),
            types.SimpleNamespace(shape=(n,)),
            None,
            {},
            {},
            [],
        )


class StaticPrewarmCacheTests(unittest.TestCase):
    def test_static_shapes_tune_automatically_and_reuse_cache(self):
        warmer = Warmer(True)
        report = warmer.prewarm([1, 2, 4, 8, 16], warm_run=True)
        self.assertEqual(set(report.static_tuning), {1, 2, 4, 8, 16})
        warmer.prewarm([1, 2, 4, 8, 16], warm_run=True)
        self.assertEqual(len(warmer._model.created), 5)
        self.assertTrue(all(graph.calibrations == 1 for graph in warmer._model.created))

    def test_clear_rebuilds_and_calibrates_again(self):
        warmer = Warmer(True)
        warmer.prewarm([1, 8], warm_run=True)
        warmer._model.model_cache.clear()
        self.assertFalse(warmer._entries)
        warmer.prewarm([8], warm_run=True)
        self.assertEqual(len(warmer._model.created), 3)
        self.assertEqual(warmer._model.created[-1].calibrations, 1)

    def test_build_only_does_not_replay(self):
        warmer = Warmer(True)
        report = warmer.prewarm([1, 8])
        self.assertFalse(report.static_tuning)
        self.assertTrue(
            all(
                graph.calibrations == graph.runs == 0 for graph in warmer._model.created
            )
        )

    def test_dynamic_remains_dynamic(self):
        warmer = Warmer(False)
        report = warmer.prewarm([1], warm_run=True)
        self.assertFalse(report.static_tuning)
        self.assertEqual(warmer._model.created[0].runs, 1)
        self.assertEqual(warmer._model.created[0].calibrations, 0)

    def test_prewarm_exposes_no_tuning_override(self):
        import inspect

        self.assertNotIn("tune_static", inspect.signature(Warmer.prewarm).parameters)


ROOT = root


class EntryEnvironment(dict):
    def __init__(self, values):
        super().__init__(values)
        self.reads = []

    def get(self, key, default=None):
        self.reads.append(key)
        return super().get(key, default)


class SchedulingModeTests(unittest.TestCase):
    def load_policy(self, environment):
        spec = importlib.util.spec_from_file_location(
            "scheduling_under_test", ROOT / "python/blockrt/scheduling.py"
        )
        policy = importlib.util.module_from_spec(spec)
        with patch.object(os, "environ", environment):
            spec.loader.exec_module(policy)
        return policy

    def test_default_dynamic(self):
        environment = EntryEnvironment({})
        self.assertEqual(self.load_policy(environment).SCHEDULING_MODE, "dynamic")
        self.assertEqual(environment.reads, ["SCHEDULING_MODE"])

    def test_static_snapshot_does_not_follow_later_environment_changes(self):
        environment = EntryEnvironment({"SCHEDULING_MODE": "static"})
        policy = self.load_policy(environment)
        environment["SCHEDULING_MODE"] = "dynamic"
        self.assertEqual(policy.SCHEDULING_MODE, "static")
        self.assertEqual(environment.reads, ["SCHEDULING_MODE"])

    def test_invalid_mode_rejected(self):
        with self.assertRaisesRegex(ValueError, "SCHEDULING_MODE"):
            self.load_policy(EntryEnvironment({"SCHEDULING_MODE": "invalid"}))

    def test_model_and_runtime_expose_no_duplicate_mode_or_tuning_knobs(self):
        for path, class_name in [
            ("python/blockrt/runtime/__init__.py", "MegakernelRuntime"),
            ("python/blockrt/models/glm_5_2/glm5_2.py", "Glm52MegaKernel"),
        ]:
            tree = ast.parse((ROOT / path).read_text())
            cls = next(
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == class_name
            )
            init = next(
                node
                for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == "__init__"
            )
            parameters = {arg.arg for arg in init.args.args + init.args.kwonlyargs}
            self.assertFalse(parameters & {"scheduling_mode", "static_tuning"})


if __name__ == "__main__":
    unittest.main()
