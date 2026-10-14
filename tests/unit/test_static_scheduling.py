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

    def test_target_and_mtp_capture_share_saved_moe_policy(self):
        for mode in ("dynamic", "static"):
            environment = EntryEnvironment({"SCHEDULING_MODE": mode})
            policy = self.load_policy(environment)
            environment["SCHEDULING_MODE"] = "invalid-after-entry"
            for path, class_name, method_name in [
                ("python/blockrt/models/glm_5_2/glm5_2.py", "Glm52MegaKernel", "__capture"),
                ("python/blockrt/models/glm_5_2/modules/glm5_2_mtp_graph.py", "Glm52MTPGraphRunner", "_capture"),
            ]:
                calls = []

                class Capture:
                    _nodes = []

                    def __enter__(self):
                        return self

                    def __exit__(self, *args):
                        pass

                    def retain_output(self, tensor):
                        pass

                    def build(self, **kwargs):
                        calls.append(kwargs)
                        return types.SimpleNamespace(op_names=[], graph_id=1)

                source = ast.parse((ROOT / path).read_text())
                cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == class_name)
                method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
                namespace = {
                    "moe_callback_options": policy.moe_callback_options,
                    "DAGCapture": Capture,
                    "torch": types.SimpleNamespace(tensor=lambda *a, **k: object()),
                    "_set_layer_id": lambda _: None,
                    "_reset_layer_id": lambda _: None,
                    "_dump_dag_nodes_to_file": lambda *a, **k: None,
                }
                exec(compile(ast.Module(body=[method], type_ignores=[]), path, "exec",
                             flags=__future__.annotations.compiler_flag), namespace)
                output = types.SimpleNamespace(token_ids=0, final_hidden_states=0, final_positions=0)
                owner = types.SimpleNamespace(
                    device_id=0, num_experts=256, skip_steps=2,
                    _prepare_runtime_weights=lambda: None,
                    _dump_dag_nodes_to_file=lambda *a, **k: None,
                    model=types.SimpleNamespace(model=lambda *args: 0, lm_head=lambda x: x,
                                                tp_rank=0,
                                                model_args=types.SimpleNamespace(n_routed_experts=256)),
                    proposer=lambda **kwargs: output,
                )
                owner.proposer.mtp_model = types.SimpleNamespace(tp_rank=0)
                position = types.SimpleNamespace(dtype=0, device=0)
                with self.subTest(mode=mode, capture=class_name):
                    if method_name == "__capture":
                        namespace[method_name](owner, None, None, position, None)
                    else:
                        namespace[method_name](owner, None, None, position, None, None,
                                               2, None, None, None, False)
                    self.assertEqual(len(calls), 1)
                    expected = policy.moe_callback_options(256)
                    for key, value in expected.items():
                        self.assertEqual(calls[0][key], value)
                    self.assertNotIn("enable_static_fusion", calls[0])
            self.assertEqual(environment.reads, ["SCHEDULING_MODE"])

    def test_invalid_mode_rejected(self):
        for mode in ("invalid", "static_fusion"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "SCHEDULING_MODE"):
                self.load_policy(EntryEnvironment({"SCHEDULING_MODE": mode}))

    def test_runtime_modes_select_mutually_exclusive_transports(self):
        path = ROOT / "python/blockrt/runtime/__init__.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegakernelRuntime")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        for mode, static, fusion in [("dynamic", False, True),
                                    ("static", True, False)]:
            environment = EntryEnvironment({"SCHEDULING_MODE": mode})
            policy = self.load_policy(environment)
            namespace = {"Path": Path, "os": os, "PROJECT_ROOT": ROOT,
                         "SCHEDULING_MODE": policy.SCHEDULING_MODE}
            exec(compile(ast.Module(body=[init], type_ignores=[]), str(path), "exec",
                         flags=__future__.annotations.compiler_flag), namespace)
            owner = types.SimpleNamespace(_find_so=lambda name: name)
            cache = types.SimpleNamespace(GlobalKernelCache=lambda path: object())
            environment["SCHEDULING_MODE"] = "changed-after-startup"
            with self.subTest(mode=mode), patch.object(os, "environ", environment), \
                    patch.dict(sys.modules, {"blockrt.runtime.compiler.cache": cache}):
                namespace["__init__"](owner)
                self.assertEqual(owner._static_scheduling, static)
                self.assertEqual(owner._enable_static_fusion, fusion)
                self.assertEqual(owner._lib_so_path, "" if static else "libdefault_callback.so")
                self.assertEqual(environment.reads.count("SCHEDULING_MODE"), 1)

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
            self.assertFalse(parameters & {"scheduling_mode", "static_tuning", "enable_static_fusion"})


class StaticProfileTests(unittest.TestCase):
    def test_platform_clock_and_legacy_a3_captures(self):
        import tempfile

        spec = importlib.util.spec_from_file_location(
            "static_profile_converter", ROOT / "tools/profile/static_to_json.py"
        )
        converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(converter)
        for frequency in (None, 50, 1000):
            with self.subTest(clock=frequency), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                raw = root / "raw_profile_aicore_static_test.data"
                clock = frequency or 50
                raw.write_text(f"X aic_op 0_0 5678 0 2000000 {clock * 2}\n")
                (root / "static_ops_test.txt").write_text("operator\n")
                if frequency:
                    (root / "static_clock_test.txt").write_text(str(frequency))
                with patch("builtins.print"):
                    trace = converter.convert(raw)
                self.assertEqual(trace["metadata"]["clock_mhz"], clock)
                self.assertEqual(trace["metadata"]["elapsed_us"], 2.0)
                self.assertEqual(trace["traceEvents"][0]["dur"], 2.0)
                self.assertEqual(trace["traceEvents"][0]["ts"], 0.0)


if __name__ == "__main__":
    unittest.main()
