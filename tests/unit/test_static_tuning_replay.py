"""Exercise production tuning/cache lifecycle without loading the NPU runtime."""

import __future__
import ast
from pathlib import Path
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
tree = ast.parse((ROOT / "python/blockrt/runtime/__init__.py").read_text())
runtime = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MegakernelRuntime")
methods = [node for node in runtime.body if isinstance(node, ast.FunctionDef) and node.name in
           {"build", "run", "_warmup_static", "_run_with_static_tuning", "graph_id"}]
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="Runtime", bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])),
             str(ROOT / "python/blockrt/runtime/__init__.py"), "exec", flags=__future__.annotations.compiler_flag), namespace)


class Session:
    def __init__(self):
        self.calls = []
        self.failure = None

    def _warmup_static(self, stream):
        self.calls.append(("tune", stream))
        if self.failure:
            raise self.failure
        return dict(selected=False, baseline_ms=1.0, candidate_ms=1.1, samples=3)

    def run(self, stream):
        self.calls.append(("run", stream))

    def build(self):
        self.calls.append(("build",))

    def get_graph_id(self):
        return 1


def graph(static=True):
    owner = namespace["Runtime"]()
    owner._session = Session()
    owner._static_scheduling = static
    owner._static_tuning = None
    owner.device_id = 0
    owner._get_current_stream = lambda: 7
    return owner


class StaticTuningReplayTests(unittest.TestCase):
    def setUp(self):
        module = types.SimpleNamespace(make_timing_reducer=lambda graph_id: None)
        patcher = patch.dict("sys.modules", {"blockrt.runtime.static_tuning": module})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_first_replay_tunes_once_even_when_candidate_is_rejected(self):
        owner = graph()
        with patch("builtins.print"):
            owner._run_with_static_tuning()
            owner._run_with_static_tuning()
        self.assertEqual(owner._session.calls, [("tune", 7), ("run", 7), ("run", 7)])

    def test_dynamic_and_ordinary_replay_do_not_tune(self):
        for static, tuned in [(False, True), (True, False)]:
            owner = graph(static)
            if tuned:
                owner._run_with_static_tuning()
            else:
                owner.run()
            self.assertEqual(owner._session.calls, [("run", 7)])

    def test_explicit_warmup_and_separate_graphs_keep_independent_caches(self):
        first, second = graph(), graph()
        result = first._warmup_static()
        self.assertIs(first._warmup_static(), result)
        with patch("builtins.print"):
            first._run_with_static_tuning()
            second._run_with_static_tuning()
        self.assertEqual(first._session.calls, [("tune", 7), ("run", 7)])
        self.assertEqual(second._session.calls, [("tune", 7), ("run", 7)])

    def test_failed_tuning_does_not_publish_cache_or_launch_normal_replay(self):
        owner = graph()
        owner._session.failure = RuntimeError("failed sampling")
        with self.assertRaisesRegex(RuntimeError, "failed sampling"):
            owner._run_with_static_tuning()
        self.assertIsNone(owner._static_tuning)
        self.assertEqual(owner._session.calls, [("tune", 7)])

    def test_successful_rebuild_invalidates_tuning_without_running_inputs(self):
        owner = graph()
        owner._warmup_static()
        replacement = Session()
        owner._compile_and_register_kernels = lambda: None
        owner._extract_session_desc = lambda: None
        owner._validate_retained_output_addresses = lambda: None
        module = types.SimpleNamespace(create_session=lambda desc: replacement)
        with patch.dict("sys.modules", {"ascendmk_rt": module}), patch("builtins._mk_shmem_ptr", None, create=True):
            owner.build(types.SimpleNamespace(_nodes=[]))
        self.assertIsNone(owner._static_tuning)
        self.assertEqual(replacement.calls, [("build",)])
        with patch("builtins.print"):
            owner._run_with_static_tuning()
        self.assertEqual(replacement.calls, [("build",), ("tune", 7), ("run", 7)])


if __name__ == "__main__":
    unittest.main()
