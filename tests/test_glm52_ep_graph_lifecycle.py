"""Check multi-graph replay and prewarm entry points without importing TorchNPU."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "python/blockrt/models/glm_5_2/glm5_2.py"
tree = ast.parse(SOURCE.read_text())
model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Glm52MegaKernel")
methods = [n for n in model.body if isinstance(n, ast.FunctionDef) and n.name in
           {"forward", "attach_prewarmer", "build_graph_for", "_maybe_lazy_prewarm"}]
namespace = {
    "ForwardBatchInfo": object,
    "compute_graph_cache_key": lambda info, ids: SimpleNamespace(hash=lambda: info.key),
    "torch": SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None)),
}
cls = ast.ClassDef(name="Glm52MegaKernel", bases=[], keywords=[], body=methods, decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Harness = namespace["Glm52MegaKernel"]


class EPGraphLifecycleTest(unittest.TestCase):
    def make_model(self, ep_size):
        model = Harness()
        model.topology = SimpleNamespace(ep_size=ep_size)
        model._graph_outputs = {}
        model._prewarmer = None
        model._hit_logged_keys = set()
        model._lazy_prewarm_done = False
        model._progress = lambda message: None
        self.captures, self.inserts, self.runs = [], [], []
        graphs = {}

        def capture(info, *args):
            self.captures.append(info.key)
            model.outs, model.last_hidden_states = object(), object()
            return SimpleNamespace(run=lambda: self.runs.append(info.key))

        def insert(key, graph):
            self.inserts.append(key.hash())
            graphs[key.hash()] = graph

        model._Glm52MegaKernel__capture = capture
        model.model_cache = SimpleNamespace(
            insert_graph=insert,
            get_graph=lambda key: graphs.get(key.hash()),
        )
        return model

    @patch.dict(os.environ, {"MK_PREWARM_BATCH_SIZES": ""})
    def test_ep_and_tp_replay_a_b_a_with_matching_outputs(self):
        for ep_size in (1, 4):
            with self.subTest(ep_size=ep_size):
                model = self.make_model(ep_size)
                output_a = model.forward(SimpleNamespace(key=10), None, None, None)
                hidden_a = model.last_hidden_states
                graph_a = model._last_graph
                output_b = model.forward(SimpleNamespace(key=20), None, None, None)
                replay_a = model.forward(SimpleNamespace(key=10), None, None, None)
                self.assertIsNot(output_a, output_b)
                self.assertIs(replay_a, output_a)
                self.assertIs(model.last_hidden_states, hidden_a)
                self.assertIs(model._last_graph, graph_a)
                self.assertEqual(self.captures, [10, 20])
                self.assertEqual(self.inserts, [10, 20])
                self.assertEqual(self.runs, [10, 20, 10])

    def test_ep_and_tp_explicit_prewarmer_syncs_before_replay(self):
        for ep_size in (1, 4):
            with self.subTest(ep_size=ep_size):
                model = self.make_model(ep_size)
                graph, _ = model.build_graph_for(SimpleNamespace(key=10), None, None)
                events = []
                prewarmer = SimpleNamespace(
                    sync_inputs=lambda key, *args: events.append(("sync", key)),
                )
                graph.run = lambda: events.append(("run", 10))
                model.attach_prewarmer(prewarmer)
                model.forward(SimpleNamespace(key=10), None, None, None)
                self.assertIs(model._prewarmer, prewarmer)
                self.assertEqual(events, [("sync", 10), ("run", 10)])

    @patch.dict(os.environ, {"MK_PREWARM_BATCH_SIZES": "8,16", "MK_PREWARM_MIN_FREE_MB": "4096"})
    def test_ep_and_tp_lazy_prewarm_keeps_mainline_build_only_behavior(self):
        for ep_size in (1, 4):
            with self.subTest(ep_size=ep_size):
                model = self.make_model(ep_size)
                calls = []

                def make_prewarmer(owner, info, template_num_tokens):
                    calls.append((owner, template_num_tokens))
                    return SimpleNamespace(
                        tokens_per_request=1,
                        prewarm=lambda sizes, **options: calls.append((sizes, options)) or
                        SimpleNamespace(summary=lambda: "built"),
                    )

                module = SimpleNamespace(
                    Glm52GraphPrewarmer=make_prewarmer,
                    parse_batch_size_spec=lambda spec: [int(n) for n in spec.split(",")],
                )
                with patch.dict("sys.modules", {"blockrt.models.glm_5_2.prewarm": module}):
                    for _ in range(2):
                        model._maybe_lazy_prewarm(SimpleNamespace(key=10), SimpleNamespace(shape=(8,)))
                self.assertTrue(model._lazy_prewarm_done)
                self.assertIsNotNone(model._prewarmer)
                self.assertEqual(calls, [(model, 8), ([16], {"warm_run": False, "min_free_mb": 4096})])


if __name__ == "__main__":
    unittest.main()
