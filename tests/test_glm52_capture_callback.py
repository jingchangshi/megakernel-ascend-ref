"""Check callback selection from the captured graph without importing TorchNPU."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "python/blockrt/models/glm_5_2/glm5_2.py"
tree = ast.parse(SOURCE.read_text())
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == "Glm52MegaKernel")
capture_method = next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
                      and n.name == "__capture")
namespace = {
    "ForwardBatchInfo": object,
    "torch": SimpleNamespace(Tensor=object),
    "_set_layer_id": lambda _: None,
    "_reset_layer_id": lambda _: None,
}
harness_class = ast.ClassDef(name="CaptureHarness", bases=[], keywords=[],
                            body=[capture_method], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[harness_class], type_ignores=[])),
             str(SOURCE), "exec"), namespace)
Harness = namespace["CaptureHarness"]


class Capture:
    def __init__(self, ops):
        self._nodes = [SimpleNamespace(op_name=op, inputs=[], outputs=[]) for op in ops]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def retain_output(self, output):
        pass

    def build(self, **kwargs):
        return SimpleNamespace(options=kwargs, op_names=["fused_op"], graph_id=17)


class CaptureCallbackTest(unittest.TestCase):
    def capture(self, ep_size, ops, world_rank=0):
        model = Harness()
        model.topology = SimpleNamespace(ep_size=ep_size, world_rank=world_rank)
        model.device_id = 0
        model._progress = lambda _: None
        model._prepare_runtime_weights = lambda: None
        self.dumps = []
        model._dump_dag_nodes_to_file = lambda *args, **kwargs: self.dumps.append((args, kwargs))
        model.model = SimpleNamespace(
            tp_rank=0,
            model_args=SimpleNamespace(n_routed_experts=256),
            model=lambda *args: object(),
            lm_head=lambda hidden: object(),
        )
        with patch.dict(namespace, {"DAGCapture": lambda: Capture(ops)}):
            return model._CaptureHarness__capture(None, None, None, None).options

    def test_only_global_rank_zero_writes_shared_profile_file(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                self.capture(4, ["moe_dispatch"], world_rank=rank)
                if rank == 0:
                    args, kwargs = self.dumps[0]
                    self.assertEqual(args[0], ["fused_op"])
                    self.assertEqual(kwargs["graph_id"], 17)
                    self.assertEqual(kwargs["filename"], "dag_nodes_target.txt")
                else:
                    self.assertEqual(self.dumps, [])

    def test_dense_only_graph_does_not_enable_skip_inactive(self):
        for ep_size in (1, 4):
            with self.subTest(ep_size=ep_size):
                kwargs = self.capture(ep_size, ["gather_v2", "matmulA5_fp8_transB"])
                self.assertEqual(kwargs["callback"], "libdefault_callback.so")
                self.assertEqual((kwargs["num_experts"], kwargs["skip_steps"]), (0, 0))

    def test_tp_routed_graph_keeps_skip_inactive_configuration(self):
        for op in ("tiled_grouped_matmul_gateup_w4a8",
                   "tiled_grouped_matmul_gateup_swiglu_w4a8",
                   "tiled_grouped_matmul_gateup_swiglu_ub_w4a8"):
            with self.subTest(op=op):
                kwargs = self.capture(1, [op])
                # Runtime still owns the fused-kernel callback fallback.
                self.assertEqual(kwargs["callback"], "libskip_inactive_callback.so")
                self.assertEqual((kwargs["num_experts"], kwargs["skip_steps"]), (256, 2))

    def test_ep_routed_graph_keeps_ordinary_dispatch(self):
        kwargs = self.capture(4, ["moe_dispatch", "tiled_grouped_matmul_gateup_w4a8"])
        self.assertEqual(kwargs["callback"], "libdefault_callback.so")
        self.assertEqual((kwargs["num_experts"], kwargs["skip_steps"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
