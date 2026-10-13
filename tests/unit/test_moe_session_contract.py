"""Exercise production session assembly without loading an Ascend device."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[2] / "python/blockrt/runtime/__init__.py"
tree = ast.parse(SOURCE.read_text())
runtime_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "MegakernelRuntime")
method = next(n for n in runtime_class.body if isinstance(n, ast.FunctionDef)
              and n.name == "_assemble_session_desc")
namespace = {"Any": object, "_get_aicore_count": lambda _: 32}
exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), namespace)


def node(name, lanes):
    return SimpleNamespace(
        op_name=name, attrs={"num_experts": 256, "expert_tile_count": lanes},
        make_session_op_desc=lambda _: object(),
    )


class TestMoeSessionContract(unittest.TestCase):
    def assemble(self, nodes):
        runtime = SimpleNamespace(
            _nodes=nodes, _tensor_map={}, _retained_outputs={},
            _released_tensor_ids=set(), _mega_home="unused",
            _lib_so_path="libskip_inactive_callback.so", device_id=0,
            _num_experts=256, _skip_steps=2, _enable_static_fusion=False,
            _static_scheduling=False,
            _find_so=lambda name: name,
        )
        factory = lambda: SimpleNamespace(retainedOutputIndices=[], moeExpertsPerTile=1)
        with patch.dict(sys.modules, {"ascendmk_rt": SimpleNamespace(SessionDesc=factory)}):
            return namespace["_assemble_session_desc"](runtime, [], [], [])

    def test_independent_down_lanes_use_normal_dispatch(self):
        for up in ("tiled_grouped_matmul_gateup_w4a8",
                   "tiled_grouped_matmul_gateup_swiglu_w4a8"):
            # Equal counts still have different runtime task ownership.
            for lanes in (8, 32):
                with self.subTest(up=up, lanes=lanes):
                    desc = self.assemble([
                        node(up, lanes), node("tiled_grouped_matmul_down_nsplit_w4a8", 32)
                    ])
                    self.assertEqual(desc.numExperts, 0)
                    self.assertEqual(desc.skipSteps, 0)
                    self.assertEqual(desc.callbackLibPath, "libdefault_callback.so")
                    self.assertEqual(desc.moeExpertsPerTile, 1)
                    self.assertEqual(len(desc.ops), 2)

    def test_original_expert_lanes_keep_skip_callback(self):
        desc = self.assemble([
            node("tiled_grouped_matmul_gateup_w4a8", 8),
            node("tiled_grouped_matmul_down_w4a8", 8),
        ])
        self.assertEqual(desc.numExperts, 256)
        self.assertEqual(desc.skipSteps, 2)
        self.assertEqual(desc.moeExpertsPerTile, 8)
        self.assertEqual(desc.callbackLibPath, "libskip_inactive_callback.so")

    def test_ub_epilogues_use_independent_dispatch(self):
        for name in ("tiled_grouped_matmul_gateup_swiglu_ub_w4a8",
                     "tiled_grouped_matmul_finalize_ub_w4a8"):
            fused = node(name, 32)
            fused.attrs = {"num_experts": 256, "fused_tile_count": 32}
            with self.subTest(name=name):
                desc = self.assemble([node("tiled_grouped_matmul_gateup_w4a8", 8), fused])
                self.assertEqual(desc.numExperts, 0)
                self.assertEqual(desc.callbackLibPath, "libdefault_callback.so")

    def test_unmarked_incompatible_expert_lanes_still_fail(self):
        with self.assertRaisesRegex(RuntimeError, r"got \[8, 32\]"):
            self.assemble([
                node("tiled_grouped_matmul_gateup_w4a8", 8),
                node("tiled_grouped_matmul_down_w4a8", 32),
            ])


if __name__ == "__main__":
    unittest.main()
