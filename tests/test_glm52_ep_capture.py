"""Host capture contract checks; these do not execute NPU communication."""

import runpy
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "python/blockrt/models/glm_5_2"
OPS = ROOT / "python/blockrt/ops/ascendc"


class Capture:
    def __init__(self):
        self.nodes = []

    def record(self, node):
        self.nodes.append(node)
        return node.outputs[0] if len(node.outputs) == 1 else tuple(node.outputs)


class Node:
    @staticmethod
    def from_capture(**kwargs):
        return SimpleNamespace(**kwargs)


def load_capture_code(ctx):
    names = [
        "blockrt", "blockrt.constants", "blockrt.opnode", "blockrt.opnode.kernel",
        "blockrt.opnode.types", "blockrt.ops", "blockrt.ops.registry",
        "blockrt.ops.ascendc", "blockrt.models", "blockrt.models.glm_5_2",
        "blockrt.ops.ascendc.moe_tiling", "ascendmk_rt",
        "blockrt.models.glm_5_2.model_args", "blockrt.models.glm_5_2.parallel",
        "blockrt.models.glm_5_2.modules.glm5_2_attention",
        "blockrt.models.glm_5_2.layernorm", "blockrt.models.glm_5_2.linear",
        "blockrt.models.glm_5_2.quant_linear", "blockrt.models.glm_5_2.moe",
        "blockrt.models.glm_5_2.communicator", "blockrt.models.glm_5_2.activation",
        "blockrt.models.glm_5_2.elementwise",
    ]
    modules = {name: types.ModuleType(name) for name in names}
    modules["blockrt.constants"].kernel_object_path = lambda name: name + ".o"
    modules["blockrt.opnode"].OpNode = Node
    modules["blockrt.opnode.kernel"].KernelBundle = lambda **kw: SimpleNamespace(**kw)
    modules["blockrt.opnode.types"].KernelType = SimpleNamespace(AscendC_VEC=1, AscendC_MIX=2)
    modules["blockrt.opnode.types"].OpType = SimpleNamespace(
        UNKNOWN=0, MoeInitRouting=1, GROUPEDMATMULW4A8=2, SWIGLU_GROUP_QUANT=3
    )
    modules["blockrt.ops.registry"]._get_capture_context = lambda: ctx
    modules["blockrt.ops.registry"]._set_layer_id = lambda value: value
    modules["blockrt.ops.registry"]._reset_layer_id = lambda value: None
    modules["blockrt.ops.ascendc"].blockrt_ops = SimpleNamespace()
    modules["ascendmk_rt"].TENSOR_DUMP_ENABLED = False
    modules["blockrt.ops.ascendc.moe_tiling"].__dict__.update(
        runpy.run_path(str(OPS / "moe_tiling.py"))
    )
    modules["blockrt.models.glm_5_2.model_args"].ModelArgsGLM5 = object
    modules["blockrt.models.glm_5_2.model_args"].ForwardBatchInfo = object
    modules["blockrt.models.glm_5_2.parallel"].ExpertPartition = runpy.run_path(
        str(MODEL / "parallel.py")
    )["ExpertPartition"]
    for name, attrs in {
        "modules.glm5_2_attention": ["Glm52Attention"],
        "layernorm": ["RMSNorm"], "linear": ["Linear", "GateLinear"],
        "quant_linear": ["W4A8Linear"], "communicator": ["AllReduce"],
        "elementwise": ["Add", "Cumsum", "Abs", "CompactActiveExperts"],
    }.items():
        for attr in attrs:
            setattr(modules["blockrt.models.glm_5_2." + name], attr, nn.Identity)
    with patch.dict(sys.modules, modules), patch.object(
        torch.library, "impl_abstract", lambda *a, **k: lambda fn: fn
    ):
        comm = runpy.run_path(str(OPS / "moe_ep.py"))
        init = runpy.run_path(str(OPS / "moe_init_routing.py"))["_impl_moe_init_routing"]
        sort = runpy.run_path(str(OPS / "moe_sort_expertidx_and_token_count.py"))[
            "_impl_moe_sort_expertidx_and_token_count"
        ]
        for filename, name in (
            ("grouped_matmul_w4a8", "grouped_matmul_w4a8"),
            ("grouped_matmul_w4a8_swiglu_quant", "grouped_matmul_w4a8_swiglu_quant"),
            ("grouped_matmul_w4a8_finalize", "grouped_matmul_w4a8_finalize"),
            ("swiglu_group_quant", "swiglu_group_quant"),
        ):
            comm["_impl_" + name] = runpy.run_path(
                str(OPS / (filename + ".py")),
                run_name="blockrt.ops.ascendc." + filename,
            )["_impl_" + name]
        finalize = runpy.run_path(str(OPS / "moe_finalize_routing_v2.py"))[
            "_impl_moe_finalize_routing_v2"
        ]
        moe = runpy.run_path(str(MODEL / "moe.py"))
        modules["blockrt.models.glm_5_2.moe"].__dict__.update(moe)

        modules["blockrt.models.glm_5_2.quant_linear"].__dict__.update(
            runpy.run_path(str(MODEL / "quant_linear.py"))
        )
        modules["blockrt.models.glm_5_2.activation"].SwigluGroupQuant = runpy.run_path(
            str(MODEL / "activation.py")
        )["SwigluGroupQuant"]
        layer = runpy.run_path(str(MODEL / "glm5_2_layer.py"))
    return comm, init, sort, finalize, layer["Glm52MoEExpert"]


class EPCaptureTest(unittest.TestCase):
    def setUp(self):
        self.ctx = Capture()
        self.comm, self.init, self.sort, self.finalize, self.expert_class = load_capture_code(self.ctx)

    def test_comm_shapes_attrs_and_invalid_contracts(self):
        matrix = self.comm["_impl_moe_metadata_exchange"](
            torch.empty(256, dtype=torch.int64), 2, 4
        )
        recv = self.comm["_impl_moe_dispatch"](
            torch.empty(16, 64, dtype=torch.float8_e4m3fn),
            torch.empty(16, 1, 2, dtype=torch.float8_e8m0fnu), matrix, 2, 4,
        )
        returned = self.comm["_impl_moe_combine"](
            torch.empty(64, 64, dtype=torch.bfloat16), matrix, 2, 4
        )
        self.assertEqual(tuple(matrix.shape), (256, 4))
        self.assertEqual([tuple(x.shape) for x in recv], [(64, 64), (64, 1, 2), (64,), (65,)])
        self.assertEqual(tuple(returned.shape), (16, 64))
        self.assertEqual([n.op_name for n in self.ctx.nodes],
                         ["moe_metadata_exchange", "moe_dispatch", "moe_combine"])
        self.assertTrue(all(n.attrs == {"rank": 2, "rank_size": 4,
                                        "global_expert_num": 256} for n in self.ctx.nodes))
        with self.assertRaises(ValueError):
            self.comm["_impl_moe_dispatch"](
                torch.empty(16, 64, dtype=torch.uint8),
                torch.empty(16, 1, 2, dtype=torch.uint8), matrix, 2, 4,
            )
        with self.assertRaises(ValueError):
            self.comm["_impl_moe_metadata_exchange"](torch.empty(255, dtype=torch.int64), 2, 4)

    def test_dispatch_and_combine_reject_transposed_cumsum(self):
        # Use different E/P dimensions so an accidental axis swap is visible.
        matrix = torch.empty(4, 8, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "global_experts, rank_size"):
            self.comm["_impl_moe_dispatch"](
                torch.empty(32, 64, dtype=torch.float8_e4m3fn),
                torch.empty(32, 1, 2, dtype=torch.float8_e8m0fnu), matrix, 2, 4,
            )
        with self.assertRaisesRegex(ValueError, "global_experts, rank_size"):
            self.comm["_impl_moe_combine"](
                torch.empty(128, 64, dtype=torch.bfloat16), matrix, 2, 4,
            )

    def test_expert_forward_routes_global_then_computes_local_then_returns(self):
        ops = torch.ops.mk_ascendc
        handlers = {
            "moe_sort_expertidx_and_token_count": self.sort,
            "moe_init_routing": self.init,
            "moe_finalize_routing_v2": self.finalize,
            **{name: self.comm["_impl_" + name] for name in
               ("moe_metadata_exchange", "moe_dispatch", "moe_combine",
                "grouped_matmul_w4a8", "grouped_matmul_w4a8_swiglu_quant",
                "grouped_matmul_w4a8_finalize", "swiglu_group_quant")},
        }
        args = SimpleNamespace(n_routed_experts=8, hidden_size=64,
                               moe_intermediate_size=64, num_experts_per_tok=2,
                               routed_scaling_factor=2.5)
        for ep_size, ep_rank, total_experts in ((4, 1, 8), (4, 2, 256), (1, 0, 8)):
            with self.subTest(ep_size=ep_size, experts=total_experts):
                args.n_routed_experts = total_experts
                self.ctx.nodes.clear()
                with torch.device("meta"):
                    model = self.expert_class(args, ep_size=ep_size, ep_rank=ep_rank)
                    x = torch.empty(2, 64, dtype=torch.bfloat16)
                    ids = torch.empty(2, 2, dtype=torch.int32)
                    weights = torch.empty(2, 2, dtype=torch.float32)
                    shared = torch.empty(2, 64, dtype=torch.bfloat16)
                # Finalize's scratch allocation is irrelevant to this host
                # graph check; supply meta scratch before entering forward.
                model.finalize_routing.skip2 = torch.empty(0, 64, device="meta")
                model.finalize_routing.bias = torch.empty(0, 64, device="meta")
                model.finalize_routing.user_ws = torch.empty(1, device="meta")
                patches = [patch.object(ops, name, fn, create=True)
                           for name, fn in handlers.items()]
                for p in patches:
                    p.start()
                try:
                    with patch.dict(sys.modules, {
                        "ascendmk_rt": SimpleNamespace(TENSOR_DUMP_ENABLED=False),
                    }):
                        out = model(x, weights, ids, skip1=shared)
                finally:
                    for p in reversed(patches):
                        p.stop()
                nodes = {n.op_name: n for n in self.ctx.nodes}
                self.assertEqual(tuple(out.shape), (2, 64))
                self.assertEqual(model.w13_weight.shape[0], total_experts // ep_size)
                if ep_size > 1:
                    up = nodes["tiled_grouped_matmul_gateup_w4a8"]
                    down = nodes["tiled_grouped_matmul_down_w4a8"]
                    final = nodes["moe_finalize_routing_v2"]
                    self.assertFalse(model.fuse_gateup_swiglu)
                    self.assertFalse(model.fuse_down_finalize)
                    self.assertIs(final.inputs[2], shared)
                    self.assertIs(final.inputs[5], weights)
                    self.assertIs(final.inputs[6], ids)
                    self.assertEqual(final.attrs["round_routed_before_skip"], 1)
                    dispatch, combine = nodes["moe_dispatch"], nodes["moe_combine"]
                    self.assertEqual(tuple(dispatch.inputs[2].shape), (total_experts, ep_size))
                    self.assertIs(dispatch.inputs[2], combine.inputs[1])
                    self.assertIs(up.inputs[0], dispatch.outputs[0])
                    self.assertIs(up.inputs[2], dispatch.outputs[2])
                    self.assertIs(up.inputs[3], dispatch.outputs[1])
                    self.assertIs(up.inputs[5], dispatch.outputs[3])
                    self.assertIs(up.inputs[6], dispatch.outputs[2])
                    self.assertIs(down.inputs[5], dispatch.outputs[3])
                    self.assertEqual(len(up.inputs), 7)
                    self.assertEqual(up.attrs["num_experts"], total_experts // ep_size)
                    self.assertEqual(up.attrs["expert_tile_count"], min(total_experts // ep_size, 32))
                    self.assertIs(combine.inputs[0], down.outputs[0])
                    self.assertIs(final.inputs[0], combine.outputs[0])
                    self.assertEqual(tuple(up.outputs[0].shape), (16, 128))
                else:
                    self.assertNotIn("moe_dispatch", nodes)
                    self.assertTrue(model.fuse_gateup_swiglu)
                    self.assertTrue(model.fuse_down_finalize)
                    up = nodes["tiled_grouped_matmul_gateup_swiglu_ub_w4a8"]
                    final = nodes["tiled_grouped_matmul_finalize_ub_w4a8"]
                    self.assertIs(final.inputs[0], up.outputs[1])
                    self.assertIs(final.inputs[8], ids)
                    self.assertIs(final.inputs[9], weights)
                    self.assertIs(final.inputs[10], shared)
                    self.assertIs(out, final.outputs[1])


if __name__ == "__main__":
    unittest.main()
