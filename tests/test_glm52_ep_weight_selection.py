"""Host-only checks that EP weight selection precedes tensor reads."""

import json
import runpy
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


MODEL_DIR = Path(__file__).resolve().parents[1] / "python/blockrt/models/glm_5_2"
ExpertPartition = runpy.run_path(str(MODEL_DIR / "parallel.py"))["ExpertPartition"]


def load_weight_loader_class():
    fake_modules = {
        name: types.ModuleType(name)
        for name in (
            "torch_npu", "safetensors", "blockrt", "blockrt.models",
            "blockrt.models.glm_5_2",
            "blockrt.models.glm_5_2.model_args",
            "blockrt.models.glm_5_2.parallel",
        )
    }
    fake_modules["safetensors"].safe_open = None
    fake_modules["blockrt.models.glm_5_2.model_args"].ModelArgsGLM5 = object
    fake_modules["blockrt.models.glm_5_2.parallel"].ExpertPartition = ExpertPartition
    fake_modules["blockrt.models.glm_5_2.parallel"].ParallelTopology = runpy.run_path(
        str(MODEL_DIR / "parallel.py")
    )["ParallelTopology"]
    with patch.dict(sys.modules, fake_modules):
        return runpy.run_path(str(MODEL_DIR / "weight_loader.py"))["WeightLoader"]


WeightLoader = load_weight_loader_class()


class FakeReader:
    def __init__(self, tensors, reads):
        self._tensors = tensors
        self._reads = reads

    def keys(self):
        return self._tensors.keys()

    def get_tensor(self, key):
        self._reads.append(key)
        return self._tensors[key]


class EPWeightSelectionTest(unittest.TestCase):
    def setUp(self):
        self.keys = [
            f"model.layers.3.mlp.experts.{expert}.gate_proj.weight"
            for expert in (0, 63, 64, 127, 128, 255)
        ] + [
            "model.layers.3.mlp.gate.weight",
            "model.layers.3.mlp.shared_experts.up_proj.weight",
            "model.layers.4.mlp.experts.64.gate_proj.weight",
            "model.embed_tokens.weight",
        ]
        self.args = SimpleNamespace(num_hidden_layers=4, n_routed_experts=256)
        self.partition = ExpertPartition(256, 4, 1)
        self.expected = {
            "model.layers.3.mlp.experts.64.gate_proj.weight",
            "model.layers.3.mlp.experts.127.gate_proj.weight",
            "model.layers.3.mlp.gate.weight",
            "model.layers.3.mlp.shared_experts.up_proj.weight",
            "model.embed_tokens.weight",
        }

    def test_partition_covers_global_ids_without_overlap(self):
        partitions = [ExpertPartition(256, 4, rank) for rank in range(4)]
        self.assertEqual([(p.start, p.stop) for p in partitions],
                         [(0, 64), (64, 128), (128, 192), (192, 256)])
        self.assertEqual([p.local_id(p.start) for p in partitions], [0] * 4)
        self.assertEqual([p.local_id(p.stop - 1) for p in partitions], [63] * 4)
        self.assertEqual(ExpertPartition(256, 1, 0).local_count, 256)
        with self.assertRaises(ValueError):
            ExpertPartition(255, 4, 0)
        with self.assertRaises(ValueError):
            self.partition.local_id(0)

    def test_index_filters_before_reading_nonlocal_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "model-00001.safetensors"
            shard.touch()
            (Path(tmp) / WeightLoader.INDEX_FILE).write_text(json.dumps({
                "weight_map": {key: shard.name for key in self.keys}
            }))
            reads = []

            @contextmanager
            def fake_safe_open(path, **kwargs):
                yield FakeReader({key: key for key in self.keys}, reads)

            loader = WeightLoader(self.args, tmp)
            with patch.dict(WeightLoader._load_via_index.__globals__,
                            {"safe_open": fake_safe_open}):
                weights = loader._load_via_index(partition=self.partition)
            self.assertEqual(set(weights), self.expected)
            self.assertEqual(set(reads), self.expected)

    def test_no_index_fallback_filters_before_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "model.safetensors").touch()
            reads = []

            @contextmanager
            def fake_safe_open(path, **kwargs):
                yield FakeReader({key: key for key in self.keys}, reads)

            loader = WeightLoader(self.args, tmp)
            with patch.dict(WeightLoader._load_via_glob.__globals__,
                            {"safe_open": fake_safe_open}):
                weights = loader._load_via_glob(self.partition)
            self.assertEqual(set(weights), self.expected)
            self.assertEqual(set(reads), self.expected)

    def test_fusion_uses_local_axis_and_global_checkpoint_ids(self):
        prefix = "model.layers.3.mlp."
        tensors = {}
        for expert in range(4):
            key = prefix + f"experts.{expert}."
            for proj in ("gate_proj", "up_proj", "down_proj"):
                tensors[key + proj + ".weight"] = torch.full(
                    (64, 32), expert + 1, dtype=torch.uint8
                )
                tensors[key + proj + ".weight_scale"] = torch.full(
                    (64, 2), expert + 1, dtype=torch.uint8
                )
        shared = prefix + "shared_experts."
        for proj in ("gate_proj", "up_proj", "down_proj"):
            # Upstream shared experts use logical MXFP8 weights, not FP4 NZ.
            tensors[shared + proj + ".weight"] = torch.ones(64, 64).to(torch.float8_e4m3fn)
            tensors[shared + proj + ".weight_scale"] = torch.ones(64, 2)
        tensors[prefix + "gate.weight"] = torch.ones(4, 64, dtype=torch.bfloat16)
        args = SimpleNamespace(
            num_hidden_layers=4, first_k_dense_replace=3,
            n_routed_experts=4, hidden_size=64, moe_intermediate_size=64,
        )

        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "model-00001.safetensors"
            shard.touch()
            (Path(tmp) / WeightLoader.INDEX_FILE).write_text(json.dumps({
                "weight_map": {key: shard.name for key in tensors}
            }))
            reads = []

            @contextmanager
            def fake_safe_open(path, **kwargs):
                yield FakeReader(tensors, reads)

            npu_module = WeightLoader.load.__globals__["torch_npu"]
            with patch.dict(WeightLoader._load_via_index.__globals__,
                            {"safe_open": fake_safe_open}), \
                    patch.object(torch.Tensor, "npu", lambda self: self, create=True), \
                    patch.object(npu_module, "npu_format_cast", lambda x, *a, **k: x,
                                 create=True), \
                    patch.object(npu_module, "float4_e2m1fn_x2", torch.uint8,
                                 create=True):
                weights = WeightLoader(args, tmp).load(ep_size=2, ep_rank=1)
                ep_reads = reads.copy()
                reads.clear()
                ep1_weights = WeightLoader(args, tmp).load(ep_size=1, ep_rank=0)

        routed = prefix + "experts."
        self.assertEqual(tuple(weights[routed + "w13_weight"].shape), (2, 1, 8, 16, 32))
        self.assertEqual(tuple(weights[routed + "w2_weight"].shape), (2, 1, 4, 16, 32))
        self.assertEqual(weights[routed + "w13_weight"][0].flatten()[0].item(), 3)
        self.assertEqual(weights[routed + "w13_weight"][1].flatten()[0].item(), 4)
        self.assertEqual(weights[routed + "w2_weight"][0].flatten()[0].item(), 3)
        self.assertEqual(weights[routed + "w2_weight"][1].flatten()[0].item(), 4)
        self.assertEqual(tuple(weights[prefix + "gate.weight"].shape), (4, 64))
        self.assertIn(shared + "gate_up_proj.weight", weights)
        self.assertFalse(any(".experts.2." in key for key in weights))
        self.assertFalse(any(".experts.3." in key for key in weights))
        self.assertFalse(any(".experts.0." in key for key in ep_reads))
        self.assertFalse(any(".experts.1." in key for key in ep_reads))
        self.assertEqual(tuple(ep1_weights[routed + "w13_weight"].shape),
                         (4, 1, 8, 16, 32))
        self.assertEqual([ep1_weights[routed + "w13_weight"][i].flatten()[0].item()
                          for i in range(4)], [1, 2, 3, 4])
        self.assertEqual(set(reads), set(tensors))


if __name__ == "__main__":
    unittest.main()
