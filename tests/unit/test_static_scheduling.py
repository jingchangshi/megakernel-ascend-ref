"""Scheduling policy and graph-cache contracts without loading the NPU runtime."""

import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses resolve annotations through sys.modules during import.
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


class Tensor:
    """Only shape/numel are needed to construct a cache key."""

    def __init__(self, count):
        self.shape = (count,)

    def numel(self):
        return self.shape[0]


class SchedulingModeTests(unittest.TestCase):
    def load_policy(self, values):
        with patch.dict(os.environ, values, clear=True):
            return load_module("scheduling_under_test", "python/blockrt/scheduling.py")

    def test_default_dynamic_and_moe_callback(self):
        policy = self.load_policy({})
        self.assertEqual(policy.SCHEDULING_MODE, "dynamic")
        self.assertEqual(policy.moe_callback_options(256, 3), {
            "callback": "libskip_inactive_callback.so", "num_experts": 256, "skip_steps": 3,
        })
        self.assertEqual(policy.moe_callback_options(0)["skip_steps"], 0)

    def test_static_snapshot_uses_fixed_tiles_without_callback(self):
        policy = self.load_policy({"SCHEDULING_MODE": "static"})
        with patch.dict(os.environ, {"SCHEDULING_MODE": "dynamic"}):
            self.assertEqual(policy.SCHEDULING_MODE, "static")
            self.assertEqual(policy.moe_callback_options(256), {
                "callback": None, "num_experts": 0, "skip_steps": 0,
            })

    def test_invalid_mode_rejected(self):
        for mode in ("invalid", "static_fusion", ""):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "SCHEDULING_MODE"):
                self.load_policy({"SCHEDULING_MODE": mode})


class GraphCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(Tensor=Tensor)}):
            cls.cachemod = load_module("cache_under_test", "python/blockrt/models/model_cache.py")

    def test_batch_inferred_from_request_lengths_and_explicit_override(self):
        compute = self.cachemod.compute_graph_cache_key
        batch = types.SimpleNamespace(q_seq_len=Tensor(4), num_blocks=8, mask_type=1)
        key = compute(batch, Tensor(12))
        self.assertEqual((key.batch_size, key.seq_len, key.num_tokens), (4, 3, 12))
        self.assertEqual((key.num_blocks, key.mask_type), (8, 1))
        explicit = compute(batch, Tensor(12), batch_size=2, seq_len=5)
        self.assertEqual((explicit.batch_size, explicit.seq_len, explicit.num_tokens), (2, 5, 10))
        batch.batch_size = 3
        self.assertEqual(compute(batch, Tensor(12)).batch_size, 3)

    def test_input_only_fallback_and_distinct_shapes(self):
        compute = self.cachemod.compute_graph_cache_key
        self.assertEqual(compute(None, Tensor(8)), self.cachemod.GraphCacheKey(
            batch_size=1, seq_len=8, num_tokens=8,
        ))
        keys = [compute(None, batch_size=bs, seq_len=1) for bs in (1, 2, 4, 8, 16)]
        self.assertEqual(len({key.hash() for key in keys}), len(keys))
        cache = self.cachemod.ModelCache()
        graphs = [object() for _ in keys]
        for key, graph in zip(keys, graphs):
            cache.insert_graph(key, graph)
        for key, graph in zip(keys, graphs):
            self.assertIs(cache.get_graph(key), graph)

    def test_eviction_and_clear_invalidate_owner_side_state(self):
        keys = [self.cachemod.GraphCacheKey(batch_size=bs) for bs in (1, 2, 4)]
        cache = self.cachemod.ModelCache(capacity=2)
        side_state = {}
        cache.set_evict_callback(lambda key: side_state.pop(key))
        for key in keys:
            graph = object()
            side_state[key.hash()] = graph
            cache.insert_graph(key, graph)
        self.assertIsNone(cache.get_graph(keys[0]))
        self.assertEqual(set(side_state), {key.hash() for key in keys[1:]})
        cache.clear()
        self.assertFalse(side_state)
        self.assertTrue(all(cache.get_graph(key) is None for key in keys))


if __name__ == "__main__":
    unittest.main()
