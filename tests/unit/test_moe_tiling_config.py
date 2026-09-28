"""CPU-only tests for the shared MoE tiling configuration."""
import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "python/blockrt/ops/ascendc/moe_tiling.py"
spec = importlib.util.spec_from_file_location("moe_tiling_config", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestMoeTilingConfig(unittest.TestCase):
    def test_fused_down_preserves_full_core_waves(self):
        for tokens in (8, 16, 32):
            self.assertEqual(module.fused_down_tile_n(tokens, 6144, 256), 512)
        for tokens in (1, 2, 3, 4, 5, 6, 7):
            self.assertEqual(module.fused_down_tile_n(tokens, 6144, 256), 256)
        self.assertEqual(module.fused_down_tile_n(8, 6208, 256), 256)
        self.assertEqual(module.fused_down_tile_n(8, 6144, 320), 256)
        # Selection is derived from resources, not a particular model width.
        self.assertEqual(module.fused_down_tile_n(4, 4096, 128), 512)
        for args in ((0, 6144, 256), (8, 0, 256), (8, 6144, 0), (8, 6144, 256, 0)):
            with self.assertRaises(ValueError):
                module.fused_down_tile_n(*args)

    def test_lane_count_is_batch_independent(self):
        # The lane count must not depend on the captured batch shape, so
        # every routed op in a graph (including the mixed extend/decode
        # steps of the fused MTP draft) agrees on one session-wide value.
        self.assertEqual(module.expert_tile_count(8), 8)
        self.assertEqual(module.expert_tile_count(16), 16)
        self.assertEqual(module.expert_tile_count(256), 32)
        self.assertEqual(module.expert_tile_count(512), 32)

    def test_invalid_configuration(self):
        for args in ((0,), (256, 0)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    module.expert_tile_count(*args)

    def test_runtime_striping_is_complete_and_balanced(self):
        for active in (1, 8, 31, 32, 33, 64, 255):
            tile_count = module.expert_tile_count(256)
            assignments = [list(range(tile, active, tile_count))
                           for tile in range(tile_count)]
            flattened = [expert for tile in assignments for expert in tile]
            self.assertEqual(sorted(flattened), list(range(active)))
            work = [len(tile) for tile in assignments]
            self.assertLessEqual(max(work) - min(work), 1)


if __name__ == "__main__":
    unittest.main()
