"""CPU-only tests for the shared MoE tiling configuration."""
import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "python/blockrt/ops/ascendc/moe_tiling.py"
spec = importlib.util.spec_from_file_location("moe_tiling_config", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestMoeTilingConfig(unittest.TestCase):
    def test_auto_grouping_uses_one_wave(self):
        self.assertEqual(module.experts_per_tile(256, 8), 1)
        self.assertEqual(module.experts_per_tile(256, 64), 2)
        self.assertEqual(module.experts_per_tile(256, 65), 3)
        self.assertEqual(module.experts_per_tile(16, 64), 1)

    def test_invalid_configuration(self):
        for args in ((0, 64), (256, 0), (256, 64, 0)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    module.experts_per_tile(*args)


if __name__ == "__main__":
    unittest.main()
