"""CPU-only tests for the shared MoE tiling configuration."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / "python/blockrt/ops/ascendc/moe_tiling.py"
spec = importlib.util.spec_from_file_location("moe_tiling_config", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestMoeTilingConfig(unittest.TestCase):
    def test_default_groups_two_experts(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(module.experts_per_tile(256), 2)
            self.assertEqual(module.experts_per_tile(1), 1)

    def test_group_width_and_shared_expert_clamp(self):
        with patch.dict(os.environ, {"MK_MOE_EXPERTS_PER_TILE": "4"}):
            self.assertEqual(module.experts_per_tile(256), 4)
            self.assertEqual(module.experts_per_tile(7), 4)
            self.assertEqual(module.experts_per_tile(1), 1)

    def test_invalid_configuration(self):
        for value in ("0", "-1", "2.5", "abc", ""):
            with self.subTest(value=value), patch.dict(os.environ, {"MK_MOE_EXPERTS_PER_TILE": value}):
                with self.assertRaises(ValueError):
                    module.experts_per_tile(256)


if __name__ == "__main__":
    unittest.main()
