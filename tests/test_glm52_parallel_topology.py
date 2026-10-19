"""Host-only checks for the first GLM 5.2 EP/TP process layouts."""

import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist


PARALLEL_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "python/blockrt/models/glm_5_2/parallel.py"
)
ParallelTopology = runpy.run_path(str(PARALLEL_SOURCE))["ParallelTopology"]
MODEL_DIR = PARALLEL_SOURCE.parent
ParallelLinear = runpy.run_path(str(MODEL_DIR / "linear.py"))["ParallelLinear"]
AllReduce = runpy.run_path(str(MODEL_DIR / "communicator.py"))["AllReduce"]


class ParallelTopologyTest(unittest.TestCase):
    def test_ep4_tp1_uses_world_rank_as_ep_rank(self):
        for world_rank in range(4):
            topology = ParallelTopology(ep_size=4, tp_size=1, world_rank=world_rank)
            self.assertEqual(topology.world_size, 4)
            self.assertEqual(topology.ep_rank, world_rank)
            self.assertEqual(topology.tp_rank, 0)

    def test_existing_ep1_tp2_maps_world_rank_to_tp_rank(self):
        for world_rank in range(2):
            topology = ParallelTopology.from_coords(
                ep_size=1, ep_rank=0, tp_size=2, tp_rank=world_rank
            )
            self.assertEqual(topology.world_rank, world_rank)
            self.assertEqual(topology.tp_rank, world_rank)

    def test_invalid_and_unimplemented_layouts_fail_before_initialization(self):
        with self.assertRaises(ValueError):
            ParallelTopology(ep_size=4, tp_size=1, world_rank=4)
        with self.assertRaises(ValueError):
            ParallelTopology.from_coords(
                ep_size=4, ep_rank=4, tp_size=1, tp_rank=0
            )
        with self.assertRaises(NotImplementedError):
            ParallelTopology(ep_size=4, tp_size=2, world_rank=0)

    def test_ep4_tp1_keeps_full_lm_head_and_skips_tp_reduce(self):
        with patch.object(dist, "get_world_size", return_value=4):
            head = ParallelLinear(16, 64, "col", tp_size=1, tp_rank=0)
            reduce = AllReduce(tp_size=1)
        self.assertEqual(tuple(head.weight.shape), (64, 16))
        x = torch.ones(2, 16)
        self.assertIs(reduce(x), x)

    def test_ep1_tp2_keeps_existing_lm_head_partition(self):
        with patch.object(dist, "get_world_size", return_value=2):
            head = ParallelLinear(16, 64, "col", tp_size=2, tp_rank=1)
            reduce = AllReduce(tp_size=2)
        self.assertEqual(tuple(head.weight.shape), (32, 16))
        self.assertEqual(reduce.tp_size, 2)

    def test_tp1_2_4_8_preserve_positional_tile_parameter_and_legacy_attributes(self):
        for size in (1, 2, 4, 8):
            for rank in range(size):
                with self.subTest(size=size, rank=rank), \
                        patch.object(dist, "get_world_size", return_value=size), \
                        patch.object(dist, "get_rank", return_value=rank), \
                        patch.object(dist, "is_initialized", return_value=True):
                    # Fifth positional argument is still upstream's total_tiles.
                    head = ParallelLinear(16, 64, "col", torch.bfloat16, 7)
                    reduce = AllReduce()
                    self.assertEqual((head.rank, head.world_size), (rank, size))
                    self.assertEqual((reduce.rank, reduce.world_size), (rank, size))
                    calls = []
                    def matmul(x, w, peers, tiles):
                        calls.append((peers, tiles))
                        return x.new_empty((x.shape[0], w.shape[0]))
                    with patch.object(torch.ops.mk_ascendc, "matmul_colmajor", matmul, create=True), \
                            patch.object(torch.ops.mk_ascendc, "all_gather",
                                         lambda x, dim: torch.cat([x] * size, dim=dim), create=True):
                        result = head(torch.empty(2, 16))
                    self.assertEqual(calls, [(size, 7)])
                    self.assertEqual(tuple(result.shape), (2, 64))


if __name__ == "__main__":
    unittest.main()
