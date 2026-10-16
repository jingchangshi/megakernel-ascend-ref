"""CPU-only coverage of the tuning scorer, without importing the NPU runtime."""

import builtins
import importlib.util
from pathlib import Path
import threading
import types
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / "python/blockrt/runtime/static_tuning.py"
spec = importlib.util.spec_from_file_location("static_tuning_coordination", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Store:
    def __init__(self):
        self.values = {}
        self.changed = threading.Condition()

    def add(self, key, value):
        with self.changed:
            result = self.values.get(key, 0) + value
            self.values[key] = result
            return result

    def set(self, key, value):
        with self.changed:
            self.values[key] = value
            self.changed.notify_all()

    def get(self, key):
        with self.changed:
            if not self.changed.wait_for(lambda: key in self.values, timeout=5):
                raise RuntimeError(f"missing coordination key: {key}")
            return self.values[key]


class PrefixStore:
    def __init__(self, prefix, store):
        self.prefix = prefix + "/"
        self.store = store

    def set(self, key, value):
        self.store.set(self.prefix + key, value)

    def get(self, key):
        return self.store.get(self.prefix + key)


class CoordinationTests(unittest.TestCase):
    def test_single_rank_needs_no_distributed_store(self):
        with patch.object(builtins, "_mk_shmem_world_size", 1, create=True):
            self.assertIsNone(module.make_timing_reducer(1))

    def test_ranks_share_maximum_for_each_trial_and_retry(self):
        store = Store()
        local = threading.local()
        dist = types.ModuleType("torch.distributed")
        dist.is_initialized = lambda: True
        dist.get_world_size = lambda: 2
        dist.get_rank = lambda: local.rank
        dist.PrefixStore = PrefixStore
        dist.distributed_c10d = types.SimpleNamespace(_get_default_store=lambda: store)
        torch = types.ModuleType("torch")
        torch.distributed = dist
        reducers = []
        # Construct callbacks sequentially; the rank itself is captured by
        # each callback, as it would be in separate worker processes.
        with patch.dict("sys.modules", {"torch": torch, "torch.distributed": dist}), \
             patch.object(builtins, "_mk_shmem_world_size", 2, create=True):
            for attempt in range(2):
                reducers.clear()
                for rank in range(2):
                    local.rank = rank
                    with patch.object(builtins, "_mk_shmem_rank", rank, create=True):
                        reducers.append(module.make_timing_reducer(7))
                results, errors = [[], []], []

                def worker(rank):
                    try:
                        for value in ([1, 7] if rank == 0 else [4, 2]):
                            results[rank].append(reducers[rank](value + attempt * 10))
                    except Exception as error:
                        errors.append(error)

                threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)
                self.assertFalse(any(thread.is_alive() for thread in threads))
                self.assertEqual(errors, [])
                self.assertEqual(results, [[4 + attempt * 10, 7 + attempt * 10]] * 2)

    def test_rejects_unrelated_distributed_world(self):
        dist = types.ModuleType("torch.distributed")
        dist.is_initialized = lambda: True
        dist.get_world_size = lambda: 8
        torch = types.ModuleType("torch")
        torch.distributed = dist
        with patch.dict("sys.modules", {"torch": torch, "torch.distributed": dist}), \
             patch.object(builtins, "_mk_shmem_world_size", 2, create=True):
            with self.assertRaisesRegex(RuntimeError, "SHMEM world"):
                module.make_timing_reducer(1)


if __name__ == "__main__":
    unittest.main()
