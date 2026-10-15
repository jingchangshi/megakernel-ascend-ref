"""Host coordination for once-per-graph static queue calibration."""

import builtins


def make_timing_reducer(graph_id):
    """Return a slowest-rank scorer for the existing SHMEM TP world.

    Store traffic stays outside the timed device replay and uses no NPU
    collective/stream. Subgroup TP must supply a matching coordination world
    before it can use this path; silently reducing over unrelated DP ranks
    could hang when different batches build different graphs.
    """
    world_size = getattr(builtins, "_mk_shmem_world_size", 1)
    if world_size <= 1:
        return None

    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() != world_size:
        raise RuntimeError("Static TP tuning requires the SHMEM world to match torch.distributed")
    rank = dist.get_rank()
    if rank != getattr(builtins, "_mk_shmem_rank", rank):
        raise RuntimeError("Static TP tuning requires matching SHMEM and distributed ranks")
    store = dist.distributed_c10d._get_default_store()
    # Separate retries/rebuilds from a previous attempt's timing keys. All
    # participating ranks must tune the same graph in the same order.
    prefix = f"mk_static_tune/{graph_id}"
    attempt = store.add(f"{prefix}/attempt/{rank}", 1)
    store = dist.PrefixStore(f"{prefix}/{attempt}", store)
    trial = 0

    def reduce_timing(elapsed):
        nonlocal trial
        key = str(trial)
        trial += 1
        store.set(f"{key}/{rank}", repr(elapsed))
        if rank == 0:
            maximum = max(float(store.get(f"{key}/{peer}")) for peer in range(world_size))
            store.set(f"{key}/max", repr(maximum))
        return float(store.get(f"{key}/max"))

    return reduce_timing
