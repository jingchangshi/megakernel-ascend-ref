import builtins
import socket
import shmem as ash
import torch
import torch.distributed as dist


DEFAULT_SHMEM_BUFFER_BYTES = 1024 * 1024 * 1024
ACLSHMEM_HEAP_ALIGNMENT_BYTES = 1 << 30
DEFAULT_SHMEM_IP_PORT = "tcp://127.0.0.1:9456"
DEFAULT_SHMEM_ENGINE = ash.OpEngineType.MTE

# Singleton key stored on builtins — survives import path differences
# (from python.blockrt.dist.utils vs from blockrt.dist.utils)
_SHMEM_KEY = '_mk_shmem_ptr'
_SHMEM_PORT_STORE_KEY = '_mk_shmem_ip_port'


def _get_available_ip_port() -> str:
    """Select an available loopback port for the shmem bootstrap service."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"tcp://127.0.0.1:{port}"


def _resolve_shmem_ip_port() -> str:
    """Choose one shmem endpoint and make it visible to every rank."""
    store = dist.distributed_c10d._get_default_store()
    if dist.get_rank() == 0:
        resolved_ip_port = _get_available_ip_port()
        store.set(_SHMEM_PORT_STORE_KEY, resolved_ip_port.encode("utf-8"))
    else:
        resolved_ip_port = store.get(_SHMEM_PORT_STORE_KEY).decode("utf-8")
    return resolved_ip_port


def shard_local(
    tensor: torch.Tensor,
    world_size: int,
    dim: int,
    rank: int,
) -> torch.Tensor:
    """TP partition: return the *rank*-th slice of *tensor* along *dim*."""
    tensor_dim = tensor.shape[dim]
    if tensor_dim % world_size != 0:
        raise ValueError(
            f"dim {dim} ({tensor_dim}) not divisible by world_size ({world_size})"
        )
    slice_size = tensor_dim // world_size
    return tensor.split(slice_size, dim=dim)[rank]

def init_shemm(
    rank,
    world_size,
    mem_size = None,
    ip_port = DEFAULT_SHMEM_IP_PORT,
    engine_type = DEFAULT_SHMEM_ENGINE,
    *,
    buffer_bytes = DEFAULT_SHMEM_BUFFER_BYTES,
):
    if not dist.is_initialized():
        raise RuntimeError(
            "torch.distributed is not initialized. "
            "Please call dist.init_process_group() before init_shemm()."
        )

    if ip_port is None or ip_port == DEFAULT_SHMEM_IP_PORT:
        ip_port = _resolve_shmem_ip_port()

    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")

    if mem_size is None:
        mem_size = (
            (buffer_bytes + ACLSHMEM_HEAP_ALIGNMENT_BYTES - 1)
            // ACLSHMEM_HEAP_ALIGNMENT_BYTES
            * ACLSHMEM_HEAP_ALIGNMENT_BYTES
        )
    if mem_size < buffer_bytes:
        raise ValueError(
            f"shmem heap ({mem_size} bytes) is smaller than the symmetric "
            f"buffer ({buffer_bytes} bytes)"
        )

    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    attributes.local_mem_size = mem_size
    attributes.ip_port = ip_port
    attributes.option_attr.data_op_engine_type = engine_type

    # 1. 先初始化，必须确保 ret == 0 才能继续
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError(f"[ERROR] aclshmem_init failed with code {ret}")
    print(f"rank:{rank} init shemm success", flush=True)

    shmem_tensor = create_shmem_tensor(buffer_bytes)
    setattr(builtins, _SHMEM_KEY, shmem_tensor)
    # Static queue calibration uses this same TP world for host-only scoring.
    setattr(builtins, "_mk_shmem_world_size", int(world_size))
    setattr(builtins, "_mk_shmem_rank", int(rank))


def create_shmem_tensor(buffer_bytes=DEFAULT_SHMEM_BUFFER_BYTES):
    """Get the global shmem tensor (singleton).

    On first call allocates the requested shmem buffer and caches it on
    ``builtins`` so that all subsequent callers reuse the same buffer.
    """
    cached = getattr(builtins, _SHMEM_KEY, None)
    if cached is not None:
        cached_bytes = cached.numel() * cached.element_size()
        if cached_bytes < buffer_bytes:
            raise ValueError(
                f"existing shmem buffer ({cached_bytes} bytes) is smaller than "
                f"requested capacity ({buffer_bytes} bytes); size it before graph capture"
            )
        return cached
    cur_dev = torch.npu.current_device()
    dtype = torch.bfloat16
    element_size = torch.empty((), dtype=dtype).element_size()
    if buffer_bytes <= 0 or buffer_bytes % element_size != 0:
        raise ValueError("shmem buffer size must be a positive dtype-aligned byte count")
    ptr = ash.aclshmem_create_tensor(
        [buffer_bytes // element_size], dtype=dtype, device_id=cur_dev,
    )
    if ptr is None:
        raise RuntimeError(
            "shmem not initialized. Call init_shemm() first."
        )
    setattr(builtins, _SHMEM_KEY, ptr)
    ptr.zero_()
    print(f"shmem ptr {ptr.data_ptr():#x} (zeroed)", flush=True)
    return ptr
