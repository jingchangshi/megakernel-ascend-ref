import builtins
import shmem as ash
import torch
import torch.distributed as dist


DEFAULT_SHMEM_SIZE = 1 << 30
DEFAULT_SHMEM_IP_PORT = "tcp://127.0.0.1:8666"
DEFAULT_SHMEM_ENGINE = ash.OpEngineType.MTE

# Singleton key stored on builtins — survives import path differences
# (from python.blockrt.dist.utils vs from blockrt.dist.utils)
_SHMEM_KEY = '_mk_shmem_ptr'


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
    mem_size = DEFAULT_SHMEM_SIZE,
    ip_port = DEFAULT_SHMEM_IP_PORT,
    engine_type = DEFAULT_SHMEM_ENGINE
):
    if not dist.is_initialized():
        raise RuntimeError(
            "torch.distributed is not initialized. "
            "Please call dist.init_process_group() before init_shemm()."
        )

    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")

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

    # 2. 确保当前设备正确绑定
    cur_dev = torch.npu.current_device()

    # 3. 创建共享 Tensor — 存到 builtins (全局唯一，不受导入路径影响)
    ptr = ash.aclshmem_create_tensor(
        [100 * 1024 * 1024],
        dtype=torch.bfloat16,
        device_id=cur_dev,
    )
    print(f"create shmem ptr {ptr.data_ptr():#x}", flush=True)
    if ptr is None:
        raise RuntimeError("[ERROR] aclshmem_create_tensor returned None, check your memory size or device state.")
    setattr(builtins, _SHMEM_KEY, ptr)

    print(f"init shemm success: {ptr.shape=}", flush=True)


def create_shmem_tensor():
    """Get the global shmem tensor.

    Stored on ``builtins`` so it works regardless of the import path used
    (``python.blockrt.dist.utils`` vs ``blockrt.dist.utils``).
    """
    ptr = getattr(builtins, _SHMEM_KEY, None)
    if ptr is None:
        raise RuntimeError(
            "shmem not initialized. Call init_shemm() first."
        )
    print(f"shmem ptr {ptr.data_ptr():#x}", flush=True)
    return ptr