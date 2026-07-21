import shmem as ash
import torch
import torch.distributed as dist


DEFAULT_SHMEM_SIZE = 1 << 30
DEFAULT_SHMEM_IP_PORT = "tcp://127.0.0.1:8666"
DEFAULT_SHMEM_ENGINE = ash.OpEngineType.MTE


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

    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


def create_shmem_tensor(size, dtype, device_id):
    return ash.aclshmem_create_tensor(
        size,
        dtype=dtype,
        device_id=device_id,
    )