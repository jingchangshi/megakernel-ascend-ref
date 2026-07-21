"""Base classes for deepseek v3."""

import os
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import torch
import torch.nn as nn

from blockrt import logger
from blockrt.models.deepseek_config import get_rank, get_world_size
from blockrt.models.deepseek_v3_2.model_args import ModelArgs
from blockrt.utils import get_profile_log_tensor

__all__ = [
    "blockrtModule",
]


class blockrtWeightsConverter:
    """blockrt weights converter"""

    def __init__(self, model_args: ModelArgs, num_devices: int):
        self.model_args = model_args
        self.num_devices = num_devices

    def dispatch(self, algorithm: Enum, weights: list[torch.Tensor]) -> Any:
        dispatch_method = getattr(self, f"convert_to_{algorithm.value}")
        return dispatch_method(weights)


class blockrtModule(nn.Module, ABC):
    """Base class for all blockrt modules.

    This class serves as an abstract base for implementing blockrt modules.
    All module classes should inherit from this class and implement their
    own forward method.
    """

    def __init__(
        self,
        op_name: str = "",
        golden_weights_dir: str = "",
        blockrt_weights_dir: str = "",
        layer_idx: int = 0,
        compute_kernel_type: str = "bf16",
        model_args: ModelArgs | None = None,
        num_devices: int = 8,
        device_id: int = 0,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initialize the operation.

        Args:
            op_name: Optional operation name. Defaults to class name.
            golden_weights_dir: Optional path to golden weights directory.
            blockrt_weights_path: Optional path to blockrt weights directory.
            layer_idx: Layer index.
            compute_kernel_type: Compute kernel type, bf16 by default; fp8 is also supported.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(*args, **kwargs)

        self.model_args = model_args if model_args is not None else ModelArgs()
        self.num_devices = num_devices
        self.device_id = device_id
        self.algorithm: Enum | None = None

        self.is_var_init = False
        self.is_blockrt_weights_init = False
        self.is_ref_weights_init = False

        self.profile_logs: torch.Tensor | None = None

        self.layer_idx = layer_idx

        self.flag_enable_blockrt = False

        if compute_kernel_type not in ["bf16", "fp8", "fp8mma"]:
            raise ValueError(
                f"Invalid compute kernel type: {compute_kernel_type}, \
                must be one of bf16, fp8, fp8mma."
            )
        self.compute_kernel_type = compute_kernel_type

        self.flag_enable_profiling_log = False
        self.flag_enable_external_profiling_log = False

        self.op_name = type(self).__name__ if op_name == "" else op_name
        self.profile_log_dir = "profile_logs"

        self.golden_weights_dir = golden_weights_dir
        self.blockrt_weights_dir = blockrt_weights_dir

        self.profile_logs = get_profile_log_tensor()

    def get_cache_vars(self) -> list[torch.Tensor]:
        return []

    def get_blockrt_weights_alias(self) -> list[str]:
        return list(self.blockrt_weights_alias())

    def get_ref_weights_alias(self) -> list[str]:
        return list(self.ref_weights_alias())

    def set_algorithm(self, algorithm: Enum) -> None:
        """Set the algorithm for the module.

        Args:
            algorithm: Algorithm.
        """
        self.algorithm = algorithm

    def register_weights(self, weights_config: dict[str, dict[str, Any]]) -> None:
        """Register weights configuration.

        Args:
            weights_config: Dictionary mapping weight names to their configurations.
        """
        self.weight_loader.register_weights(weights_config)

    def get_profile_log_path(self) -> str:
        """Get the path to the profile log file.

        Returns:
            Path to the profile log file.
        """
        return os.path.join(self.profile_log_dir, f"{self.op_name}.xlsx")

    def get_external_profile_log_path(self) -> str:
        """Get the path to the external profile log file.

        Returns:
            Path to the external profile log file.
        """
        return os.path.join(self.profile_log_dir, f"{self.op_name}.json")

    def world_size(self) -> int:
        """Get the world size.

        Returns:
            World size.
        """
        return int(get_world_size())

    def rank(self) -> int:
        """Get the rank.

        Returns:
            Rank.
        """
        return int(get_rank())

    @abstractmethod
    def golden_forward(self, *args: Any, **kwargs: Any) -> Any:
        """Golden forward pass.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Raises:
            NotImplementedError: This method must be implemented by subclasses.
        """
        del args, kwargs
        raise NotImplementedError("Golden forward not implemented")

    @abstractmethod
    def blockrt_forward(self, *args: Any, **kwargs: Any) -> Any:  # noqa: U100
        """blockrt forward method to be implemented by subclasses.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        """
        del args, kwargs
        raise NotImplementedError("blockrt forward not implemented")

    def enable_profiling_log(self, enable: bool = True) -> None:
        """Enable profiling log for this module and all submodules.

        Args:
            enable: Whether to enable profiling.
        """
        for module in self.modules():
            if isinstance(module, blockrtModule):
                logger.info(f"Enable profiling for {module.__class__.__name__}")
                module.flag_enable_profiling_log = enable

    def enable_external_profiling_log(self, enable: bool = True) -> None:
        """Enable external profiling log for this module and all submodules.

        Args:
            enable: Whether to enable external profiling.
        """
        for module in self.modules():
            if isinstance(module, blockrtModule):
                logger.info(f"Enable external profiling for {module.__class__.__name__}")
                module.flag_enable_external_profiling_log = enable

    def enable_blockrt(self, enable: bool = True) -> None:  # type: ignore
        for module in self.modules():
            if isinstance(module, blockrtModule):
                logger.info(f"Enable blockrt for {module.__class__.__name__}")
                module.flag_enable_blockrt = enable
                if enable:
                    module.to_blockrt_weights()


class SerializableblockrtModule(blockrtModule):
    """Serializable blockrt module."""

    def __init__(
        self, model_args: ModelArgs, device_id: int, num_devices: int, remove_selected: bool = False
    ):
        super().__init__(
            type(self).__name__, model_args=model_args, device_id=device_id, num_devices=num_devices
        )
        self.remove_selected = remove_selected

        self.exec_seq: list[blockrtModule] = []
        self.prefix_seq: list[str] = []
        self.suffix_seq: list[str] = []
        self.retain_weights_seq: list[bool] = []

    def get_cache_vars(self) -> list[torch.Tensor]:
        cache_vars = []
        for op in self.exec_seq:
            cache_vars.extend(op.get_cache_vars())
        return cache_vars

    def register_op(
        self, op: blockrtModule, prefix: str = "", suffix: str = "", retain_weights: bool = False
    ) -> None:
        self.exec_seq.append(op)
        self.prefix_seq.append(prefix)
        self.suffix_seq.append(suffix)
        self.retain_weights_seq.append(retain_weights)

    def get_blockrt_weights_alias(self) -> list[str]:
        weights_alias: list[str] = []
        for op in self.exec_seq:
            weights_alias.extend(op.get_blockrt_weights_alias())
        return weights_alias

    def get_ref_weights_alias(self) -> list[str]:
        weights_alias: list[str] = []
        for op in self.exec_seq:
            weights_alias.extend(op.get_ref_weights_alias())
        return weights_alias

    def get_weights_list(self) -> list[torch.Tensor]:
        weights = []
        for op in self.exec_seq:
            weights.extend(op.get_weights_list())
        return weights

    def device_sharding(self, raw_weights_map: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sharded_weights_map: dict[str, torch.Tensor] = {}
        for op in self.exec_seq:
            sharded_weights_map.update(op.device_sharding(raw_weights_map))
        return sharded_weights_map

    @property
    def blockrt_tensor_alias(self) -> list[str]:
        """Return blockrt tensor alias of the first sub-op (RMSNormProjxWqkvia)."""
        tensor_alias: list[str] = []
        for op in self.exec_seq:
            tensor_alias.extend(op.blockrt_weights_alias())
        return tensor_alias

    @property
    def ref_tensor_alias(self) -> list[str]:
        """Return reference tensor alias of the first sub-op (RMSNormProjxWqkvia)."""
        tensor_alias: list[str] = []
        for op in self.exec_seq:
            tensor_alias.extend(op.ref_weights_alias())
        return tensor_alias

    def init_blockrt_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        for op, prefix, suffix, retain_weights in zip(
            self.exec_seq, self.prefix_seq, self.suffix_seq, self.retain_weights_seq
        ):
            keys_to_remove = set()
            op_state_dict = {}
            for op_key in op.get_blockrt_weights_alias():
                original_key = f"{prefix}{op_key}{suffix}"
                op_state_dict[op_key] = state_dict[original_key]
                if self.remove_selected:
                    keys_to_remove.add(original_key)
            op.init_blockrt_weights(op_state_dict)
            if self.remove_selected and not retain_weights:
                for k in keys_to_remove:
                    del state_dict[k]

    def init_reference_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        for op in self.exec_seq:
            op.init_reference_weights(state_dict)

    def init_random_weights(self) -> None:
        for op in self.exec_seq:
            op.init_random_weights()

    def init_blockrt_vars(self, batch_size: int, seq_len: int) -> None:
        for op in self.exec_seq:
            op.init_blockrt_vars(batch_size, seq_len)

    def golden_forward(
        self,
        x: torch.Tensor,
        pe_cache: torch.Tensor,
        start_pos: int,
    ) -> Any:
        del x, pe_cache, start_pos
        raise NotImplementedError("Golden forward is not implemented")

    def blockrt_forward(
        self,
        x: torch.Tensor,
        pe_cache: torch.Tensor,
        start_pos: int,
    ) -> Any:
        del x, pe_cache, start_pos
        raise NotImplementedError("blockrt forward is not implemented")
