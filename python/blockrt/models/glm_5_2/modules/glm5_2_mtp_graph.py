"""DAG runner for the original GLM-5.2 MTP proposer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import torch
import torch.nn as nn

from blockrt.models.glm_5_2.model_args import ForwardBatchInfo
from blockrt.models.glm_5_2.modules.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPProposer,
)
from blockrt.models.model_cache import ModelCache
from blockrt.runtime.tracer import DAGCapture
# from blockrt.models.glm_5_2.modules.check_aten import MTPDAGGapAudit

_MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN = 0x9E3779B97F4A7C15


def _mix(value: int, item: int) -> int:
    value ^= item + _GOLDEN + (value << 6) + (value >> 2)
    return value & _MASK64


# def _mix_shape(value: int, tensor: torch.Tensor | None) -> int:
#     if tensor is None:
#         return _mix(value, 0)
#     value = _mix(value, tensor.ndim)
#     for size in tensor.shape:
#         value = _mix(value, int(size))
#     return value


# def _batch_info_shape_hash(batch_info: ForwardBatchInfo) -> int:
#     value = 0
#     value = _mix(value, int(batch_info.num_blocks))
#     value = _mix(value, int(batch_info.num_tokens))
#     value = _mix(value, int(batch_info.mask_type))
#     for tensor in (
#         batch_info.block_tables,
#         batch_info.slot_mapping,
#         batch_info.kv_seq_len,
#         batch_info.q_seq_len,
#         batch_info.mla_cos_cache,
#         batch_info.mla_sin_cache,
#     ):
#         value = _mix_shape(value, tensor)
#     return value


# def _collect_tensor_ptrs(value: Any) -> tuple[int, ...]:
#     if isinstance(value, torch.Tensor):
#         return (value.data_ptr(),)
#     if isinstance(value, (list, tuple)):
#         result: list[int] = []
#         for item in value:
#             result.extend(_collect_tensor_ptrs(item))
#         return tuple(result)
#     if is_dataclass(value) and not isinstance(value, type):
#         result = []
#         for field in fields(value):
#             result.extend(_collect_tensor_ptrs(getattr(value, field.name)))
#         return tuple(result)
#     return ()


@dataclass(frozen=True)
class Glm52MTPGraphCacheKey:
    batch_size: int
    first_num_tokens: int
    num_spec_steps: int
    num_mtp_layers: int
    first_batch_info_hash: int
    next_batch_infos_hash: int
    return_step_logits: bool

    def hash(self) -> int:
        value = 0
        for item in (
            self.batch_size,
            self.first_num_tokens,
            self.num_spec_steps,
            self.num_mtp_layers,
            self.first_batch_info_hash,
            self.next_batch_infos_hash,
            int(self.return_step_logits),
        ):
            value = _mix(value, int(item))
        return value


class Glm52MTPGraphRunner(nn.Module):
    """Run ``Glm52MTPProposer`` through DAGCapture and ModelCache."""

    def __init__(
        self,
        proposer: Glm52MTPProposer,
        *,
        device_id: int | None = None,
        num_experts: int = 256,
        skip_steps: int = 2,
        cache_capacity: int = 16,
    ) -> None:
        super().__init__()
        self.proposer = proposer
        self.device_id = (
            torch.npu.current_device() if device_id is None else device_id
        )
        self.num_experts = num_experts
        self.skip_steps = skip_steps if num_experts else 0
        self.graph_cache = ModelCache(capacity=cache_capacity)
        self._outputs: dict[int, Glm52MTPDraftOutput] = {}
        self._address_signatures: dict[int, tuple[int, ...]] = {}
        self._draft_token_buffers: dict[int, torch.Tensor] = {}
        self._later_sample_indices: dict[int, torch.Tensor] = {}
        self._position_one_buffers: dict[int, torch.Tensor] = {}
        self._position_zero: torch.Tensor |None =None

    # def _make_key(
    #     self,
    #     first_batch_info: ForwardBatchInfo,
    #     input_ids: torch.Tensor,
    #     token_indices_to_sample: torch.Tensor,
    #     num_spec_steps: int,
    #     next_batch_infos: Sequence[ForwardBatchInfo] | None,
    #     return_step_logits: bool,
    # ) -> Glm52MTPGraphCacheKey:
    #     next_hash = 0
    #     for batch_info in next_batch_infos or ():
    #         next_hash = _mix(next_hash, _batch_info_shape_hash(batch_info))
    #     return Glm52MTPGraphCacheKey(
    #         batch_size=token_indices_to_sample.numel(),
    #         first_num_tokens=input_ids.numel(),
    #         num_spec_steps=num_spec_steps,
    #         num_mtp_layers=self.proposer.mtp_model.num_mtp_layers,
    #         first_batch_info_hash=_batch_info_shape_hash(first_batch_info),
    #         next_batch_infos_hash=next_hash,
    #         return_step_logits=return_step_logits,
    #     )

    # @staticmethod
    # def _make_address_signature(
    #     first_batch_info: ForwardBatchInfo,
    #     input_ids: torch.Tensor,
    #     positions: torch.Tensor,
    #     target_hidden_states: torch.Tensor,
    #     token_indices_to_sample: torch.Tensor,
    #     next_batch_infos: Sequence[ForwardBatchInfo] | None,
    # ) -> tuple[int, ...]:
    #     return _collect_tensor_ptrs(
    #         (
    #             first_batch_info,
    #             input_ids,
    #             positions,
    #             target_hidden_states,
    #             token_indices_to_sample,
    #             tuple(next_batch_infos or ()),
    #         )
    #     )

    def _capture(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        next_batch_infos: Sequence[ForwardBatchInfo] | None,
        draft_token_ids_tensor: torch.Tensor,
        later_sample_indices: torch.Tensor | None,
        return_step_logits: bool,
    ) -> tuple[Any, Glm52MTPDraftOutput]:
        position_zero = torch.tensor(0,dtype=positions.dtype,device=positions.device)
        #=========
        # with MTPDAGGapAudit():
        #==========
        with DAGCapture() as capture:
            output = self.proposer(
                first_batch_info=first_batch_info,
                input_ids=input_ids,
                positions=positions,
                target_hidden_states=target_hidden_states,
                token_indices_to_sample=token_indices_to_sample,
                num_spec_steps=num_spec_steps,
                next_batch_infos=next_batch_infos,
                draft_token_ids_tensor = draft_token_ids_tensor,
                later_sample_indices = later_sample_indices,
                position_zero = position_zero,
                return_step_logits=return_step_logits,
                )
        #=============

        print("\n===== MTP DAG NODES =====", flush=True)
        for op_id, node in enumerate(capture._nodes):
            print(
                f"opId={op_id:<4} "
                f"op={node.op_name:<40} "
                f"inputs={[(tuple(t.shape), t.dtype) for t in node.inputs]} "
                f"outputs={[(tuple(t.shape),t.dtype) for t in node.outputs]}",
                flush=True,
            )

        print("===== END MTP DAG NODES =====\n", flush=True)

        #=============
        graph = capture.build(
            device_id=self.device_id,
            callback="libskip_inactive_callback.so",
            num_experts=self.num_experts,
            skip_steps=self.skip_steps,
        )
        return graph, output

    def forward(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        *,
        next_batch_infos: Sequence[ForwardBatchInfo] | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        # key = self._make_key(
        #     first_batch_info,
        #     input_ids,
        #     token_indices_to_sample,
        #     num_spec_steps,
        #     next_batch_infos,
        #     return_step_logits,
        # )
        key = Glm52MTPGraphCacheKey(
            batch_size = 1,
            first_num_tokens = 1,
            num_spec_steps = 1,
            num_mtp_layers = 1,
            first_batch_info_hash = 1,
            next_batch_infos_hash = 1,
            return_step_logits=False
            )
        key_hash = key.hash()
        batch_size = token_indices_to_sample.numel()

        draft_token_ids_tensor = self._draft_token_buffers.get(key_hash)
        later_sample_indices = self._later_sample_indices.get(key_hash)
        position_one = self._position_one_buffers.get(key_hash)

        if draft_token_ids_tensor is None:
            draft_token_ids_tensor = torch.empty(
                (num_spec_steps, batch_size),
                dtype=torch.int,
                device=input_ids.device,
            )
            self._draft_token_buffers[key_hash] = draft_token_ids_tensor

        if num_spec_steps > 1 and later_sample_indices is None:
            later_sample_indices = torch.arange(
                batch_size,
                dtype=torch.int64,
                device=input_ids.device,
            )
            self._later_sample_indices[key_hash] = later_sample_indices

        if position_one is None:
            position_one = torch.ones(
                (),
                dtype=positions.dtype,
                device=positions.device,
            )
            self._position_one_buffers[key_hash] = position_one

        # address_signature = self._make_address_signature(
        #     first_batch_info,
        #     input_ids,
        #     positions,
        #     target_hidden_states,
        #     token_indices_to_sample,
        #     next_batch_infos,
        # )

        graph = self.graph_cache.get_graph(key)
        # if (
        #     graph is None
        #     or self._address_signatures.get(key_hash) != address_signature
        # ):
        graph, output = self._capture(
            first_batch_info,
            input_ids,
            positions,
            target_hidden_states,
            token_indices_to_sample,
            num_spec_steps,
            next_batch_infos,
            draft_token_ids_tensor,
            later_sample_indices,
            return_step_logits,
        )
        # position_one,
        self.graph_cache.insert_graph(key, graph)
        self._outputs[key_hash] = output
        # self._address_signatures[key_hash] = address_signature
        torch.npu.synchronize()

        graph.run()
        return self._outputs[key_hash]


__all__ = [
    "Glm52MTPGraphCacheKey",
    "Glm52MTPGraphRunner",
]
