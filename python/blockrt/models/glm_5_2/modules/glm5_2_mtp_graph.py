"""DAG runner for the original GLM-5.2 MTP proposer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from typing import Any

import torch
import torch.nn as nn

from blockrt.constants import MEGA_KERNEL_DIR
from blockrt.models.glm_5_2.model_args import ForwardBatchInfo
from blockrt.models.glm_5_2.modules.glm5_2_mtp import (
    Glm52MTPDraftOutput,
    Glm52MTPProposer,
)
from blockrt.models.model_cache import ModelCache
from blockrt.runtime.tracer import DAGCapture
from blockrt.scheduling import moe_callback_options

_MASK64 = 0xFFFFFFFFFFFFFFFF
_GOLDEN = 0x9E3779B97F4A7C15


def _dump_dag_nodes_to_file(nodes, *, model_label: str, filename: str, tp_rank: int = 0, graph_id: int = 0) -> None:
    """Write captured DAG nodes to a fixed file under ``tools/profile/``.

    Mirror of ``Glm52MegaKernel._dump_dag_nodes_to_file`` — kept as a
    module-level function to avoid a circular import with ``glm5_2.py``.
    The ``# GRAPH_ID`` header records the C++ graph identity so the profile
    parser can correlate AICore/AICPU events to this model.

    ``nodes`` may be either a list of ``OpNode`` objects (pre-fusion) or
    a list of ``str`` op names (post-fusion from C++ ``Session.getOpNames()``).
    """
    import datetime
    import os

    profile_dir = os.environ.get(
        "MK_PROFILE_DIR",
        str(MEGA_KERNEL_DIR / "tools" / "profile"),
    )
    try:
        os.makedirs(profile_dir, exist_ok=True)
        dag_file = os.path.join(profile_dir, filename)
        with open(dag_file, "w", encoding="utf-8") as f:
            f.write(f"# MODEL={model_label}\n")
            f.write(f"# GRAPH_ID={int(graph_id)}\n")
            f.write(f"# TIMESTAMP={datetime.datetime.now().isoformat()}\n")
            f.write(f"# TP_RANK={tp_rank}\n")
            f.write(f"# NODE_COUNT={len(nodes)}\n")
            for op_id, node in enumerate(nodes):
                # Accept both OpNode objects (pre-fusion) and plain strings
                # (post-fusion from C++ Session.getOpNames()).
                if isinstance(node, str):
                    op_name = node
                    layer_id = ""
                    inputs_desc = ""
                    outputs_desc = ""
                else:
                    op_name = node.op_name
                    layer_id = node.layer_id
                    inputs_desc = str([(tuple(t.shape), str(t.dtype)) for t in node.inputs])
                    outputs_desc = str([(tuple(t.shape), str(t.dtype)) for t in node.outputs])
                f.write(
                    f"opId={op_id}\t"
                    f"op={op_name}\t"
                    f"layer_id={layer_id}\t"
                    f"inputs={inputs_desc}\t"
                    f"outputs={outputs_desc}\n"
                )
        print(
            f"[DAG dump] {model_label} DAG nodes ({len(nodes)} ops, "
            f"graph_id={int(graph_id)}) written to {dag_file}",
            flush=True,
        )
    except OSError as e:
        import sys
        print(
            f"[DAG dump] WARNING: failed to write {model_label} DAG nodes "
            f"file: {type(e).__name__}: {e}",
            file=sys.stderr, flush=True,
        )


def _mix(value: int, item: int) -> int:
    value ^= item + _GOLDEN + (value << 6) + (value >> 2)
    return value & _MASK64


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
        skip_steps: int | None = None,
        cache_capacity: int = 16,
    ) -> None:
        super().__init__()
        self.proposer = proposer
        self.device_id = (
            torch.npu.current_device() if device_id is None else device_id
        )
        self.num_experts = num_experts
        if skip_steps is None:
            fused_gateup = os.getenv("MK_GLM52_FUSED_GATEUP_SWIGLU", "1").strip().lower() not in {"0", "false", "off"}
            skip_steps = 1 if fused_gateup else 2
        self.skip_steps = skip_steps if num_experts else 0
        self.graph_cache = ModelCache(capacity=cache_capacity)
        self._outputs: dict[int, Glm52MTPDraftOutput] = {}
        self._draft_token_buffers: dict[int, torch.Tensor] = {}
        self._later_sample_indices: dict[int, torch.Tensor] = {}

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
            # These tensors cross the MegaKernel/SGLang ABI.  They are graph
            # outputs even when no later captured op consumes them, and their
            # eager storage must stay alive for SGLang's tree construction.
            # mtp_step == 1 emits hidden without sampling token ids.
            if num_spec_steps > 1:
                capture.retain_output(output.token_ids)
            capture.retain_output(output.final_hidden_states)
            if not getattr(self.proposer, "positions_are_metadata", False):
                capture.retain_output(output.final_positions)
            # Fused extend keeps metadata alive through the cached output;
            # graph-external raw positions must NOT enter retainedOutputIndices.
        #=============

        graph = capture.build(
            device_id=self.device_id,
            **moe_callback_options(self.num_experts, self.skip_steps),
        )
        if self.proposer.mtp_model.tp_rank == 0:
            # Use post-fusion op names from C++ Session (authoritative — matches
            # the opIds in profile events).  Fall back to pre-fusion capture._nodes
            # if the C++ binding is unavailable (older build).
            fused_names = graph.op_names
            dump_nodes = fused_names if fused_names else capture._nodes
            print("\n===== MTP DAG NODES (post-fusion) =====", flush=True)
            for op_id, item in enumerate(dump_nodes):
                op_name = item if isinstance(item, str) else item.op_name
                print(f"opId={op_id:<4} op={op_name:<40}", flush=True)
            print("===== END MTP DAG NODES =====\n", flush=True)
            _dump_dag_nodes_to_file(
                dump_nodes,
                model_label="DRAFT",
                filename="dag_nodes_draft.txt",
                tp_rank=self.proposer.mtp_model.tp_rank,
                graph_id=graph.graph_id,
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
        key = Glm52MTPGraphCacheKey(
            batch_size=token_indices_to_sample.numel(),
            first_num_tokens=input_ids.numel(),
            num_spec_steps=num_spec_steps,
            num_mtp_layers=self.proposer.mtp_model.num_mtp_layers,
            first_batch_info_hash=0,
            next_batch_infos_hash=len(next_batch_infos or ()),
            return_step_logits=return_step_logits,
        )
        key_hash = key.hash()
        batch_size = token_indices_to_sample.numel()

        draft_token_ids_tensor = self._draft_token_buffers.get(key_hash)
        later_sample_indices = self._later_sample_indices.get(key_hash)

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

        # Cached graphs bind external tensor addresses. Reuse the same input
        # buffers and update their contents in place between calls.
        graph = self.graph_cache.get_graph(key)
        if graph is None:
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
            self.graph_cache.insert_graph(key, graph)
            self._outputs[key_hash] = output
            torch.npu.synchronize()
            print("[forward]cached graph", flush=True)
        else:
            pass
            #print("[forward]use exist graph", flush=True)
        graph._run_with_static_tuning()
        # MegaKernel joins its private AICore stream back into the caller's
        # stream with a device-side completion event.  Consumers submitted by
        # SGLang therefore remain ordered without blocking the Python thread.
        return self._outputs[key_hash]


__all__ = [
    "Glm52MTPGraphCacheKey",
    "Glm52MTPGraphRunner",
]
