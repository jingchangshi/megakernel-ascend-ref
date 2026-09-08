import os

import torch
import torch.nn as nn
from dataclasses import dataclass, replace
from collections.abc import Callable, Sequence

from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.models.glm_5_2.layernorm import RMSNorm
from blockrt.models.glm_5_2.glm5_2_layer import Glm52DecoderLayer
from blockrt.models.glm_5_2.linear import Linear, ParallelLinear
from blockrt.ops.registry import _get_capture_context
ops = torch.ops.mk_ascendc

@dataclass
class Glm52MTPDraftOutput:
    """Outputs of an autoregressive multi-step MTP proposal.

    ``token_ids`` is laid out as ``[batch, num_spec_steps]``.  The recurrent
    hidden state and positions are ready to seed a following MTP invocation.
    ``first_topk_indices`` is the index result computed by step 0 and reused by
    every later step.
    """

    token_ids: torch.Tensor
    final_hidden_states: torch.Tensor
    final_positions: torch.Tensor
    first_topk_indices: torch.Tensor | None
    step_logits: tuple[torch.Tensor, ...] | None = None # [bs, vocab_size]
    # Selected extend hidden paired with token_ids[:, 0]. SGLang keeps its
    # original single-seed relay intact even when it also carries a full chain.
    first_hidden_states: torch.Tensor | None = None


class Glm52MTPSharedHead(nn.Module):
    """Per-MTP-layer final norm and vocabulary head.

    GLM MTP checkpoints store these parameters below
    ``model.layers.{mtp_layer}.shared_head``.  The vocabulary head is kept
    separate from the target model LM head because some checkpoints provide
    a dedicated tensor for it.
    """

    def __init__(self, model_args: ModelArgsGLM5):
        super().__init__()
        self.norm = RMSNorm(
            model_args.hidden_size,
            model_args.rms_norm_eps,
            dtype=torch.bfloat16,
        )
        self.head = ParallelLinear(
            model_args.hidden_size,
            model_args.vocab_size,
            "col",
        )

    def normalize(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized, _ = self.norm(hidden_states)
        return normalized

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.head(self.normalize(hidden_states))


class Glm52MTPDecoderLayer(nn.Module):
    def __init__(
        self,
        model_args: ModelArgsGLM5,
        layer_id: int,
        tp_size: int = 1,
        tp_rank: int = 0,
    ):
        super().__init__()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.enorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)
        self.hnorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)
        self.eh_proj = Linear(2 * model_args.hidden_size, model_args.hidden_size, quantized=False)

        self.mtp_block = Glm52DecoderLayer(
            model_args, is_moe_layer=True, layer_id=layer_id,
            prefix=f"model.layers.{layer_id}",
            tp_size=tp_size, tp_rank=tp_rank,
        )

        self.shared_head = Glm52MTPSharedHead(model_args)

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        positions: torch.Tensor,
        token_hidden: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        position_zero: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
        force_reuse_topk: bool | None = None,
        mask_position_zero: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if token_hidden.shape != previous_hidden_states.shape:
            raise ValueError(
                "token_hidden and previous_hidden_states must have the same "
                f"shape, got {token_hidden.shape} and "
                f"{previous_hidden_states.shape}"
            )

        if mask_position_zero:
            mask = torch.ops.mk_ascendc.equal(positions, 0) #[X] -> [X]
            zero_hidden = torch.ops.mk_ascendc.zeros_like(token_hidden) #[X,H]
            token_hidden = torch.ops.mk_ascendc.select_v2(mask, zero_hidden, token_hidden) #[X,H]

        token_hidden, _ = self.enorm(token_hidden)
        previous_hidden_states, _ = self.hnorm(previous_hidden_states)

        xx = torch.ops.mk_ascendc.concat_D(token_hidden, previous_hidden_states)
        
        hidden_states = self.eh_proj(
            xx
        )
        
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]

        hidden_states, residual, topk_indices = self.mtp_block(
            forward_batch_info,
            positions,
            hidden_states,
            None,
            prev_topk_indices,
            force_reuse_topk=force_reuse_topk,
        )
        #TODO :ops.add()
        # hidden_states = residual + hidden_states
        hidden_states = torch.ops.mk_ascendc.add(residual, hidden_states) #[X,H] , [X,H]
        recurrent_hidden_states = self.shared_head.normalize(hidden_states)

        # Keep the pre-final-norm value for LM-head computation and recycle the
        # post-final-norm value into the next speculative step.
        return hidden_states, recurrent_hidden_states, topk_indices

class _MTPTestTP1Embedding(torch.nn.Module):
    """Capture-safe TP=1 embedding used only by this MTP smoke test.

    The shared model ``Embedding.forward`` applies vocabulary masking after
    ``gather_v2``.  Those ordinary PyTorch operations are not DAG nodes, so
    the tensor returned to MTP no longer has ``gather_v2`` as its producer.
    For this test tp_size is always one, making that masking redundant.
    """

    def __init__(self, vocab_size: int, hidden_size: int, tp_size=1, tp_rank=0):
        super().__init__()
        if tp_size != 1:
            raise ValueError(
                "_MTPTestTP1Embedding is valid only for tp_size=1, "
                f"got {tp_size}"
            )
        self.weight = nn.Parameter(
            torch.empty(vocab_size, hidden_size, dtype=torch.bfloat16),
        )

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return torch.ops.mk_ascendc.gather_v2(self.weight, indices)

class Glm52MTPModel(nn.Module):
    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int = 1,
        tp_rank: int = 0,
    ):
        super().__init__()
        self.num_mtp_layers = model_args.num_nextn_predict_layers
        self.mtp_start_layer_idx = model_args.num_hidden_layers
        self.index_share_for_mtp_iteration = getattr(
            model_args, "index_share_for_mtp_iteration", True
        )
        if self.num_mtp_layers <= 0:
            raise ValueError("num_nextn_predict_layers must be greater than zero")

        self.layers = nn.ModuleList([
            Glm52MTPDecoderLayer(
                model_args,
                layer_id=self.mtp_start_layer_idx + offset,  # todo self.mtp_start_layer_idx
                tp_size=tp_size,
                tp_rank=tp_rank,
            )
            for offset in range(self.num_mtp_layers)
        ])

    def normalize_for_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        """Apply the selected MTP layer's shared final norm before LM head."""
        current_step_idx = spec_step_idx % self.num_mtp_layers
        return self.layers[current_step_idx].shared_head.normalize(hidden_states)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        return self.layers[current_step_idx].shared_head(hidden_states)

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        positions: torch.Tensor,
        token_hidden: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        position_zero: torch.Tensor,
        spec_step_idx: int = 0,
        prev_topk_indices: torch.Tensor | None = None,
        force_reuse_topk: bool | None = None,
        mask_position_zero: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        layer = self.layers[current_step_idx]
        return layer(
            forward_batch_info, positions, token_hidden,
            previous_hidden_states, position_zero, prev_topk_indices,
            force_reuse_topk, mask_position_zero,
        )



class Glm52MTPProposer(nn.Module):
    """Autoregressive outer loop that generates a linear MTP draft chain.

    ``first_batch_info`` and every later metadata object must reference the
    MTP layer's own KV/index caches, not the target model's cache tensors.
    """

    sglang_fused_extend_abi = 1

    def __init__(
        self,
        mtp_model: Glm52MTPModel,
        token_embedder: Callable[[torch.Tensor], torch.Tensor],
    ):
        super().__init__()
        self.mtp_model = mtp_model
        self.token_embedder = token_embedder

    @staticmethod
    def _select_rows(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        flattened = tensor.reshape(-1, *tensor.shape[2:]) if tensor.ndim >= 3 else tensor
        #不做+1的操作，仅仅index
        if flattened.ndim >=3 :
            _ , y =torch.ops.mk_ascendc.index_3d(flattened, indices) #[B*S, N ,D] ,indices: [X]
        else:
            _ , y =torch.ops.mk_ascendc.index(flattened, indices) #[X,H] ,indices: [X]
        return y

    def _select_topk_rows(
        self,
        topk_indices: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        selected = self._select_rows(topk_indices, indices)
        return selected.unsqueeze(1)

    @staticmethod
    def _select_fused_extend_hidden(tensor, indices):
        # The BF16 index kernel writes output 0 ONLY. The INT32 top-k path
        # uses the existing _select_topk_rows/output 1 (without +1) unchanged.
        if tensor.dtype != torch.bfloat16 or tensor.ndim != 2:
            raise TypeError("SGLang fused extend requires 2D BF16 hidden states")
        selected, _ = torch.ops.mk_ascendc.index(tensor, indices)
        return selected
    
    def forward(
        self,
        first_batch_info: ForwardBatchInfo,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        num_spec_steps: int,
        *,
        next_batch_infos: Sequence[ForwardBatchInfo] | None = None, #存atten信息
        draft_token_ids_tensor: torch.Tensor | None = None,
        later_sample_indices: torch.Tensor | None = None,
        position_zero: torch.Tensor | None = None,
        return_step_logits: bool = False,
    ) -> Glm52MTPDraftOutput:
        
        if num_spec_steps < 0:
            raise ValueError("num_spec_steps must be non-negative")
        batch_size = token_indices_to_sample.numel()
        if draft_token_ids_tensor is None:
            raise ValueError("draft_token_ids_tensor must be preallocated for graph execution")
        if draft_token_ids_tensor.shape != (num_spec_steps,batch_size):
            raise ValueError(f"draft_token_ids_tensor must have shape {(num_spec_steps,batch_size)}, got {tuple(draft_token_ids_tensor.shape)}")

        if num_spec_steps == 0: #不运行mtp
            return Glm52MTPDraftOutput(
                token_ids=torch.empty(
                    batch_size, 0, dtype=torch.int32, device=input_ids.device
                ), # [batch_size, 0]
                final_hidden_states=target_hidden_states[token_indices_to_sample], #ops.Index
                final_positions=positions[token_indices_to_sample], #ops.Index
                first_topk_indices=None,
                step_logits=() if return_step_logits else None,
            )
        
        if num_spec_steps > 1:
            if later_sample_indices is None:
                raise ValueError("later_sample_indices is required!")
            if next_batch_infos is None:
                raise ValueError(
                    "next_batch_infos is required when num_spec_steps > 1"
                )
            if len(next_batch_infos) < num_spec_steps - 1:
                raise ValueError(
                    "next_batch_infos does not contain every later MTP step"
                )
        
        step_logits: list[torch.Tensor] = [] #保存历史计算得到的
        current_info = first_batch_info
        current_input_ids = input_ids #下一步计算需要
        current_positions = positions
        current_hidden = target_hidden_states  #下一步计算需要
        sample_indices = token_indices_to_sample
        first_topk_indices = None
        capture = _get_capture_context()
        identity_recurrent_sampling = bool(
            getattr(self, "identity_recurrent_sampling", False)
        )
        skip_position_zero_mask = bool(
            getattr(self, "skip_position_zero_mask", False)
        )
        fused_extend = (
            os.environ.get("MK_FUSED_DRAFT", "0").lower() in ("1", "true", "yes", "y")
            and identity_recurrent_sampling
            and batch_size == 1
            and num_spec_steps > 1
            and input_ids.numel() == num_spec_steps + 1
        )
        first_hidden_states = None
        if fused_extend:
            for info in next_batch_infos:
                pos = info.index_rope_positions
                if (
                    pos.shape != (1,)
                    or pos.dtype != positions.dtype
                    or pos.device != positions.device
                ):
                    raise ValueError("Each MK fused recurrence needs one matching stable position")

        for step in range(num_spec_steps):
            token_hidden = self.token_embedder(current_input_ids)
            logits_hidden, recycle_hidden, topk_indices = self.mtp_model(
                current_info,
                current_positions,
                token_hidden,
                current_hidden,
                spec_step_idx=step,
                prev_topk_indices=first_topk_indices,
                position_zero = position_zero,
                force_reuse_topk=(
                    step > 0 and self.mtp_model.index_share_for_mtp_iteration
                ),
                mask_position_zero=not skip_position_zero_mask,
            )
            if fused_extend and step == 0:
                sampled_logits_hidden = self._select_fused_extend_hidden(
                    logits_hidden, sample_indices
                )
            else:
                sampled_logits_hidden = (
                    logits_hidden
                    if identity_recurrent_sampling
                    else self._select_rows(logits_hidden, sample_indices)
                ) #[X,H] ,[M] -->[M,H]
            logits = self.mtp_model.compute_logits(sampled_logits_hidden, step)
            if return_step_logits and capture is not None:
                capture.retain_output(logits)
            
            # token = logits.argmax(dim=-1).to(torch.int64)
            token = torch.ops.mk_ascendc.argmax_v2(logits) # [bs , vocab] --> [bs]
           
            # draft_token_ids_tensor[step] = token #int64 [step,bs],

            #token一维适配scatter update scalar[1,M]
            draft_token_ids_tensor = torch.ops.mk_ascendc.scatter_update_scalar(draft_token_ids_tensor,step,token.reshape(1, -1) )#[2,1] scalar [1]
            # draft_tokens.append(token) # [[bs]*step]

            if return_step_logits:
                step_logits.append(logits)

            if fused_extend and step == 0:
                selected_recycle = self._select_fused_extend_hidden(
                    recycle_hidden, sample_indices
                )
                first_hidden_states = selected_recycle
                if capture is not None:
                    # Retain before the next MTP step consumes this output.
                    capture.retain_output(first_hidden_states)
            else:
                selected_recycle = (
                    recycle_hidden
                    if identity_recurrent_sampling
                    else self._select_rows(recycle_hidden, sample_indices)
                ) #[X,H] [M]-->[M,H]
            if identity_recurrent_sampling:
                selected_positions = current_positions
                selected_positions_add1 = None
            else:
                #TODO：index 直接返回selected_position+1
                selected_positions_add1,selected_positions = torch.ops.mk_ascendc.index(current_positions.reshape(-1, 1), sample_indices)#[B,1] [n] -->[n,1]
                selected_positions = selected_positions.reshape(-1)
                selected_positions_add1 = selected_positions_add1.reshape(-1)
            
            # selected_positions = current_positions.reshape(-1)[sample_indices] #[B],[M] --> [M] 
            if step == 0 and topk_indices is not None:
                #sample_indices[1,8,1,2048] [B,S,N,D]
                first_topk_indices = self._select_topk_rows(
                    topk_indices, sample_indices
                ) #还是四维的
                if capture is not None:
                    capture.retain_output(first_topk_indices)
                
            if step + 1 == num_spec_steps:
                current_hidden = selected_recycle
                current_positions = selected_positions
                break

            if step + 1 < num_spec_steps:
                current_info = next_batch_infos[step]
            
            current_input_ids = token
            current_hidden = selected_recycle
            # Fused decode already supplies stable metadata for every recurrent
            # step. Reuse its exact position view instead of selecting rows and
            # materializing position + 1 inside the graph.
            current_positions = (
                next_batch_infos[step].index_rope_positions
                if identity_recurrent_sampling
                else selected_positions_add1
            )

            # sample_indices = torch.arange(batch_size, device=token.device)在外定义好了
            sample_indices = later_sample_indices # batch > 1的时候使用，每个batch对应的当前位置的tensor
            #第一步输入[T,H]，sample_indices只取每个请求末尾，第二步[B,H]每行都是一个请求。
            #每个batch只有一个draft token，所以一维存储的时候每一步都一样[0,1,2,3...],B个
        
        return Glm52MTPDraftOutput(
            token_ids=draft_token_ids_tensor.swapaxes(0, 1),# [bs,step]
            final_hidden_states=current_hidden,
            final_positions=current_positions,
            first_topk_indices=first_topk_indices,
            step_logits=tuple(step_logits) if return_step_logits else None,
            first_hidden_states=first_hidden_states,
        )
