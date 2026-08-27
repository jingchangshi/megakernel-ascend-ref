import torch
import torch.nn as nn
from dataclasses import dataclass, replace
from collections.abc import Callable, Sequence

from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.models.glm_5_2.layernorm import RMSNorm
from blockrt.models.glm_5_2.glm5_2_layer import Glm52DecoderLayer
from blockrt.models.glm_5_2.linear import Linear, ParallelLinear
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if token_hidden.shape != previous_hidden_states.shape:
            raise ValueError(
                "token_hidden and previous_hidden_states must have the same "
                f"shape, got {token_hidden.shape} and "
                f"{previous_hidden_states.shape}"
            )

        #TODO:
        # expanded_positions = positions.unsqueeze(-1)
        # mask = ops.Euqal(expanded_positions,0)
        # token_hidden = ops.SelectV2(mask,0,token_hidden) True位置0，False保存原值
        
        # token_hidden = torch.where(
        #     positions.unsqueeze(-1) == 0, 0, token_hidden
        # )
        # zero = torch.tensor(0, dtype=positions.dtype, device=positions.device)
        print(positions.shape,"----postions-----")
        #根据position做选择！！
        mask = torch.ops.mk_ascendc.equal(positions, 0) #[X] -> [X]
        zero_hidden = torch.ops.mk_ascendc.zeros_like(token_hidden) #[X,H]
        token_hidden = torch.ops.mk_ascendc.select_v2(mask, zero_hidden, token_hidden) #[X,H]

        token_hidden, _ = self.enorm(token_hidden)
        previous_hidden_states, _ = self.hnorm(previous_hidden_states)
        print(f"----------op_concat_D----------: token_hidden: {token_hidden.shape} dtype: {token_hidden.dtype},previous_hidden_states:{previous_hidden_states.shape}dtype: {previous_hidden_states.dtype}")
        xx = torch.ops.mk_ascendc.concat_D(token_hidden, previous_hidden_states)
        # print("....!!!......",xx.shape,xx,xx.dtype)
        hidden_states = self.eh_proj(
            # TODO
            # ops.ConcatD(token_hidden , previous_hidden_states)
            xx
            # torch.cat([token_hidden, previous_hidden_states], dim=-1)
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
        configured_start = getattr(model_args, "mtp_start_layer_idx", None)
        self.mtp_start_layer_idx = (
            model_args.num_hidden_layers
            if configured_start is None
            else configured_start
        )
        self.index_share_for_mtp_iteration = getattr(
            model_args, "index_share_for_mtp_iteration", False
        )
        if self.num_mtp_layers <= 0:
            raise ValueError("num_nextn_predict_layers must be greater than zero")

        self.layers = nn.ModuleList([
            Glm52MTPDecoderLayer(
                model_args,
                layer_id=offset,  # todo self.mtp_start_layer_idx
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        current_step_idx = spec_step_idx % self.num_mtp_layers
        layer = self.layers[current_step_idx]
        return layer(
            forward_batch_info, positions, token_hidden,
            previous_hidden_states, position_zero, prev_topk_indices, force_reuse_topk,
        )

    def source_weight_name(self, parameter_name: str) -> str:
        """Map an MTP module parameter name to its checkpoint tensor name."""
        prefix = "layers."
        if not parameter_name.startswith(prefix):
            return parameter_name
        layer_text, relative_name = parameter_name[len(prefix):].split(".", 1)
        absolute_layer = self.mtp_start_layer_idx + int(layer_text)
        relative_name = relative_name.replace("mtp_block.", "", 1)
        return f"model.layers.{absolute_layer}.{relative_name}"


def build_mtp_first_pass_input_ids(
    target_token_ids: torch.Tensor,
    next_token_ids: torch.Tensor,
    token_indices_to_sample: torch.Tensor,
) -> torch.Tensor:
    """
        把 packed 的 target_token_ids 向左移动一位，使每个位置拿到“下一个 token”；
        然后在每个请求的结尾位置填入 target model 新生成的 token。
    """
    if target_token_ids.ndim != 1:
        raise ValueError("target_token_ids must be a flat 1-D tensor")
    if token_indices_to_sample.numel() != next_token_ids.numel():
        raise ValueError(
            "one next_token_id is required for every sampled request"
        )
    if target_token_ids.numel() == 0:
        if next_token_ids.numel() != 0:
            raise ValueError("cannot insert next tokens into an empty batch")
        return target_token_ids.clone()
    result = torch.empty_like(target_token_ids)
    if target_token_ids.numel() > 1:
        ## TODO: ops.Copy(result[:-1] , target_token_ids[1:])
        result[:-1] = target_token_ids[1:]
    ## TODO : ops.Copy( result[-1:] , target_token_ids[-1:])
    result[-1:] = target_token_ids[-1:]
    result[token_indices_to_sample] = next_token_ids
    return result


def advance_mtp_decode_batch_info(
    batch_info: ForwardBatchInfo,
    positions: torch.Tensor,
    *,
    block_size: int | None = None,
    rope_cache_builder: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> ForwardBatchInfo:
    """Build metadata for the next one-token-per-request MTP iteration.

    ``rope_cache_builder`` receives the incremented positions and returns
    ``(mla_cos_cache, mla_sin_cache)``.  It is required when the caller's
    current RoPE tensors contain only already-selected rows.
    """
    next_positions = positions + 1
    batch_size = next_positions.numel()
    if block_size is None:
        cache = batch_info.k_cache
        if isinstance(cache, (list, tuple)):
            cache = cache[0]
        if cache is None or cache.ndim < 2:
            raise ValueError("block_size is required when k_cache has no block dimension")
        block_size = int(cache.shape[1])

    flat_positions = next_positions.reshape(-1).to(torch.int64)
    request_ids = torch.arange(batch_size, device=flat_positions.device)
    logical_blocks = torch.div(flat_positions, block_size, rounding_mode="floor")
    physical_blocks = batch_info.block_tables[request_ids, logical_blocks].to(torch.int64)
    
    # TODO: ops.aclnnMuls_MulAiCore_Mul , ops.aclnnMuls_CastAiCore_Cast
    slot_mapping = physical_blocks * block_size + (flat_positions % block_size)
    if batch_info.slot_mapping.ndim > 1:
        slot_mapping = slot_mapping.reshape(batch_size, *([1] * (batch_info.slot_mapping.ndim - 1)))

    mla_cos_cache = batch_info.mla_cos_cache
    mla_sin_cache = batch_info.mla_sin_cache
    if rope_cache_builder is not None:
        mla_cos_cache, mla_sin_cache = rope_cache_builder(next_positions)
    elif mla_cos_cache is not None or mla_sin_cache is not None:
        raise ValueError(
            "rope_cache_builder is required to advance selected MLA RoPE rows"
        )

    q_seq_len = torch.ones_like(batch_info.q_seq_len)
    if q_seq_len.numel() != batch_size:
        q_seq_len = torch.ones(
            batch_size,
            dtype=batch_info.q_seq_len.dtype,
            device=batch_info.q_seq_len.device,
        )

    return replace(
        batch_info,
        slot_mapping=slot_mapping,
        kv_seq_len=batch_info.kv_seq_len + 1,
        q_seq_len=q_seq_len,
        num_tokens=batch_size,
        mla_cos_cache=mla_cos_cache,
        mla_sin_cache=mla_sin_cache,
    )

def build_mtp_next_batch_infos(
    first_batch_info: ForwardBatchInfo,
    positions: torch.Tensor,
    token_indices_to_sample: torch.Tensor,
    num_spec_steps: int,
    *,
    block_size: int,
    rope_cache_builder=None,
) -> tuple[ForwardBatchInfo, ...]:
    if num_spec_steps <= 1:
        return ()

    # step 0 可能是 packed [T] 输入；
    # step 1 以后变成每个 request 一个 token，即 [B]。
    current_positions = positions.reshape(-1)[token_indices_to_sample]
    current_info = first_batch_info

    next_batch_infos = []

    for _ in range(num_spec_steps - 1):
        current_info = advance_mtp_decode_batch_info(
            current_info,
            current_positions,
            block_size=block_size,
            rope_cache_builder=rope_cache_builder,
        )
        next_batch_infos.append(current_info)

        # 下一次继续构造再后一个 MTP step
        current_positions = current_positions + 1

    return tuple(next_batch_infos)


class Glm52MTPProposer(nn.Module):
    """Autoregressive outer loop that generates a linear MTP draft chain.

    ``first_batch_info`` and every later metadata object must reference the
    MTP layer's own KV/index caches, not the target model's cache tensors.
    """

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
        # TODO ops.aclnnIndex_IndexAiCore_Index()
        # return flattened[indices]
        #不做+1的操作，仅仅index
        if flattened.ndim >=3 :
            _ , y =torch.ops.mk_ascendc.index_3d(flattened, indices) #[B*S, N ,D] ,indices: [X]
        else:
            _ , y =torch.ops.mk_ascendc.index(flattened, indices) #[X,H] ,indices: [X]
        return y

    # @staticmethod
    # def _select_topk_rows(
    #     topk_indices: torch.Tensor,
    #     indices: torch.Tensor,
    # ) -> torch.Tensor:
    #     # TODO ops.aclnnIndex_IndexAiCore_Index()
    #     selected = topk_indices.reshape(-1, *topk_indices.shape[2:])[indices]
    #     return selected.unsqueeze(1)
    def _select_topk_rows(
        self,
        topk_indices: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        selected = self._select_rows(topk_indices, indices)
        return selected.unsqueeze(1)
    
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
        # print(f"---"positions)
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
        
        # TODO : ops.zeros()
        # draft_token_ids_tensor = torch.zeros(
        #     (num_spec_steps, batch_size), dtype=torch.int32, device=input_ids.device
        # )
        # draft_tokens: list[torch.Tensor] = [] #保存历史计算得到的
        step_logits: list[torch.Tensor] = [] #保存历史计算得到的
        current_info = first_batch_info
        current_input_ids = input_ids #下一步计算需要
        current_positions = positions
        current_hidden = target_hidden_states  #下一步计算需要
        sample_indices = token_indices_to_sample
        first_topk_indices = None

        for step in range(num_spec_steps):
            print(f"******** step : {step} **********\n")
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
            )
            sampled_logits_hidden = self._select_rows(logits_hidden, sample_indices) #[X,H] ,[M] -->[M,H]
            logits = self.mtp_model.compute_logits(sampled_logits_hidden, step)
            
            # TODO ops.argmax(), ops.ArgMax_CastAiCore_Cast()
            # token = logits.argmax(dim=-1).to(torch.int64)
            token = torch.ops.mk_ascendc.argmax_v2(logits) # [bs , vocab] --> [bs]
            # TODO ops.InplaceCopy/TensorMove
            # draft_token_ids_tensor[step] = token #int64 [step,bs],
            print(f"***{draft_token_ids_tensor.shape}scatter token/updata shape {token.shape}*****\n")
            #token一维适配scatter update scalar[1,M]
            draft_token_ids_tensor = torch.ops.mk_ascendc.scatter_update_scalar(draft_token_ids_tensor,step,token.reshape(1, -1) )#[2,1] scalar [1]
            # draft_tokens.append(token) # [[bs]*step]

            if return_step_logits:
                step_logits.append(logits)

            selected_recycle = self._select_rows(recycle_hidden, sample_indices) #[X,H] [M]-->[M,H]
            #TODO：index 直接返回selected_position+1
            # current_positions.reshape(-1, 1)  
            print("------attention!!!!!-------")
            print(current_positions.reshape(-1, 1).shape)
            selected_positions_add1,selected_positions = torch.ops.mk_ascendc.index(current_positions.reshape(-1, 1), sample_indices)#[B,1] [n] -->[n,1]
            selected_positions = selected_positions.reshape(-1)
            selected_positions_add1 = selected_positions_add1.reshape(-1)
            print("--------over!!!!-----------\n")
            # selected_positions = current_positions.reshape(-1)[sample_indices] #[B],[M] --> [M] 
            if step == 0 and topk_indices is not None:
                print("--------topk----------")
                print(topk_indices.shape) #sample_indices[1,8,1,2048] [B,S,N,D]
                print(sample_indices.shape) #[1]
                first_topk_indices = self._select_topk_rows(
                    topk_indices, sample_indices
                ) #还是四维的
                # first_topk_indices = topk_indices
                print("-------over---------")

            if step + 1 == num_spec_steps:
                current_hidden = selected_recycle
                current_positions = selected_positions
                break

            if step + 1 < num_spec_steps:
                current_info = next_batch_infos[step]
            # else:
            #     current_info = advance_mtp_decode_batch_info(current_info, selected_positions)
            current_input_ids = token
            current_hidden = selected_recycle
            # TODO ops.aclnnAdds_AddAiCore_Add() //融入到index算子中了
            current_positions = selected_positions_add1
            # TODO 
            # sample_indices = torch.arange(batch_size, device=token.device)
            sample_indices = later_sample_indices
            #第一步输入[T,H]，sample_indices只取每个请求末尾，第二步[B,H]每行都是一个请求。
        return Glm52MTPDraftOutput(
            # token_ids=torch.stack(draft_tokens, dim=1), # [bs,step]
            token_ids=draft_token_ids_tensor.swapaxes(0, 1),
            # token_ids=draft_token_ids_tensor,
            final_hidden_states=current_hidden,
            final_positions=current_positions,
            first_topk_indices=first_topk_indices,
            step_logits=tuple(step_logits) if return_step_logits else None,
        )
