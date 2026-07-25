"""Model arguments and hyperparameters."""
import torch
from dataclasses import dataclass
from typing import Literal


__all__ = [
    "ModelArgsGLM5",
]


class ModelArgsGLM5():

    architectures: list[str] = ["GlmMoeDsaForCausalLM"]
    attention_bias: bool = False
    attention_dropout: float = 0.0
    dtype: str = "bfloat16"
    eos_token_id: list[int] = [154820, 154827, 154829]
    ep_size: int = 1
    first_k_dense_replace: int = 3
    hidden_act: str = "silu"
    head_dim: int = 64
    hidden_size: int = 6144
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 2048
    index_topk_freq: int = 4
    index_skip_topk_offset: int = 3
    indexer_rope_interleave: bool = True
    initializer_range: float = 0.02
    intermediate_size: int = 12288
    kv_lora_rank: int = 512
    max_position_embeddings: int = 202752
    moe_intermediate_size: int = 2048
    moe_layer_freq: int = 1
    model_type: str = "glm_moe_dsa"
    n_group: int = 1
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    norm_topk_prob: bool = True
    num_attention_heads: int = 64
    num_experts_per_tok: int = 8
    num_hidden_layers: int = 4
    num_key_value_heads: int = 64
    num_nextn_predict_layers: int = 1
    pad_token_id: int = 154820
    pretraining_tp: int = 1
    q_lora_rank: int = 2048
    qk_head_dim: int = 256
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    rms_norm_eps: float = 1e-05
    rope_interleave: bool = True
    rope_parameters: dict = {"rope_theta": 1000000, "rope_type": "default"}
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"
    tie_word_embeddings: bool = False
    topk_group: int = 1
    topk_method: str = "noaux_tc"
    transformers_version: str = "5.0.2.dev0"
    use_cache: bool = True
    v_head_dim: int = 256
    vocab_size: int = 154880


@dataclass
class ForwardBatchInfo:
    sin_cos_cache:torch.Tensor
    k_cache:list[torch.Tensor]
    v_cache:list[torch.Tensor]
    num_blocks:int
    block_tables:torch.Tensor
    slot_mapping:torch.Tensor
    kv_seq_len:torch.Tensor
    q_seq_len:torch.Tensor
    num_tokens:int
    mask:torch.Tensor
    mask_type:int = 1
    # DSA indexer 专用
    index_cos_sin_cache:torch.Tensor = None     # [max_pos, 2, qk_rope_head_dim] bf16
    indexer_k_buffer:torch.Tensor = None        # [num_slots, index_head_dim]  fp8(e4m3)
    indexer_k_scale_buffer:torch.Tensor = None  # [num_slots, 1]  fp32

@dataclass
class DistConfig:
    tp_size = 1
    device_id = 0
    rank_id = 0
