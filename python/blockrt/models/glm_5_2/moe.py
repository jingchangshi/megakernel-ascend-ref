import torch
import torch.nn as nn


class MoeInitRouting(nn.Module):
    def __init__(self, num_experts = 256):
        super().__init__()
        
        self.num_experts = num_experts
    def forward(self, x, expert_idx):
        sort_expert_and_token_count, expanded_row_idx, expanded_expert_idx = torch.ops.mk_ascendc.moe_sort_expertidx_and_token_count(expert_idx, self.num_experts)
        expended_x, expended_x_scale = torch.ops.mk_ascendc.moe_init_routing(x, expert_idx, expanded_row_idx, sort_expert_and_token_count, self.num_experts)
        return expended_x, expanded_row_idx, expanded_expert_idx, expended_x_scale

class MoeGating(nn.Module):
    def __init__(self, prefix = "", topk = 8, dtype = torch.bfloat16, hidden_size = 2048, num_experts = 256, with_bias = False):
        super().__init__()
        self.topk = topk
        self.prefix = prefix
        assert(topk == 8)
        self.e_score_correction_bias = None
        if with_bias:
            # router_logits is FP32 (matmul_f32_bf16), and moe_gating_topk
            # requires FP32 bias/workspace, so allocate the bias in FP32.
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(num_experts, dtype = torch.float32)
            )
        self.workspace = None
        # self.in_features = hidden_size
        # self.out_features = num_experts
        w_shape = [num_experts, hidden_size]
        self.weight = nn.Parameter(
            torch.empty(w_shape, dtype=dtype),
            requires_grad=False,
        )

    def forward(self, x, router_logits_override=None):
        if self.workspace is None:
            self.workspace = torch.empty(x.shape, dtype = torch.float32, device = x.device)
        elif (self.workspace.shape != x.shape) or (self.workspace.dtype != torch.float32):
            self.workspace = torch.empty(x.shape, dtype = torch.float32, device = x.device)
        if self.e_score_correction_bias is None:
            self.e_score_correction_bias = torch.zeros(x.shape[1], dtype = x.dtype)
        router_logits = torch.ops.mk_ascendc.matmul_colmajor(x, self.weight, 1)
        self._alignment_router_logits = router_logits
        router_input = router_logits
        if router_logits_override is not None:
            if (
                router_logits_override.shape != router_logits.shape
                or router_logits_override.device != router_logits.device
            ):
                raise ValueError(
                    "MoE router override metadata mismatch: "
                    f"computed={router_logits.shape}/{router_logits.dtype}/"
                    f"{router_logits.device}, override={router_logits_override.shape}/"
                    f"{router_logits_override.dtype}/{router_logits_override.device}"
                )
            if router_logits_override.dtype != torch.float32:
                raise ValueError(
                    "MoE router override must be float32 for moe_gating_topk, "
                    f"got {router_logits_override.dtype}"
                )
            router_input = router_logits_override
        topk_out, expert_idx_out, norm_out = torch.ops.mk_ascendc.moe_gating_topk(router_input, self.e_score_correction_bias, self.workspace)
        return topk_out, expert_idx_out, norm_out

class MoeFinalizeRouting(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip1 = None
        self.skip2 = None
        self.bias = None
        self.user_ws = None

    def forward(self, expanded_x, expanded_row_idx, expert_idx, scales):
        if self.skip1 is None:
            self.skip1 = torch.zeros([scales.shape[0], expanded_x.shape[1]], dtype=expanded_x.dtype).npu()
        if self.skip2 is None:
            self.skip2 = torch.zeros([0, expanded_x.shape[1]], dtype=expanded_x.dtype).npu()
        if self.bias is None:
            self.bias = torch.zeros([0, expanded_x.shape[1]], dtype=expanded_x.dtype).npu()
        if self.user_ws is None:
            self.user_ws = torch.empty(64 * 1024 * 1024, dtype=expanded_x.dtype).npu()

        return torch.ops.mk_ascendc.moe_finalize_routing_v2(
            expanded_x, expanded_row_idx,
            self.skip1, self.skip2,
            self.bias, scales,
            expert_idx,
            self.user_ws)
