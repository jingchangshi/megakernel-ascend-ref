import torch
import torch.nn as nn


class MoeInitRouting(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x, expert_idx):
        row_idx = expert_idx
        return torch.ops.mk_ascendc.moe_init_routing(x, row_idx, expert_idx)

class MoeGatingTopk(nn.Module):
    def __init__(self, topk = 8, dtype = torch.bfloat16, hidden_size = 2048, with_bias = False):
        super().__init__()
        self.topk = topk
        assert(topk == 8)
        self.bias = None
        if with_bias:
            self.bias = nn.Parameter(
                torch.empty(hidden_size, dtype = dtype)
            )
        self.workspace = None
    def forward(self, x):
        if self.workspace is None:
            self.workspace = torch.empty_like(x)
        elif (self.workspace.shape != x.shape) or (self.workspace.dtype != x.dtype):
            self.workspace = torch.empty_like(x)
        if self.bias is None:
            self.bias = torch.zeros(x.shape[1], dtype = x.dtype)
        return torch.ops.mk_ascendc.moe_gating_topk(x, self.bias, self.workspace)


class MoeFinalizeRouting(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip1 = None
        self.skip2 = None
        self.bias = None
        self.user_ws = None

    def forward(self, expanded_x, expanded_row_idx, expert_idx, scales):
        if self.skip1 is None:
            self.skip1 = torch.zeros([scales.shape[0], expanded_x.shape[1]], dtype=expanded_x.dtype)
        if self.skip2 is None:
            self.skip2 = torch.zeros([0, expanded_x.shape[1]], dtype=expanded_x.dtype)
        if self.bias is None:
            self.bias = torch.zeros([0, expanded_x.shape[1]], dtype=expanded_x.dtype)
        if self.user_ws is None:
            self.user_ws = torch.empty(64 * 1024 * 1024, dtype=expanded_x.dtype)

        return torch.ops.mk_ascendc.moe_finalize_routing_v2(
            expanded_x, expanded_row_idx,
            self.skip1, self.skip2,
            self.bias, scales,
            expert_idx,
            self.user_ws)