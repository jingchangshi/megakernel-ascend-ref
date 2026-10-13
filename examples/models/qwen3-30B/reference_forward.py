"""Independent PyTorch reference for the single-token Qwen3-MoE forward test."""

import torch
import torch.nn.functional as F


def forward_reference(weights, cfg, token_id=64, device="cpu", token_ids=None):
    if token_ids is not None:
        rows = [
            forward_reference(weights, cfg, token_id=token, device=device)
            for token in token_ids
        ]
        return {name: torch.cat([row[name] for row in rows], dim=0) for name in rows[0]}

    # Round each stored activation to BF16, as the device operators do.
    def bf(value):
        return value.to(torch.bfloat16).float()

    def linear(value, name):
        if device != "cpu":
            # Independent eager BF16 matmul on the same hardware avoids
            # attributing CPU/NPU accumulation differences to scheduling.
            return F.linear(
                value.to(torch.bfloat16),
                weights[name].to(device=device, dtype=torch.bfloat16),
            ).float()
        return bf(value @ weights[name].float().t())

    def norm(value, name):
        # The Ascend kernels store the FP32 square root before taking its
        # reciprocal; rsqrt can round differently at BF16 boundaries.
        rstd = 1.0 / torch.sqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        return bf(value * rstd * weights[name].to(device=device, dtype=torch.float32))

    hidden = weights["model.embed_tokens.weight"][token_id : token_id + 1].to(
        device=device, dtype=torch.float32
    )
    residual = hidden
    result = {}
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        if layer:
            summed = hidden + residual
            residual = bf(summed)
            hidden = norm(summed, f"{prefix}.input_layernorm.weight")
        else:
            hidden = norm(hidden, f"{prefix}.input_layernorm.weight")
        value = linear(hidden, f"{prefix}.self_attn.v_proj.weight")
        key = linear(hidden, f"{prefix}.self_attn.k_proj.weight")
        key = norm(
            key.view(1, cfg["num_key_value_heads"], cfg["head_dim"]),
            f"{prefix}.self_attn.k_norm.weight",
        )
        # Position 0 has identity RoPE. One visible KV token makes softmax=1.
        fai = value.view(
            1, cfg["num_key_value_heads"], cfg["head_dim"]
        ).repeat_interleave(
            cfg["num_attention_heads"] // cfg["num_key_value_heads"], dim=1
        )
        attn = linear(fai.flatten(1), f"{prefix}.self_attn.o_proj.weight")
        summed = attn + residual
        residual = bf(summed)
        mlp_input = norm(summed, f"{prefix}.post_attention_layernorm.weight")
        gate = linear(mlp_input, f"{prefix}.mlp.gate.weight")
        # A3 Sort32/MrgSort selects lower expert indices for equal gates.
        # torch.topk does not promise stable ties, which can change experts
        # even when gate values match exactly.
        top_indices = (
            gate.cpu()
            .argsort(dim=-1, descending=True, stable=True)[
                :, : cfg["num_experts_per_tok"]
            ]
            .to(device)
        )
        top_values = gate.gather(-1, top_indices)
        scales = bf(top_values.softmax(-1))
        moe = torch.zeros_like(mlp_input)
        for lane, expert in enumerate(top_indices[0].tolist()):
            expert_prefix = f"{prefix}.mlp.experts.{expert}"
            gate_up = linear(mlp_input, f"{expert_prefix}.gate_proj.weight")
            up = linear(mlp_input, f"{expert_prefix}.up_proj.weight")
            activated = bf(F.silu(gate_up) * up)
            down = linear(activated, f"{expert_prefix}.down_proj.weight")
            moe += scales[0, lane] * down
        hidden = bf(moe)
        result = dict(
            fai=fai,
            gate=gate,
            topk=scales,
            topk_indices=top_indices,
            k_cache=key,
            v_cache=value.view(1, cfg["num_key_value_heads"], cfg["head_dim"]),
        )
        print(f"    {device.upper()} reference: layer {layer}", flush=True)
    final_norm = norm(hidden + residual, "model.norm.weight")
    result["final_norm"] = final_norm
    result["logits"] = linear(final_norm, "lm_head.weight")
    return {name: value.cpu() for name, value in result.items()}
