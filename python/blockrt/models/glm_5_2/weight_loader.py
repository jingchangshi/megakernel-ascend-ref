"""Weight loader for the GLM5.2 model.

Loads the original HuggingFace-format safetensors checkpoint into a
``weight_dict`` without any transformation, device sharding, or layout
conversion.

The returned ``weight_dict`` uses the original HuggingFace parameter names
(e.g. ``model.embed_tokens.weight``, ``model.layers.{i}.*``,
``model.norm.weight``, ``lm_head.weight``), so it can be fed directly into
:class:`python.models.glm_5_2.glm5_2_model.Glm52MegaModel`.
"""

import json
import os
from glob import glob
from typing import Dict, Optional

import torch
import torch_npu
from safetensors.torch import load_file

from blockrt.models.glm_5_2.model_args import ModelArgsGLM5

__all__ = [
    "WeightLoader",
    "load_glm5_2_weights",
]


class WeightLoader:
    """Load original GLM5.2 HuggingFace safetensors into a ``weight_dict``.

    The loader supports two shard-discovery strategies:

    1. **Index-driven**: if ``model.safetensors.index.json`` exists in the
       model directory, shard files are taken from the index's
       ``weight_map``. This preserves the original checkpoint ordering.
    2. **Glob-driven**: otherwise, all ``model-*.safetensors`` shards (plus
       the single-file ``model.safetensors`` if present) are loaded in
       sorted filename order.

    Non-MoE weights are returned as-is (matching the original checkpoint
    1:1).  MoE routed-expert weights are **fused**: the checkpoint stores
    ``gate_proj`` and ``up_proj`` separately per expert — the loader
    concatenates them (gate first, up second) to form the w13 (gate_up)
    weight, then stacks all ``n_routed_experts`` into a single 3-D tensor
    ``[E, 2*intermediate, hidden]``.  ``down_proj`` is stacked as-is into
    ``[E, hidden, intermediate]``.  Output keys match the model's
    ``nn.Parameter`` names (``experts.up_proj.weight``, etc.).
    """

    INDEX_FILE = "model.safetensors.index.json"

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        model_dir: str,
    ) -> None:
        """Initialize the loader.

        Args:
            model_args: GLM5.2 model configuration. Retained for downstream
                callers / sanity checks; no transformation is performed.
            model_dir: Path to a HuggingFace-format model directory
                containing ``*.safetensors`` shards (and optionally an
                index file).
        """
        self.model_args = model_args
        self.model_dir = model_dir

    def _check_dir(self) -> None:
        if not os.path.isdir(self.model_dir):
            raise ValueError(f"Model directory does not exist: {self.model_dir}")

    def _load_via_index(self) -> Dict[str, torch.Tensor]:
        """Load shards listed in ``model.safetensors.index.json``."""
        index_path = os.path.join(self.model_dir, self.INDEX_FILE)
        if not os.path.exists(index_path):
            return {}

        with open(index_path, "r") as f:
            index = json.load(f)

        weight_map = index.get("weight_map", {})
        if not weight_map:
            return {}

        shard_files = sorted(set(weight_map.values()))
        weight_dict: Dict[str, torch.Tensor] = {}
        for shard_file in shard_files:
            shard_path = os.path.join(self.model_dir, shard_file)
            if not os.path.exists(shard_path):
                raise FileNotFoundError(
                    f"Shard file listed in index not found: {shard_path}"
                )
            weight_dict.update(load_file(shard_path, device="cpu"))
        return weight_dict

    def _load_via_glob(self) -> Dict[str, torch.Tensor]:
        """Load all ``model-*.safetensors`` (and single-file) shards."""
        shard_files = sorted(
            glob(os.path.join(self.model_dir, "model-*.safetensors"))
        )
        single_file = os.path.join(self.model_dir, "model.safetensors")
        if os.path.exists(single_file) and single_file not in shard_files:
            shard_files.append(single_file)

        weight_dict: Dict[str, torch.Tensor] = {}
        for shard_path in shard_files:
            weight_dict.update(load_file(shard_path, device="cpu"))
        return weight_dict

    def load(self, device: str = "cpu") -> Dict[str, torch.Tensor]:
        """Load all GLM5.2 weights and return them as a ``weight_dict``.

        Args:
            device: Target device for the loaded tensors. ``"cpu"`` by
                default. Use ``"npu"`` or ``"cuda"`` for immediate device
                placement.

        Returns:
            Dictionary mapping original HuggingFace parameter names to
            ``torch.Tensor`` objects, exactly as stored in the checkpoint.

        Raises:
            ValueError: If the model directory does not exist.
            FileNotFoundError: If a shard listed in the index is missing.
            RuntimeError: If no safetensors files are found.
        """
        self._check_dir()

        # Prefer the index file for deterministic ordering; fall back to glob.
        weight_dict = self._load_via_index()
        if not weight_dict:
            weight_dict = self._load_via_glob()

        if not weight_dict:
            raise RuntimeError(
                f"No safetensors weights found in {self.model_dir}. "
                f"Expected `model.safetensors` or `model-*.safetensors` shards."
            )

        final_weight_dict = {}
        n_layers = self.model_args.num_hidden_layers
        n_dense_layers = self.model_args.first_k_dense_replace
    
        # Non-layer tensors (embedding, norm, lm_head)
        for k, v in weight_dict.items():
            if k.find("model.layers.") == -1:
                final_weight_dict[k] = v.to(device)

        # Per-layer tensors
        for layer_idx in range(n_layers):
            prefix = f"model.layers.{layer_idx}."
            for k, v in weight_dict.items():
                if k.find(prefix) != -1:
                    final_weight_dict[k] = v.to(device)

        n_routed_experts = self.model_args.n_routed_experts
        n_dense_layers = self.model_args.first_k_dense_replace

        for layer_idx in range(n_layers):
            if layer_idx < n_dense_layers:
                continue
            prefix = f"model.layers.{layer_idx}.mlp.experts."
            shared_prefix = f"model.layers.{layer_idx}.mlp.shared_experts."

            # Output keys must match the model's parameter names exactly.
            # Glm52MoEExpert.up_proj  -> W4A8GroupedLinear (is_gate_up=True)
            #   parameter: up_proj.weight       [E, 2*intermediate, hidden]
            #   parameter: up_proj.weight_scale [E, 2*intermediate/block_size]
            # Glm52MoEExpert.down_proj -> W4A8GroupedLinear (is_gate_up=False)
            #   parameter: down_proj.weight       [E, hidden, intermediate]
            #   parameter: down_proj.weight_scale [E, hidden/block_size]
            w13_weight_out = prefix + "up_proj.weight"
            w13_scale_out  = prefix + "up_proj.weight_scale"
            w2_weight_out  = prefix + "down_proj.weight"
            w2_scale_out   = prefix + "down_proj.weight_scale"

            fused_w13_weight = []
            fused_w13_weight_scale = []
            fused_w2_weight = []
            fused_w2_weight_scale = []

            for expert_idx in range(n_routed_experts):
                # ----------------------------------------------------------------
                # w13 (gate_up): HF checkpoint stores gate_proj and up_proj
                # SEPARATELY (confirmed via modelslim_config "glm_moe_dsa").
                # vLLM fuses them: gate_proj → w1 (first half), up_proj → w3
                # (second half).  We replicate that here with cat(dim=0).
                # ----------------------------------------------------------------
                gate_w_key = prefix + f"{expert_idx}.gate_proj.weight"
                gate_s_key = prefix + f"{expert_idx}.gate_proj.weight_scale"
                up_w_key   = prefix + f"{expert_idx}.up_proj.weight"
                up_s_key   = prefix + f"{expert_idx}.up_proj.weight_scale"

                gate_w = weight_dict[gate_w_key]
                up_w   = weight_dict[up_w_key]
                # Concatenate along output dim (dim=0): [intermediate, hidden]
                # → [2*intermediate, hidden]
                fused_w13_weight.append(torch.cat([gate_w, up_w], dim=0))

                # Scale: same concatenation (gate scale first, up scale second)
                if gate_s_key in weight_dict and up_s_key in weight_dict:
                    gate_s = weight_dict[gate_s_key]
                    up_s   = weight_dict[up_s_key]
                    fused_w13_weight_scale.append(torch.cat([gate_s, up_s], dim=0))
                else:
                    # Fallback: if separate gate/up scales are absent, use
                    # up_proj.weight_scale alone (covers pre-fused checkpoint).
                    fused_w13_weight_scale.append(weight_dict[up_s_key])

                # ----------------------------------------------------------------
                # w2 (down_proj): single projection, no fusion needed.
                # ----------------------------------------------------------------
                w2_weight_in = prefix + f"{expert_idx}.down_proj.weight"
                w2_scale_in  = prefix + f"{expert_idx}.down_proj.weight_scale"
                fused_w2_weight.append(weight_dict[w2_weight_in])
                fused_w2_weight_scale.append(weight_dict[w2_scale_in])
            
            shared_up_weight_key = shared_prefix + f"up_proj.weight"
            shared_up_weight_scale_key = shared_prefix + f"up_proj.weight_scale"
            shared_gate_weight_key = shared_prefix + f"gate_proj.weight"
            shared_gate_weight_scale_key = shared_prefix + f"gate_proj.weight_scale"
            shared_gate_up_weight_key  = shared_prefix + f"gate_up_proj.weight"
            shared_gate_up_weight_scale_key = shared_prefix + f"gate_up_proj.weight_scale"
            shared_down_weight_key = shared_prefix + f"down_proj.weight"
            shared_down_weight_scale_key = shared_prefix + f"down_proj.weight_scale"

            shared_gate_weight = weight_dict[shared_gate_weight_key]
            shared_gate_weight_scale = weight_dict[shared_gate_weight_scale_key]
            shared_up_weight = weight_dict[shared_up_weight_key]
            shared_up_weight_scale = weight_dict[shared_up_weight_scale_key]
            shared_down_weight = weight_dict[shared_down_weight_key]
            shared_down_weight_scale = weight_dict[shared_down_weight_scale_key]

            # Stack across experts: [E, ...]
            fused_w13_weight       = torch.stack(fused_w13_weight, dim=0)
            fused_w13_weight_scale = torch.stack(fused_w13_weight_scale, dim=0)
            fused_w2_weight        = torch.stack(fused_w2_weight, dim=0)
            fused_w2_weight_scale  = torch.stack(fused_w2_weight_scale, dim=0)

            ACL_FORMAT_FRACTAL_NZ = 29
            a0, b0 = 16, 32

            fused_w13_weight = fused_w13_weight.transpose(1, 2).clone().npu()
            fused_w13_weight = torch_npu.npu_format_cast(fused_w13_weight, ACL_FORMAT_FRACTAL_NZ)
            fused_w13_weight = fused_w13_weight.reshape([fused_w13_weight.shape[0], fused_w13_weight.shape[1] // a0, fused_w13_weight.shape[2] // b0, a0, b0])
            fused_w2_weight = fused_w2_weight.transpose(1, 2).clone().npu()
            fused_w2_weight = torch_npu.npu_format_cast(fused_w2_weight, ACL_FORMAT_FRACTAL_NZ)
            fused_w2_weight = fused_w2_weight.reshape([fused_w2_weight.shape[0], fused_w2_weight.shape[1] // b0, fused_w2_weight.shape[2] // a0, a0, b0])

            shared_gate_up_weight = torch.cat((shared_gate_weight, shared_up_weight), 0)
            shared_gate_up_weight = shared_gate_up_weight.transpose(0, 1).clone().npu()
            shared_gate_up_weight = torch_npu.npu_format_cast(shared_gate_up_weight, ACL_FORMAT_FRACTAL_NZ)
            print(f"[loader][NZ]{shared_gate_up_weight.shape=}", flush=True)
            shared_gate_up_weight = shared_gate_up_weight.reshape([shared_gate_up_weight.shape[0] // a0, shared_gate_up_weight.shape[1] // b0, a0, b0])
            print(f"[loader][NZ1]{shared_gate_up_weight.shape=}", flush=True)
            shared_down_weight = shared_down_weight.transpose(0, 1).clone().npu()
            shared_down_weight = torch_npu.npu_format_cast(shared_down_weight, ACL_FORMAT_FRACTAL_NZ)
            print(f"[loader][NZ]{shared_down_weight.shape=}", flush=True)
            shared_down_weight = shared_down_weight.reshape([shared_down_weight.shape[0] // b0, shared_down_weight.shape[1] // a0, a0, b0])
            print(f"[loader][NZ1]{shared_down_weight.shape=}", flush=True)

            fused_w13_weight_scale = fused_w13_weight_scale.reshape([fused_w13_weight_scale.shape[0], fused_w13_weight_scale.shape[1], fused_w13_weight_scale.shape[2] // 2, 2])
            fused_w2_weight_scale = fused_w2_weight_scale.reshape([fused_w2_weight_scale.shape[0], fused_w2_weight_scale.shape[1], fused_w2_weight_scale.shape[2] // 2, 2])

            shared_gate_up_weight_scale = torch.cat((shared_gate_weight_scale, shared_up_weight_scale), 0)
            shared_gate_up_weight_scale = shared_gate_up_weight_scale.reshape([shared_gate_up_weight_scale.shape[0], shared_gate_up_weight_scale.shape[1] // 2, 2])
            shared_down_weight_scale = shared_down_weight_scale.reshape([shared_down_weight_scale.shape[0], shared_down_weight_scale.shape[1] // 2, 2])

            final_weight_dict[w13_weight_out] = fused_w13_weight.to(device)
            final_weight_dict[w13_scale_out]  = fused_w13_weight_scale.to(device)
            final_weight_dict[w2_weight_out]  = fused_w2_weight.to(device)
            final_weight_dict[w2_scale_out]   = fused_w2_weight_scale.to(device)
            # print(f"{shared_up_weight_key=}")
            # print(f"{shared_down_weight_key=}")
            final_weight_dict[shared_gate_up_weight_key] = shared_gate_up_weight.to(device)
            final_weight_dict[shared_down_weight_key] = shared_down_weight.to(device)
            final_weight_dict[shared_gate_up_weight_scale_key] = shared_gate_up_weight_scale.to(device)
            final_weight_dict[shared_down_weight_scale_key] = shared_down_weight_scale.to(device)

            # Remove the now-fused per-expert keys to avoid stale duplicates.
            for expert_idx in range(n_routed_experts):
                for suffix in (
                    "gate_proj.weight", "gate_proj.weight_scale",
                    "up_proj.weight", "up_proj.weight_scale",
                    "down_proj.weight", "down_proj.weight_scale",
                ):
                    stale_key = prefix + f"{expert_idx}.{suffix}"
                    final_weight_dict.pop(stale_key, None)

        weight_dict = final_weight_dict
        return weight_dict


def _is_dense_mlp_weight(key: str, layer_idx: int) -> bool:
    """Check if a key is a DenseMLP quantized linear weight (uses batchmatmul)."""
    prefix = f"model.layers.{layer_idx}.mlp."
    return any(
        key == f"{prefix}{proj}.{suffix}"
        for proj in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale")
    )


def load_glm5_2_weights(
    model_dir: str,
    model_args: Optional[ModelArgsGLM5] = None,
    device: str = "cpu",
    tp_size: int = 1,
    tp_rank: int = 0,
) -> Dict[str, torch.Tensor]:
    """Convenience wrapper to load GLM5.2 weights into a ``weight_dict``.

    Args:
        model_dir: Path to a HuggingFace-format GLM5.2 model directory.
        model_args: Optional ``ModelArgsGLM5`` instance. Defaults to a
            fresh instance if ``None``.
        device: Target device (``"cpu"`` by default).
        tp_size: Tensor parallelism degree (1 = no TP).
        tp_rank: Rank within the TP group.

    Returns:
        Dictionary mapping original parameter names to tensors.
        Dense MLP quantized weights are converted to NZ format via
        ``npu_format_cast``, matching what vLLM provides downstream.
    """
    print(f"[load_glm5_2_weights]{tp_size=}", flush=True)
    if model_args is None:
        model_args = ModelArgsGLM5()
    weight_dict = WeightLoader(model_args, model_dir).load(device=device)

    n_dense = model_args.first_k_dense_replace
    n_layers = model_args.num_hidden_layers

    # ── TP splitting (before format_cast) ────────────────────────────────
    def safe_clone(t):
        try:
            return t.clone()
        except Exception:
            return t
    if tp_size > 1:
        wkeys = weight_dict.keys()
        print(f"{wkeys=}", flush=True)

        # lm_head: column parallel (split dim 0 = vocab_size)
        w_key = "lm_head.weight"
        if w_key in weight_dict:
            w = weight_dict[w_key]
            n_part = w.shape[0] // tp_size
            weight_dict[w_key] = w[tp_rank * n_part:(tp_rank + 1) * n_part]

        for layer_idx in range(n_layers):
            # Attention TP splitting (all layers have attention)
            # q_b_proj: column parallel (split dim 0)
            w_key = f"model.layers.{layer_idx}.self_attn.q_b_proj.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[0] // tp_size
                weight_dict[w_key] = w[tp_rank * n_part:(tp_rank + 1) * n_part]
            s_key = f"model.layers.{layer_idx}.self_attn.q_b_proj.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                n_part = s.shape[0] // tp_size
                weight_dict[s_key] = s[tp_rank * n_part:(tp_rank + 1) * n_part]

            # kv_b_proj: column parallel (split dim 0)
            w_key = f"model.layers.{layer_idx}.self_attn.kv_b_proj.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[0] // tp_size
                weight_dict[w_key] = w[tp_rank * n_part:(tp_rank + 1) * n_part]

            # o_proj: row parallel (split dim 1)
            w_key = f"model.layers.{layer_idx}.self_attn.o_proj.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                k_part = w.shape[1] // tp_size
                weight_dict[w_key] = w[:, tp_rank * k_part:(tp_rank + 1) * k_part]
            s_key = f"model.layers.{layer_idx}.self_attn.o_proj.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                k_part = s.shape[1] // tp_size
                weight_dict[s_key] = s[:, tp_rank * k_part:(tp_rank + 1) * k_part]

        for layer_idx in range(n_dense):
            # Column parallel: gate/up — split dim 0 (N)
            for proj in ("gate_proj", "up_proj"):
                w_key = f"model.layers.{layer_idx}.mlp.{proj}.weight"
                if w_key in weight_dict:
                    w = weight_dict[w_key]
                    n_part = w.shape[0] // tp_size
                    weight_dict[w_key] = w[tp_rank * n_part:(tp_rank + 1) * n_part].clone()

                s_key = f"model.layers.{layer_idx}.mlp.{proj}.weight_scale"
                if s_key in weight_dict:
                    s = weight_dict[s_key]
                    n_part = s.shape[0] // tp_size
                    weight_dict[s_key] = s[tp_rank * n_part:(tp_rank + 1) * n_part].clone()
            # Row parallel: down — split dim 1 (K)
            w_key = f"model.layers.{layer_idx}.mlp.down_proj.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                k_part = w.shape[1] // tp_size
                weight_dict[w_key] = w[:, tp_rank * k_part:(tp_rank + 1) * k_part].clone()
                print(f"{weight_dict[w_key].shape=}")

            s_key = f"model.layers.{layer_idx}.mlp.down_proj.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                kg_part = s.shape[1] // tp_size
                weight_dict[s_key] = s[:, tp_rank * kg_part:(tp_rank + 1) * kg_part].clone()
                print(f"{weight_dict[s_key].shape=}")
        print(f"{n_dense=}, {n_layers=}", flush=True)
        for layer_idx in range(n_dense, n_layers):
            print(f"{layer_idx=}",flush=True)
            #for expert_idx in range(model_args.n_routed_experts):
            proj = "up_proj"
            w_key = f"model.layers.{layer_idx}.mlp.experts.{proj}.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[2] // tp_size
                weight_dict[w_key] = safe_clone(w[:, :,tp_rank * n_part:(tp_rank + 1) * n_part,:,:])
                print(f"{weight_dict[w_key].shape=}")

            s_key = f"model.layers.{layer_idx}.mlp.experts.{proj}.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                n_part = s.shape[1] // tp_size
                weight_dict[s_key] = safe_clone(s[:, tp_rank * n_part:(tp_rank + 1) * n_part,:,:])
                print(f"{weight_dict[s_key].shape=}")
            
            proj = "down_proj"
            w_key = f"model.layers.{layer_idx}.mlp.experts.{proj}.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[1] // tp_size
                weight_dict[w_key] = safe_clone(w[:, tp_rank * n_part:(tp_rank + 1) * n_part, :, :, :])
                print(f"{weight_dict[w_key].shape=}")

            s_key = f"model.layers.{layer_idx}.mlp.experts.{proj}.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                n_part = s.shape[2] // tp_size
                weight_dict[s_key] = safe_clone(s[:,:, tp_rank * n_part:(tp_rank + 1) * n_part,:])
                print(f"{weight_dict[s_key].shape=}")

            #shared experts
            proj ="gate_up_proj"
            w_key = f"model.layers.{layer_idx}.mlp.shared_experts.{proj}.weight"
            print(f"[shared]gate_up_proj {w_key =}",flush=True)
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[1] // tp_size
                weight_dict[w_key] = safe_clone(w[ :,tp_rank * n_part:(tp_rank + 1) * n_part,:,:])
                print(f"{weight_dict[w_key].shape=}")

            s_key = f"model.layers.{layer_idx}.mlp.shared_experts.{proj}.weight_scale"
            print(f"[shared]gate_up_proj {s_key =}",flush=True)
            if s_key in weight_dict:
                s = weight_dict[s_key]
                n_part = s.shape[0] // tp_size
                weight_dict[s_key] = safe_clone(s[tp_rank * n_part:(tp_rank + 1) * n_part,:,:])
                print(f"{weight_dict[s_key].shape=}")
            
            proj ="down_proj"
            w_key = f"model.layers.{layer_idx}.mlp.shared_experts.{proj}.weight"
            print(f"[shared]down_proj {w_key =}",flush=True)
            if w_key in weight_dict:
                w = weight_dict[w_key]
                n_part = w.shape[0] // tp_size
                weight_dict[w_key] = safe_clone(w[tp_rank * n_part:(tp_rank + 1) * n_part, :, :, :])
                print(f"{weight_dict[w_key].shape=}")

            s_key = f"model.layers.{layer_idx}.mlp.shared_experts.{proj}.weight_scale"
            print(f"[shared]down_proj {s_key =}",flush=True)
            if s_key in weight_dict:
                s = weight_dict[s_key]
                n_part = s.shape[1] // tp_size
                weight_dict[s_key] = safe_clone(s[:, tp_rank * n_part:(tp_rank + 1) * n_part,:])
                print(f"{weight_dict[s_key].shape=}")

    # ── Convert DenseMLP quantized weights to NZ format ──────────────────
    # Checkpoint stores FP4 packed weight as 2D [N, K/2] uint8.
    # The batchmatmul kernel needs 4D NZ format [N/16, K/32, 16, 32].
    # This matches what vLLM provides after its process_weights_after_loading.
    for layer_idx in range(n_dense):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w_key = f"model.layers.{layer_idx}.mlp.{proj}.weight"
            if w_key in weight_dict:
                w = weight_dict[w_key]
                w = torch_npu.npu_format_cast(
                    w, 29,
                    customize_dtype=torch.float8_e4m3fn,
                    input_dtype=torch_npu.float4_e2m1fn_x2,
                )
                # npu_format_cast keeps PyTorch shape 2D; manually reshape to 4D NZ.
                n, k = w.shape
                weight_dict[w_key] = w.view(n // 16, k // 32, 16, 32)

            # ── Scale: checkpoint [N, S] → kernel [N, ceil(K/64), 2] ────
            # The kernel's MX scale layout uses group_size=64 with
            # MX_SCALE_COPY_GROUP_NUM=2 copies per group for vectorized access.
            s_key = f"model.layers.{layer_idx}.mlp.{proj}.weight_scale"
            if s_key in weight_dict:
                s = weight_dict[s_key]
                # Activation K for each projection:
                #   gate/up: hidden_size (not halved by dynamic_mx_quant, not TP-split)
                #   down:    ffn_size // tp_size (row-parallel, split by TP + column-parallel cascade)
                ffn_size = model_args.intermediate_size // 2
                k_dim = (
                    model_args.hidden_size
                    if proj in ("gate_proj", "up_proj")
                    else ffn_size // tp_size
                )
                n_groups_kernel = (k_dim + 63) // 64  # ceil(K / 64)
                n_groups_ckpt = s.shape[-1]

                if n_groups_ckpt != n_groups_kernel:
                    # Checkpoint stores finer-grained scales (e.g. group_size=16).
                    # Merge adjacent groups via max (conservative for E8M0).
                    factor = n_groups_ckpt // n_groups_kernel
                    s = s.reshape(*s.shape[:-1], n_groups_kernel, factor).amax(dim=-1)

                # Add MX scale copy group dimension: [N, ceil(K/64)] → [N, ceil(K/64), 2]
                weight_dict[s_key] = s.unsqueeze(-1).expand(-1, -1, 2).clone()

    return weight_dict
