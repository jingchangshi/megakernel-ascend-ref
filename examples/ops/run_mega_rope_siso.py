"""rope_siso example — execute ``torch.ops.mk_triton.rope_siso`` and verify against PyTorch.

Usage::

    python examples/ops/run_mega_rope_siso.py
"""

from __future__ import annotations

import os

import torch
import torch_npu
import blockrt.ops  # register torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
from blockrt.runtime.tracer import DAGCapture


def run_rope_siso(
        qk: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        position: torch.Tensor,
        rope_dim: int,
        is_neox_style: bool,
) -> torch.Tensor:
    """Capture and execute rope_siso via the megakernel runtime."""
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.rope_siso(
            qk, cos_sin_cache, position, rope_dim, is_neox_style,
        )
    dag = cap.build()
    dag.run()
    return out


def rope_siso_ref(
        qk: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        position: torch.Tensor,
        rope_dim: int,
        is_neox_style: bool,
) -> torch.Tensor:
    """NumPy/torch reference matching the kernel semantics (out-of-place)."""
    num_tokens, n_h, hd = qk.shape
    rope_dim = rope_dim if rope_dim > 0 else hd
    half = rope_dim // 2

    qk_f = qk.to(torch.float32)
    out = qk_f.clone()
    for i in range(num_tokens):
        pos = int(position[i].item())
        cos = cos_sin_cache[pos, :half].to(torch.float32)
        sin = cos_sin_cache[pos, half:rope_dim].to(torch.float32)
        rope = qk_f[i, :, :rope_dim]  # [n_h, rope_dim]
        if is_neox_style:
            x1 = rope[:, :half]
            x2 = rope[:, half:]
            y1 = x1 * cos - x2 * sin
            y2 = x2 * cos + x1 * sin
            y = torch.cat([y1, y2], dim=-1)
        else:
            x_even = rope[:, 0::2]
            x_odd = rope[:, 1::2]
            y0 = x_even * cos - x_odd * sin
            y1 = x_odd * cos + x_even * sin
            y = torch.stack([y0, y1], dim=-1).reshape(n_h, rope_dim)
        out[i, :, :rope_dim] = y
    return out.to(torch.bfloat16)


def build_cos_sin_cache(max_pos: int, rope_dim: int, device: torch.device) -> torch.Tensor:
    freqs = 1.0 / (10000 ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, freqs)            # [max_pos, half]
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return torch.cat([cos, sin], dim=-1).to(torch.bfloat16).to(device)  # [max_pos, rope_dim]


def run_case(
        device: torch.device,
        num_tokens: int,
        n_h: int,
        hd: int,
        rope_dim: int,
        is_neox_style: bool,
        label: str,
) -> None:
    max_pos = max(num_tokens * 2, 16)
    qk = torch.randn(num_tokens, n_h, hd, device=device, dtype=torch.bfloat16)
    cos_sin_cache = build_cos_sin_cache(max_pos, rope_dim, device)
    position = (torch.arange(num_tokens, device=device) % max_pos).to(torch.int64)

    style = "neox" if is_neox_style else "interleaved"
    print(f"\n  [{label}] qk={tuple(qk.shape)} rope_dim={rope_dim} hd={hd} style={style}")

    out = run_rope_siso(qk, cos_sin_cache, position, rope_dim, is_neox_style)
    ref = rope_siso_ref(qk, cos_sin_cache, position, rope_dim, is_neox_style)

    max_diff = (out.float() - ref.float()).abs().max().item()
    ok = torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
    print(f"    output={tuple(out.shape)} ({out.dtype})  max diff={max_diff:.6e}  match={'OK' if ok else 'FAIL'}")


def run_glm52_pair(device: torch.device) -> None:
    num_tokens, head_dim, rope_dim = 8, 128, 64
    q = torch.randn(num_tokens, 32, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(num_tokens, 1, head_dim, device=device, dtype=torch.bfloat16)
    cache = build_cos_sin_cache(16, rope_dim, device)
    position = torch.arange(num_tokens, device=device, dtype=torch.int64)
    with DAGCapture() as cap:
        q_out = torch.ops.mk_triton.rope_siso(q, cache, position, rope_dim, False)
        k_out = torch.ops.mk_triton.rope_siso(k, cache, position, rope_dim, False)
    dag = cap.build()
    dag.run()
    q_ref = rope_siso_ref(q, cache, position, rope_dim, False)
    k_ref = rope_siso_ref(k, cache, position, rope_dim, False)
    q_diff = (q_out.float() - q_ref.float()).abs().max().item()
    k_diff = (k_out.float() - k_ref.float()).abs().max().item()
    print(f"\n  [glm5.2-pair] q max diff={q_diff:.6e} k max diff={k_diff:.6e}")


def run_glm52_rope_quant(device: torch.device) -> None:
    num_tokens, head_dim, rope_dim = 8, 128, 64
    q = torch.randn(num_tokens, 32, head_dim, device=device, dtype=torch.bfloat16)
    cache = build_cos_sin_cache(16, rope_dim, device)
    position = torch.arange(num_tokens, device=device, dtype=torch.int64)
    with DAGCapture() as cap:
        q_out = torch.ops.mk_triton.rope_siso(q, cache, position, rope_dim, False)
        quant, scale, offset = torch.ops.mk_ascendc.dynamic_quant_v2(
            q_out.reshape(-1, head_dim)
        )
    dag = cap.build()
    dag.run()
    torch.npu.synchronize()
    print(
        f"\n  [glm5.2-rope-quant] output={tuple(quant.shape)} "
        f"scale={tuple(scale.shape)} offset={tuple(offset.shape)}"
    )


def main() -> None:
    device_id = int(os.environ.get("DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    device = torch.device("npu")

    # Case 1: neox, full rotation (rope_dim == hd)
    run_case(device, num_tokens=64, n_h=8, hd=64, rope_dim=64,
             is_neox_style=True, label="neox-full")

    # Case 2: neox, partial rotation (rope_dim < hd) — exercises the un-rotated tail copy
    run_case(device, num_tokens=32, n_h=8, hd=128, rope_dim=64,
             is_neox_style=True, label="neox-partial")

    # Case 3: interleaved style, full rotation
    run_case(device, num_tokens=48, n_h=8, hd=64, rope_dim=64,
             is_neox_style=False, label="interleaved")

    # GLM-5.2 DSA indexer query/key shapes.
    run_case(device, num_tokens=8, n_h=32, hd=128, rope_dim=64,
             is_neox_style=False, label="glm5.2-indexer-q")
    run_case(device, num_tokens=8, n_h=1, hd=128, rope_dim=64,
             is_neox_style=False, label="glm5.2-indexer-k")
    run_glm52_pair(device)
    # run_glm52_rope_quant requires dynamic_quant_v2, which is only built on A5.
    # Skip on A3 (ENABLE_PLATFORM_A5 != ON).
    if os.environ.get("ENABLE_PLATFORM_A5", "OFF").upper() == "ON":
        run_glm52_rope_quant(device)


if __name__ == "__main__":
    main()
