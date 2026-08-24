"""A5 precision test for the GLM-5.2 indexer_rope graph operator."""

import os

import torch
import torch.nn as nn
import torch_npu  # noqa: F401

from blockrt.runtime.tracer import DAGCapture


def interleave_rope_golden(
    position: torch.Tensor,
    x: torch.Tensor,
    compact_cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    cache = compact_cos_sin_cache.index_select(0, position.long())
    cos, sin = cache.float().chunk(2, dim=-1)
    heads = x.float().reshape(x.shape[0], -1, 128)
    rope, nope = heads[..., :64], heads[..., 64:]
    even = rope[..., 0::2]
    odd = rope[..., 1::2]
    out_even = even * cos.unsqueeze(1) - odd * sin.unsqueeze(1)
    out_odd = odd * cos.unsqueeze(1) + even * sin.unsqueeze(1)
    rotated = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return torch.cat((rotated, nope), dim=-1).reshape_as(x.float())


class IndexerRopeTestModule(nn.Module):
    def forward(self, position, query, key, compact_cos_sin_cache):
        return torch.ops.mk_ascendc.indexer_rope(
            position, query, key, compact_cos_sin_cache
        )


def metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float, float]:
    actual = actual.float().cpu().flatten()
    expected = expected.float().cpu().flatten()
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
    rel_l2 = (torch.linalg.vector_norm(actual - expected) /
              torch.linalg.vector_norm(expected).clamp_min(1e-12)).item()
    max_abs = torch.max(torch.abs(actual - expected)).item()
    return cosine, rel_l2, max_abs


def main() -> int:
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    torch.manual_seed(20260822)

    num_tokens = 8
    q_heads = 64
    k_heads = 1
    max_positions = 32
    position = torch.tensor(
        [0, 3, 7, 11, 15, 19, 23, 31], dtype=torch.int64, device=device
    )
    query = torch.randn(
        num_tokens, q_heads * 128, dtype=torch.bfloat16, device=device
    )
    key = torch.randn(
        num_tokens, k_heads * 128, dtype=torch.bfloat16, device=device
    )
    compact_cache = torch.randn(
        max_positions, 64, dtype=torch.bfloat16, device=device
    )

    expected_q = interleave_rope_golden(
        position.cpu(), query.cpu(), compact_cache.cpu()
    )
    expected_k = interleave_rope_golden(
        position.cpu(), key.cpu(), compact_cache.cpu()
    )

    with DAGCapture() as capture:
        actual_q, actual_k = IndexerRopeTestModule()(
            position, query, key, compact_cache
        )
    graph = capture.build(device_id=device_id)
    graph.run()

    passed = True
    for name, actual, expected in (
        ("query", actual_q, expected_q),
        ("key", actual_k, expected_k),
    ):
        cosine, rel_l2, max_abs = metrics(actual, expected)
        ok = cosine >= 0.99999 and rel_l2 <= 5e-3
        passed &= ok
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}: "
            f"cos={cosine:.8f} rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}"
        )

    # The NoPE suffix must be a byte-for-byte passthrough.
    q_nope_exact = torch.equal(
        actual_q.reshape(num_tokens, q_heads, 128)[..., 64:],
        query.reshape(num_tokens, q_heads, 128)[..., 64:],
    )
    k_nope_exact = torch.equal(
        actual_k.reshape(num_tokens, k_heads, 128)[..., 64:],
        key.reshape(num_tokens, k_heads, 128)[..., 64:],
    )
    print(f"[{'PASS' if q_nope_exact else 'FAIL'}] query_nope_passthrough")
    print(f"[{'PASS' if k_nope_exact else 'FAIL'}] key_nope_passthrough")
    passed &= q_nope_exact and k_nope_exact
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
