"""Compare fused RoPE+Quant with the original two-op graph on the same inputs.

Run after sourcing set_env.sh, for example::

    python examples/ops/run_mega_rope_dynamic_quant.py --device 1

Use a fresh working directory / TRITON_CACHE_DIR when modifying kernels, since
the MegaKernel disk cache keys include constexprs but not the kernel source.
"""

import argparse
import os
import tempfile
from pathlib import Path

import torch
import torch_npu
import blockrt.ops
from blockrt.runtime.tracer import DAGCapture

from run_mega_rope_siso import build_cos_sin_cache


def capture(x, cache, positions, rope_dim, neox):
    with DAGCapture() as cap:
        rotated = torch.ops.mk_triton.rope_siso(x, cache, positions, rope_dim, neox)
        quant, scale, _ = torch.ops.mk_ascendc.dynamic_quant_v2(rotated.reshape(-1, x.shape[-1]))
        fused = torch.ops.mk_triton.rope_dynamic_quant(x, cache, positions, rope_dim, neox)
    return cap.build(device_id=torch.npu.current_device()), (quant, scale), fused


def snapshot(outputs):
    quant, scale = outputs
    return quant.view(torch.uint8).cpu().flatten(), scale.cpu().flatten()


def check(actual, expected, label):
    quant, scale = snapshot(actual)
    reference_quant, reference_scale = expected
    mismatches = (quant != reference_quant).sum().item()
    scale_error = (scale - reference_scale).abs().max().item()
    print(f"{label}: FP8 byte mismatches={mismatches}/{quant.numel()}, scale max error={scale_error:.9g}", flush=True)
    torch.testing.assert_close(scale, reference_scale, rtol=0, atol=0, equal_nan=True)
    # +0/-0 and the NaN sign bit may differ without changing the FP8 value.
    actual_values = quant.view(torch.float8_e4m3fn).float()
    reference_values = reference_quant.view(torch.float8_e4m3fn).float()
    if mismatches:
        indices = (quant != reference_quant).nonzero().flatten()[:4]
        print("  differing bytes (fused/reference):", quant[indices].tolist(),
              reference_quant[indices].tolist(), flush=True)
    torch.testing.assert_close(actual_values, reference_values, rtol=0, atol=0, equal_nan=True)


def check_scatter(device):
    """Exercise both fused outputs as graph intermediates, as in the indexer."""
    x = torch.randn(8, 1, 128, dtype=torch.bfloat16, device=device)
    cache = build_cos_sin_cache(16, 64, device)
    positions = torch.arange(8, dtype=torch.int64, device=device)
    slots = torch.tensor([7, 0, 15, 3, 11, 5, 13, 1], dtype=torch.int64, device=device).reshape(-1, 1)
    key_cache = torch.zeros((16, 128), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
    scale_cache = torch.zeros((16, 1), dtype=torch.float32, device=device)
    with DAGCapture() as cap:
        rotated = torch.ops.mk_triton.rope_siso(x, cache, positions, 64, False)
        reference_q, reference_s, _ = torch.ops.mk_ascendc.dynamic_quant_v2(rotated.reshape(-1, 128))
        quant, scale = torch.ops.mk_triton.rope_dynamic_quant(x, cache, positions, 64, False)
        keys = torch.ops.mk_ascendc.scatter_update(key_cache, slots, quant.reshape(-1, 128))
        scales = torch.ops.mk_ascendc.scatter_update(scale_cache, slots, scale.reshape(-1, 1))
    graph = cap.build(device_id=torch.npu.current_device())
    for replay in range(2):
        x.copy_(torch.randn_like(x))
        graph.run()
        q, s = snapshot((reference_q, reference_s))
        expected_q = torch.zeros((16, 128), dtype=torch.uint8)
        expected_s = torch.zeros((16, 1), dtype=torch.float32)
        expected_q[slots.cpu().long().flatten()] = q.reshape(8, 128)
        expected_s[slots.cpu().long().flatten()] = s.reshape(8, 1)
        check((keys, scales), (expected_q.flatten(), expected_s.flatten()), f"scatter replay={replay}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", 0)))
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 33])
    parser.add_argument("--heads", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--rope-dim", type=int, default=64)
    parser.add_argument("--edge-cases", action="store_true",
                        help="Also replay zero, constant, tiny and large inputs, and K-cache scatter")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(20260926)
    device = torch.device(f"npu:{args.device}")
    # Isolate this verification from serving processes and stale kernel caches.
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="mk-rope-quant-") as workdir:
        os.environ["TRITON_CACHE_DIR"] = str(Path(workdir) / "triton")
        os.chdir(workdir)
        try:
            for tokens in args.tokens:
                for heads in args.heads:
                    for neox in (False, True):
                        x = torch.randn(tokens, heads, args.head_dim, device=device, dtype=torch.bfloat16)
                        cache = build_cos_sin_cache(256, args.rope_dim, device)
                        positions = torch.randint(0, 256, (tokens,), device=device, dtype=torch.int64)
                        graph, reference_outputs, fused_outputs = capture(x, cache, positions, args.rope_dim, neox)
                        graph.run()
                        reference = snapshot(reference_outputs)
                        label = f"tokens={tokens} heads={heads} neox={neox}"
                        check(fused_outputs, reference, "graph " + label)
                        eager = torch.ops.mk_triton.rope_dynamic_quant(x, cache, positions, args.rope_dim, neox)
                        check(eager, reference, "eager " + label)
                        # Replays must consume new inputs rather than capture-time data.
                        x.copy_(torch.randn_like(x))
                        graph.run()
                        reference = snapshot(reference_outputs)
                        check(fused_outputs, reference, "replay " + label)
                        if args.edge_cases:
                            positions.zero_()
                            for value in (0.0, 1.0, 2.0 ** -80, 2.0 ** 80):
                                if value in (0.0, 1.0):
                                    x.fill_(value)
                                else:
                                    x.copy_(torch.randn_like(x) * value)
                                graph.run()
                                check(fused_outputs, snapshot(reference_outputs), f"edge value={value} " + label)
                        del graph
            if args.edge_cases:
                check_scatter(device)
        finally:
            os.chdir(original_cwd)
    print("RoPE+Quant accuracy checks passed.", flush=True)


if __name__ == "__main__":
    main()
