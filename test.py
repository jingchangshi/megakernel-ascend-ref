#!/usr/bin/env python3
"""Smoke tests for Triton and compiled AscendC operators.

Run from the repository root after:
    source set_env.sh
    pip install -e .
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


TRITON_OPS = ("add", "matmul", "silu_mul_up")
ASCENDC_OPS = ("matmul", "rms_norm")


def _ensure_repo_python_on_path() -> None:
    repo_root = Path(__file__).resolve().parent
    python_dir = repo_root / "python"
    if str(python_dir) not in sys.path:
        sys.path.insert(0, str(python_dir))


def _setup_device(device_id: int):
    import torch
    import torch_npu

    torch.npu.set_device(device_id)
    return torch


def print_diagnostics() -> None:
    print("[diagnose] python=", sys.executable)
    print("[diagnose] ASCEND_TOOLKIT_HOME=", os.environ.get("ASCEND_TOOLKIT_HOME", ""))
    print("[diagnose] TRITON_CACHE_DIR=", os.environ.get("TRITON_CACHE_DIR", ""))

    bishengir_opt = shutil.which("bishengir-opt")
    print("[diagnose] bishengir-opt=", bishengir_opt or "<not found in PATH>")
    if bishengir_opt:
        try:
            result = subprocess.run(
                [bishengir_opt, "--version"],
                check=False,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=5,
            )
            print("[diagnose] bishengir-opt --version:")
            print(result.stdout.strip() or "<no output>")
        except Exception as exc:
            print(f"[diagnose] failed to query bishengir-opt version: {exc}")

    try:
        import triton

        print("[diagnose] triton=", getattr(triton, "__version__", "<unknown>"))
        print("[diagnose] triton file=", getattr(triton, "__file__", "<unknown>"))
    except Exception as exc:
        print(f"[diagnose] failed to import triton: {exc}")

    try:
        import triton.backends.ascend.compiler as ascend_compiler

        print("[diagnose] triton ascend compiler=", ascend_compiler.__file__)
    except Exception as exc:
        print(f"[diagnose] failed to import triton ascend compiler: {exc}")


def _is_mlir_bytecode_mismatch(exc: BaseException) -> bool:
    text = str(exc)
    return (
        "dialect 'func' does not implement the bytecode interface" in text
        or "MLIR22.0.0git" in text
        or "BytecodeToLinalgIRByBishengirOpt" in text
    )


def _make_inputs(torch, op: str, rows: int, cols: int, out_cols: int):
    torch.manual_seed(0)
    lhs = torch.randn(rows, cols, dtype=torch.bfloat16, device="npu")
    rhs_rows = out_cols if op == "matmul" else rows
    rhs = torch.randn(rhs_rows, cols, dtype=torch.bfloat16, device="npu")
    return lhs, rhs


def _run_op(torch, op: str, lhs, rhs):
    if op == "add":
        return torch.ops.mk_triton.add(lhs, rhs)
    if op == "matmul":
        return torch.ops.mk_triton.matmul(lhs, rhs)
    return torch.ops.mk_triton.silu_mul_up(lhs, rhs)


def _reference(torch, op: str, lhs, rhs):
    if op == "add":
        return lhs + rhs
    if op == "matmul":
        return torch.nn.functional.linear(lhs.float(), rhs.float()).to(lhs.dtype)
    return (lhs.float() * torch.sigmoid(lhs.float()) * rhs.float()).to(lhs.dtype)


def run_eager(
    torch, op: str, rows: int, cols: int, out_cols: int, atol: float, rtol: float
) -> None:
    import blockrt  # noqa: F401
    import blockrt.ops.triton  # noqa: F401

    lhs, rhs = _make_inputs(torch, op, rows, cols, out_cols)
    out = _run_op(torch, op, lhs, rhs)
    torch.npu.synchronize()

    ref = _reference(torch, op, lhs, rhs)
    max_err = (out.float() - ref.float()).abs().max().item()
    print(f"[eager] op={op} max_err={max_err}")
    if not torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol):
        raise RuntimeError(
            f"eager Triton {op} failed: max_err={max_err}, atol={atol}, rtol={rtol}"
        )
    print("[eager] passed")


def run_megakernel(torch, op: str, rows: int, cols: int, out_cols: int) -> None:
    import blockrt  # noqa: F401
    import blockrt.ops.triton  # noqa: F401
    from blockrt.runtime.tracer import DAGCapture

    lhs, rhs = _make_inputs(torch, op, rows, cols, out_cols)

    with DAGCapture() as capture:
        out = _run_op(torch, op, lhs, rhs)
    
    out.fill_(123.0)

    print(f"[megakernel] captured_nodes={len(capture._nodes)}")
    for node in capture._nodes:
        print(
            "[megakernel] "
            f"op={node.op_name} reg={node.op_reg_name} "
            f"kernel={node.kernel_name} type={node.kernel_bundle.kernel_type}"
        )

    runtime = capture.build(device_id=int(os.environ.get("DEVICE_ID", "0")))
    runtime.run()
    torch.npu.synchronize()
    ref = _reference(torch, op, lhs, rhs)
    max_err = (out.float() - ref.float()).abs().max().item()
    sentinel_count = torch.count_nonzero(out == 123.0).item()
    print(f"[megakernel] op={op} max_err={max_err}")
    print("out_abs_max =", out.float().abs().max().item())
    print("ref_abs_max =", ref.float().abs().max().item())
    print("out_nonzero =", torch.count_nonzero(out).item() / out.numel())
    print("sentinel_remaining = ", torch.count_nonzero(out == 123.0).item() / out.numel())
    if not torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2):
        raise RuntimeError(
            f"megakernel {op} failed: max_err={max_err}."
        )
    print("[megakernel] build/run passed")


def run_ascendc_megakernel(
    torch, op: str, rows: int, cols: int, out_cols: int,
    atol: float, rtol: float, device_id: int, dtype: str,
) -> None:
    import blockrt  # noqa: F401
    import blockrt.ops.ascendc  # noqa: F401
    from blockrt.runtime.tracer import DAGCapture

    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")

    torch.manual_seed(0)
    if op == "matmul":
        if out_cols <= 0:
            raise ValueError("out-cols must be positive")
        if dtype == "fp32":
            raise RuntimeError(
                "generic `matmul` no longer supports FP32 inputs; "
                "FP32 routing is handled by `matmul_f32_bf16` (gate) instead"
            )
        input_dtype = torch.bfloat16
        host_input = (torch.randn(rows, cols) * 0.1).to(input_dtype)
        host_weight = (torch.randn(cols, out_cols) * 0.1).to(input_dtype)
        device_input = host_input.to("npu")
        device_weight = host_weight.to("npu")
        reference = (host_input.float() @ host_weight.float()).to(torch.bfloat16).float()

        with DAGCapture() as capture:
            output = torch.ops.mk_ascendc.matmul(device_input, device_weight)
        expected_node = ("matmulA5", "tiled_matmulA5")
        if output.dtype != torch.bfloat16:
            raise RuntimeError(f"AscendC matmul output must be BF16, got {output.dtype}")
    else:
        host_input = (torch.randn(rows, cols) * 0.1).to(torch.bfloat16)
        host_gamma = (1.0 + torch.randn(cols) * 0.05).to(torch.bfloat16)
        device_input = host_input.to("npu")
        device_gamma = host_gamma.to("npu")
        input_fp32 = host_input.float()
        reference = input_fp32 * torch.rsqrt(
            input_fp32.square().mean(dim=-1, keepdim=True) + 1e-6
        ) * host_gamma.float()

        with DAGCapture() as capture:
            output = torch.ops.mk_ascendc.rms_norm(
                device_input, device_gamma, 1e-6
            )
        expected_node = ("rms_norm", "rms_norm_forward")

    if len(capture._nodes) != 1:
        raise RuntimeError(f"expected one captured node, got {len(capture._nodes)}")
    node = capture._nodes[0]
    if node.is_triton or (node.op_reg_name, node.kernel_name) != expected_node:
        raise RuntimeError(
            "captured the wrong backend/node: "
            f"is_triton={node.is_triton}, op={node.op_reg_name}, "
            f"kernel={node.kernel_name}, expected={expected_node}"
        )

    output.fill_(123.0)
    print(f"[megakernel] captured_nodes={len(capture._nodes)}")
    for node in capture._nodes:
        print(
            "[megakernel] backend=AscendC "
            f"op={node.op_name} reg={node.op_reg_name} "
            f"kernel={node.kernel_name} type={node.kernel_bundle.kernel_type}"
        )

    runtime = capture.build(device_id=device_id)
    sentinel_before_run = torch.count_nonzero(output == 123.0).item()
    if sentinel_before_run != output.numel():
        raise RuntimeError("capture.build() modified the output before runtime.run()")

    runtime.run()
    torch.npu.synchronize()
    actual = output.float().cpu()
    max_err = (actual - reference).abs().max().item()
    print(f"[megakernel] op={op} max_err={max_err}")
    if not torch.allclose(actual, reference, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"AscendC megakernel {op} failed: max_err={max_err}, "
            f"atol={atol}, rtol={rtol}"
        )
    print("[megakernel] build/run passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=tuple(dict.fromkeys(TRITON_OPS + ASCENDC_OPS)),
        default="silu_mul_up",
    )
    parser.add_argument("--backend", choices=("triton", "ascendc"), default="triton")
    parser.add_argument("--mode", choices=("eager", "megakernel", "both"), default="both")
    parser.add_argument("--rows", type=int, default=1)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--out-cols", type=int, default=512)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device-id", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()

    _ensure_repo_python_on_path()
    if args.diagnose:
        print_diagnostics()

    supported_ops = TRITON_OPS if args.backend == "triton" else ASCENDC_OPS
    if args.op not in supported_ops:
        parser.error(f"{args.backend} backend does not support --op {args.op}")
    if args.backend == "ascendc" and args.mode != "megakernel":
        parser.error(
            f"AscendC {args.op} currently has no Python eager binding; "
            "use --mode megakernel"
        )

    torch = _setup_device(args.device_id)

    if args.backend == "ascendc":
        run_ascendc_megakernel(
            torch, args.op, args.rows, args.cols, args.out_cols,
            args.atol, args.rtol, args.device_id, args.dtype,
        )
        return 0

    try:
        if args.mode in ("eager", "both"):
            run_eager(
                torch,
                args.op,
                args.rows,
                args.cols,
                args.out_cols,
                args.atol,
                args.rtol,
            )
        if args.mode in ("megakernel", "both"):
            run_megakernel(torch, args.op, args.rows, args.cols, args.out_cols)
    except Exception as exc:
        if _is_mlir_bytecode_mismatch(exc):
            print(
                "[diagnose] Triton Ascend compiler and bishengir-opt look "
                "incompatible; MLIR bytecode generated by Triton cannot be "
                "read by the selected CANN tool."
            )
            print_diagnostics()
        raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
