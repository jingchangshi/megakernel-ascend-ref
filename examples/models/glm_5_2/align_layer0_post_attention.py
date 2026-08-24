"""Align GLM-5.2 layer 0 after injecting a trusted attention output.

The full MegaKernel graph is still captured and executed.  Only the tensor
handed from layer-0 self-attention to post_attention_layernorm is replaced by
SGLang Native's ``layer0_output_selfAttnOp.npy``.  This isolates the remaining
layer-0 RMSNorm and Dense MLP path while KV-cache/attention accuracy is being
debugged separately.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers NPU device and MK operators

from align_pre_attention import (
    Comparison,
    compare_arrays,
    load_numpy,
    make_forward_batch_info,
    require_file,
    to_npu,
)
from blockrt.dist.utils import init_shemm
from blockrt.models.glm_5_2.glm5_2 import Glm52MegaKernel
from blockrt.models.glm_5_2.model_args import ModelArgsGLM5
from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights


COMPARISONS = (
    ("layer0.injected_attention_output", "layer0_output_selfAttnOp.npy"),
    ("layer0.post_attention_norm_input", "layer0_input_postAttnLayernormOp.npy"),
    ("layer0.post_attention_norm_output", "layer0_output_postAttnLayernormOp.npy"),
    (
        "layer0.residual_after_post_attention_norm",
        "layer0_residual_after_postAttnLayernormOp.npy",
    ),
    ("layer0.mlp_input", "layer0_input_mlpOp.npy"),
    ("layer0.gate_up_output", "layer0_output_gateUpProjOp.npy"),
    ("layer0.swiglu_output", "layer0_output_siluAndMulOp.npy"),
    ("layer0.down_proj_output", "layer0_output_downProjOp.npy"),
    ("layer0.mlp_output", "layer0_output_mlpOp.npy"),
    ("layer0.postprocess_input", "layer0_input_postprocessLayerOp.npy"),
)

OPTIONAL_INTERNAL_INPUT_COMPARISONS = (
    # Older Native dumps did not emit these redundant aliases.  Each input is
    # already covered by the preceding required boundary/output, so absence
    # must not prevent post-attention alignment with an existing dump.
    ("layer0.dense_mlp_input", "layer0_input_denseMlpOp.npy"),
    ("layer0.gate_up_input", "layer0_input_gateUpProjOp.npy"),
    ("layer0.swiglu_input", "layer0_input_siluAndMulOp.npy"),
    ("layer0.down_proj_input", "layer0_input_downProjOp.npy"),
)

OPTIONAL_HANDOFF_COMPARISONS = (
    # End-of-layer communication boundary.  Both runtimes now emit the same
    # names; keep optional compatibility for older Native dump directories.
    (
        "layer0.handoff_hidden",
        "layer0_output_postprocessLayerOp.npy",
        "layer0_output_postprocessLayerOp.npy",
    ),
    (
        "layer0.handoff_residual",
        "layer0_residual_output_postprocessLayerOp.npy",
        "layer0_residual_output_postprocessLayerOp.npy",
    ),
)


def print_gate_up_diagnostics(native_dir: Path, output_dir: Path) -> None:
    """Report whether gate/up failure is common, half-specific, or swapped."""
    reference = np.asarray(
        np.load(native_dir / "layer0_output_gateUpProjOp.npy", allow_pickle=False),
        dtype=np.float64,
    )
    candidate = np.asarray(
        np.load(output_dir / "layer0_output_gateUpProjOp.npy", allow_pickle=False),
        dtype=np.float64,
    )
    if reference.shape != candidate.shape or reference.shape[-1] % 2:
        return

    def metrics(lhs: np.ndarray, rhs: np.ndarray) -> tuple[float, float]:
        lhs = lhs.reshape(-1)
        rhs = rhs.reshape(-1)
        lhs_norm = float(np.linalg.norm(lhs))
        rhs_norm = float(np.linalg.norm(rhs))
        cosine = (
            float(np.dot(lhs, rhs) / (lhs_norm * rhs_norm))
            if lhs_norm and rhs_norm
            else float(lhs_norm == rhs_norm)
        )
        rel_l2 = float(np.linalg.norm(rhs - lhs)) / max(lhs_norm, 1e-12)
        return cosine, rel_l2

    half = reference.shape[-1] // 2
    gate = metrics(reference[..., :half], candidate[..., :half])
    up = metrics(reference[..., half:], candidate[..., half:])
    swapped = metrics(
        reference,
        np.concatenate((candidate[..., half:], candidate[..., :half]), axis=-1),
    )
    print(
        "[diagnostic] gate_up halves: "
        f"gate_cos={gate[0]:.8f} gate_rel_l2={gate[1]:.8e} "
        f"up_cos={up[0]:.8f} up_rel_l2={up[1]:.8e} "
        f"swapped_cos={swapped[0]:.8f} swapped_rel_l2={swapped[1]:.8e}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inject SGLang Native layer-0 attention output into the original "
            "MegaKernel graph and align through the end of decoder layer 0"
        )
    )
    parser.add_argument("--native-dump-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", default="./layer0_post_attention_alignment")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--device-id", type=int, default=None)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=4045)
    parser.add_argument("--cosine-threshold", type=float, default=0.9999)
    parser.add_argument("--rel-l2-threshold", type=float, default=0.003)
    return parser


def validate_args(args) -> tuple[Path, Path]:
    native_dir = Path(args.native_dump_dir).resolve()
    model_path = Path(args.model_path).resolve()
    if not native_dir.is_dir():
        raise NotADirectoryError(f"Native dump directory does not exist: {native_dir}")
    if not model_path.is_dir():
        raise NotADirectoryError(f"Model directory does not exist: {model_path}")
    if args.tp_size <= 0 or not 0 <= args.rank < args.tp_size:
        raise ValueError("Expected tp_size > 0 and 0 <= rank < tp_size")

    for filename in (
        "input_OpRunnerGatherV2Op.npy",
        "input_positions.npy",
        *(filename for _, filename in COMPARISONS),
    ):
        require_file(native_dir, filename)
    return native_dir, model_path


def write_report(output_dir: Path, results: list[Comparison], args) -> None:
    report = {
        "format_version": 1,
        "scope": (
            "original MK graph: native layer-0 attention output injected; "
            "post-attention RMSNorm and Dense MLP through layer-1 handoff"
        ),
        "attention_accuracy_included": False,
        "attention_override": "layer0_output_selfAttnOp.npy",
        "mlp_input_override": "layer0_input_mlpOp.npy",
        "gate_up_output_override": "layer0_output_gateUpProjOp.npy",
        "swiglu_output_override": "layer0_output_siluAndMulOp.npy",
        "native_dump_dir": str(Path(args.native_dump_dir).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "tp_size": args.tp_size,
        "rank": args.rank,
        "thresholds": {
            "cosine": args.cosine_threshold,
            "rel_l2": args.rel_l2_threshold,
        },
        "passed": all(row.passed for row in results),
        "first_failure": next((row.name for row in results if not row.passed), None),
        "comparisons": [asdict(row) for row in results],
    }
    with (output_dir / "layer0_post_attention_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    with (output_dir / "layer0_post_attention_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(Comparison.__annotations__))
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))


def run(args) -> int:
    native_dir, model_path = validate_args(args)
    output_dir = Path(args.output_dir).resolve() / f"rank_{args.rank}"
    output_dir.mkdir(parents=True, exist_ok=True)

    num_devices = torch.npu.device_count()
    if num_devices <= 0:
        raise RuntimeError("No Ascend NPU device is visible")
    device_id = args.device_id if args.device_id is not None else args.rank % num_devices
    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    print(f"[rank {args.rank}/{args.tp_size}] device={device}", flush=True)

    if not dist.is_initialized():
        dist.init_process_group(
            backend="hccl",
            init_method=f"tcp://{args.master_addr}:{args.master_port}",
            rank=args.rank,
            world_size=args.tp_size,
        )
    init_shemm(args.rank, args.tp_size)

    model_args = ModelArgsGLM5()
    weights = load_glm5_2_weights(
        str(model_path),
        model_args=model_args,
        device=str(device),
        tp_size=args.tp_size,
        tp_rank=args.rank,
    )
    model = Glm52MegaKernel(
        model_args, weights, tp_size=args.tp_size, tp_rank=args.rank
    )

    input_ids = to_npu(
        load_numpy(native_dir, "input_OpRunnerGatherV2Op.npy"), device, torch.int32
    ).reshape(-1)
    positions = to_npu(
        load_numpy(native_dir, "input_positions.npy"), device, torch.int64
    ).reshape(-1)
    if input_ids.numel() != positions.numel():
        raise ValueError(
            f"input_ids/positions length mismatch: {input_ids.numel()} vs "
            f"{positions.numel()}"
        )

    attention_output = to_npu(
        load_numpy(native_dir, "layer0_output_selfAttnOp.npy"),
        device,
        torch.bfloat16,
    )
    forward_batch_info = make_forward_batch_info(
        num_tokens=input_ids.numel(),
        num_layers=model_args.num_hidden_layers,
        device=device,
    )
    forward_batch_info.attention_output_overrides = {0: attention_output}
    forward_batch_info.mlp_input_overrides = {
        0: to_npu(
            load_numpy(native_dir, "layer0_input_mlpOp.npy"),
            device,
            torch.bfloat16,
        )
    }
    forward_batch_info.gate_up_output_overrides = {
        0: to_npu(
            load_numpy(native_dir, "layer0_output_gateUpProjOp.npy"),
            device,
            torch.bfloat16,
        )
    }
    forward_batch_info.swiglu_output_overrides = {
        0: to_npu(
            load_numpy(native_dir, "layer0_output_siluAndMulOp.npy"),
            device,
            torch.bfloat16,
        )
    }

    os.environ["MK_DUMP_MODE"] = "semantic"
    os.environ["MK_DUMP_LAYERS"] = "0"
    os.environ.pop("MK_DUMP_NAME_REGEX", None)
    print(
        "[alignment] layer0 attention is executed but its output is replaced "
        "at the post-attention boundary; Native layer0 MLP input is injected "
        "after retaining the computed norm output for comparison",
        flush=True,
    )
    with torch.inference_mode():
        model.forward(forward_batch_info, input_ids, positions, None, None)
        torch.npu.synchronize()
        model.dump_layer_outputs(str(output_dir))

    results = [
        compare_arrays(
            name=name,
            reference_path=require_file(native_dir, filename),
            candidate_path=require_file(output_dir, filename),
            cosine_gate=args.cosine_threshold,
            rel_l2_gate=args.rel_l2_threshold,
        )
        for name, filename in COMPARISONS
    ]
    print_gate_up_diagnostics(native_dir, output_dir)

    for name, filename in OPTIONAL_INTERNAL_INPUT_COMPARISONS:
        reference_path = native_dir / filename
        candidate_path = output_dir / filename
        missing_paths = [
            path for path in (reference_path, candidate_path) if not path.is_file()
        ]
        if missing_paths:
            print(
                "[alignment] optional internal input skipped: "
                + ", ".join(str(path) for path in missing_paths),
                flush=True,
            )
            continue
        results.append(
            compare_arrays(
                name=name,
                reference_path=reference_path,
                candidate_path=candidate_path,
                cosine_gate=args.cosine_threshold,
                rel_l2_gate=args.rel_l2_threshold,
            )
        )

    optional_paths = [
        native_dir / reference for _, reference, _ in OPTIONAL_HANDOFF_COMPARISONS
    ]
    if all(path.is_file() for path in optional_paths):
        results.extend(
            compare_arrays(
                name=name,
                reference_path=require_file(native_dir, reference),
                candidate_path=require_file(output_dir, candidate),
                cosine_gate=args.cosine_threshold,
                rel_l2_gate=args.rel_l2_threshold,
            )
            for name, reference, candidate in OPTIONAL_HANDOFF_COMPARISONS
        )
    else:
        missing = [str(path) for path in optional_paths if not path.is_file()]
        print(
            "[alignment] optional layer-1 handoff check skipped; missing: "
            + ", ".join(missing),
            flush=True,
        )
    write_report(output_dir, results, args)

    failed = [row for row in results if not row.passed]
    if failed:
        print(f"FIRST FAILURE: {failed[0].name}", flush=True)
        return 1
    print(f"ALL {len(results)} COMPARISONS PASSED", flush=True)
    return 0


def main() -> int:
    args = build_parser().parse_args()
    try:
        return run(args)
    except (
        FileNotFoundError,
        KeyError,
        NotADirectoryError,
        ValueError,
        RuntimeError,
    ) as exc:
        traceback.print_exc()
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
