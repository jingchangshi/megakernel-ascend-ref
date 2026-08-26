"""Stage-by-stage GLM-5.2 MoE-layer alignment against SGLang Native dumps.

The original Mega graph is captured and executed.  Native tensors are injected
only at stage boundaries so every reported operator is evaluated without error
propagation from the preceding stage.  By default the first MoE layer (3) is
checked.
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
import torch_npu  # noqa: F401

from alignment_utils import (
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


NUMERIC_NAMES = (
    "input_decoderLayerOp",
    "residual_input_decoderLayerOp",
    "input_inputLayernormOp",
    "output_inputLayernormOp",
    "residual_after_inputLayernormOp",
    "output_selfAttnOp",
    "input_postAttnLayernormOp",
    "output_postAttnLayernormOp",
    "residual_after_postAttnLayernormOp",
    "input_mlpOp",
    "input_moeOp",
    "input_gateOp",
    "output_gateOp",
    "input_routedExpertsOp",
    "output_routedExpertsOp",
    "input_sharedExpertsOp",
    "input_sharedExpertsGateUpProjOp",
    "output_sharedExpertsGateUpProjOp",
    "input_sharedExpertsSiluAndMulOp",
    "output_sharedExpertsSiluAndMulOp",
    "input_sharedExpertsDownProjOp",
    "output_sharedExpertsDownProjOp",
    "output_sharedExpertsOp",
    "input_routedAddOp",
    "input_sharedAddOp",
    "output_addOp",
    "output_moeOp",
    "output_mlpOp",
    "input_postprocessLayerOp",
    "output_postprocessLayerOp",
    "residual_output_postprocessLayerOp",
)

TOPK_NAMES = ("moe_topk_ids", "moe_topk_weights")
OPTIONAL_TP_NAMES = ("input_moeAllReduceOp", "output_moeAllReduceOp")
ROUTED_INTERNAL_NAMES = (
    "routed_expanded_input",
    "routed_expanded_input_scale",
    "routed_expanded_row_idx",
    "routed_expert_counts",
    "routed_active_experts",
    "routed_expert_cumsum",
    "routed_gate_up_output",
    "routed_swiglu_quantized",
    "routed_swiglu_scale",
    "routed_swiglu_output",
    "routed_down_output",
    "routed_finalize_output",
)
ROUTED_NATIVE_MEGA_PAIRS = (
    # W4A8-MXFP4 Native executes BF16 SwiGLU and dynamic-MX quant separately;
    # Mega fuses both in swiglu_group_quant.  Compare equivalent semantic
    # boundaries instead of the old NPUSwigluQuant names, which this path
    # never emits.
    ("output_dynamicMxQuantOp1", "routed_expanded_input", "e4m3fn"),
    ("output_scale_dynamicMxQuantOp1", "routed_expanded_input_scale", "e8m0"),
    ("output_groupMatmulOp1", "routed_gate_up_output", None),
    ("input_swigluOp", "routed_gate_up_output", None),
    ("output_swigluOp", "routed_swiglu_output", None),
    ("input_dynamicMxQuantOp2", "routed_swiglu_output", None),
    ("output_dynamicMxQuantOp2", "routed_swiglu_quantized", "e4m3fn"),
    ("output_scale_dynamicMxQuantOp2", "routed_swiglu_scale", "e8m0"),
    ("output_groupMatmulOp2", "routed_down_output", None),
)


def decode_e4m3fn_bytes(value: np.ndarray) -> np.ndarray:
    """Interpret uint8 storage as FP8 E4M3FN, matching torch's numeric cast."""
    bits = np.asarray(value, dtype=np.uint8)
    sign = np.where((bits & 0x80) != 0, -1.0, 1.0)
    exponent = ((bits >> 3) & 0x0F).astype(np.int32)
    mantissa = (bits & 0x07).astype(np.float32)
    subnormal = np.ldexp(mantissa / 8.0, -6)
    normal = np.ldexp(1.0 + mantissa / 8.0, exponent - 7)
    result = sign * np.where(exponent == 0, subnormal, normal)
    result = result.astype(np.float32, copy=False)
    result[(exponent == 15) & (mantissa == 7)] = np.nan
    return result


def decode_e8m0_bytes(value: np.ndarray) -> np.ndarray:
    """Interpret uint8 storage as unsigned E8M0 block scales."""
    bits = np.asarray(value, dtype=np.uint8)
    result = np.ldexp(np.ones(bits.shape, dtype=np.float64), bits.astype(np.int32) - 127)
    result[bits == 255] = np.nan
    return result.astype(np.float32)


def canonicalize_mx_dump(value: np.ndarray, encoding: str | None) -> np.ndarray:
    """Decode raw-byte placeholders while preserving already numeric dumps."""
    value = np.asarray(value)
    if value.dtype != np.uint8 or encoding is None:
        return value
    if encoding == "e4m3fn":
        return decode_e4m3fn_bytes(value)
    if encoding == "e8m0":
        return decode_e8m0_bytes(value)
    raise ValueError(f"Unsupported MX encoding: {encoding}")


def filename(layer: int, name: str) -> str:
    return f"layer{layer}_{name}.npy"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Align one GLM-5.2 MoE decoder layer against Native dumps"
    )
    parser.add_argument("--native-dump-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-dir", default="./moe_layer_alignment")
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--device-id", type=int, default=None)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=4046)
    parser.add_argument("--cosine-threshold", type=float, default=0.9999)
    parser.add_argument("--rel-l2-threshold", type=float, default=0.003)
    return parser


def validate_args(args) -> tuple[Path, Path]:
    native_dir = Path(args.native_dump_dir).resolve()
    model_path = Path(args.model_path).resolve()
    if not native_dir.is_dir():
        raise NotADirectoryError(native_dir)
    if not model_path.is_dir():
        raise NotADirectoryError(model_path)
    if args.tp_size <= 0 or not 0 <= args.rank < args.tp_size:
        raise ValueError("Expected tp_size > 0 and 0 <= rank < tp_size")
    model_args = ModelArgsGLM5()
    if not model_args.first_k_dense_replace <= args.layer < model_args.num_hidden_layers:
        raise ValueError(
            f"layer must be a MoE layer in [{model_args.first_k_dense_replace}, "
            f"{model_args.num_hidden_layers - 1}], got {args.layer}"
        )
    for required in (
        "input_OpRunnerGatherV2Op.npy",
        "input_positions.npy",
        filename(args.layer, "output_scaledRoutedExpertsOp"),
        *(filename(args.layer, name) for name in NUMERIC_NAMES),
        *(filename(args.layer, name) for name in TOPK_NAMES),
    ):
        require_file(native_dir, required)
    return native_dir, model_path


def load_tensor(
    native_dir: Path,
    layer: int,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return to_npu(load_numpy(native_dir, filename(layer, name)), device, dtype)


def canonicalize_topk(ids: np.ndarray, weights: np.ndarray):
    ids = np.asarray(ids)
    weights = np.asarray(weights)
    if ids.shape != weights.shape:
        raise ValueError(f"top-k id/weight shape mismatch: {ids.shape} vs {weights.shape}")
    order = np.argsort(ids.astype(np.int64), axis=-1, kind="stable")
    return (
        np.take_along_axis(ids, order, axis=-1),
        np.take_along_axis(weights, order, axis=-1),
    )


def compare_topk(
    native_dir: Path,
    output_dir: Path,
    layer: int,
    args,
    routed_scaling_factor: float,
) -> list[Comparison]:
    native_ids, native_weights = canonicalize_topk(
        load_numpy(native_dir, filename(layer, "moe_topk_ids")),
        load_numpy(native_dir, filename(layer, "moe_topk_weights")),
    )
    mega_ids, mega_weights = canonicalize_topk(
        load_numpy(output_dir, filename(layer, "moe_topk_ids")),
        load_numpy(output_dir, filename(layer, "moe_topk_weights")),
    )
    # SGLang's NPU path keeps top-k weights normalized and applies routed
    # scaling after the experts.  Mega folds the same model factor into the
    # weights returned by moe_gating_topk.  Compare/inject the equivalent Mega
    # semantic value rather than reporting a fixed 2.5x false failure.
    native_weights = native_weights.astype(np.float32, copy=False) * float(
        routed_scaling_factor
    )
    print(
        "[alignment] Native raw top-k weights -> Mega top-k weights: "
        f"multiply by routed_scaling_factor={routed_scaling_factor}",
        flush=True,
    )
    canonical = output_dir / "canonical_topk"
    canonical.mkdir(exist_ok=True)
    paths = {
        "native_ids": canonical / "native_ids.npy",
        "native_weights": canonical / "native_weights.npy",
        "mega_ids": canonical / "mega_ids.npy",
        "mega_weights": canonical / "mega_weights.npy",
    }
    np.save(paths["native_ids"], native_ids)
    np.save(paths["native_weights"], native_weights)
    np.save(paths["mega_ids"], mega_ids)
    np.save(paths["mega_weights"], mega_weights)
    return [
        compare_arrays(
            name=f"layer{layer}.moe_topk_ids",
            reference_path=paths["native_ids"],
            candidate_path=paths["mega_ids"],
            cosine_gate=args.cosine_threshold,
            rel_l2_gate=args.rel_l2_threshold,
            exact=True,
        ),
        compare_arrays(
            name=f"layer{layer}.moe_topk_weights",
            reference_path=paths["native_weights"],
            candidate_path=paths["mega_weights"],
            cosine_gate=args.cosine_threshold,
            rel_l2_gate=args.rel_l2_threshold,
        ),
    ]


def diagnose_routed(
    native_dir: Path,
    output_dir: Path,
    layer: int,
    routed_scaling_factor: float,
) -> None:
    """Write scale/token/expert diagnostics for the remaining routed failure."""
    reference = load_numpy(
        native_dir, filename(layer, "output_routedExpertsOp")
    ).astype(np.float64, copy=False)
    candidate = load_numpy(
        output_dir, filename(layer, "output_routedExpertsOp")
    ).astype(np.float64, copy=False)
    if reference.shape != candidate.shape:
        return

    ref_flat = reference.reshape(-1)
    cand_flat = candidate.reshape(-1)
    cand_energy = float(np.dot(cand_flat, cand_flat))
    best_scale = (
        float(np.dot(cand_flat, ref_flat) / cand_energy)
        if cand_energy > 0.0
        else 0.0
    )
    ref_norm = float(np.linalg.norm(ref_flat))
    cand_norm = float(np.linalg.norm(cand_flat))
    best_scaled_rel_l2 = float(
        np.linalg.norm(candidate * best_scale - reference) / max(ref_norm, 1e-12)
    )

    ids = load_numpy(native_dir, filename(layer, "moe_topk_ids")).astype(
        np.int64, copy=False
    )
    ref_rows = reference.reshape(reference.shape[0], -1)
    cand_rows = candidate.reshape(candidate.shape[0], -1)
    row_records = []
    for row in range(ref_rows.shape[0]):
        ref = ref_rows[row]
        cand = cand_rows[row]
        rn = float(np.linalg.norm(ref))
        cn = float(np.linalg.norm(cand))
        cosine = (
            float(np.dot(ref, cand) / (rn * cn))
            if rn > 0.0 and cn > 0.0
            else float(rn == 0.0 and cn == 0.0)
        )
        rel_l2 = float(np.linalg.norm(cand - ref) / max(rn, 1e-12))
        row_records.append(
            {
                "token": row,
                "cosine": cosine,
                "rel_l2": rel_l2,
                "reference_norm": rn,
                "candidate_norm": cn,
                "expert_ids": ids[row].reshape(-1).tolist(),
            }
        )

    internal = {}
    for name in ROUTED_INTERNAL_NAMES:
        path = output_dir / filename(layer, name)
        if not path.is_file():
            internal[name] = {"missing": True}
            continue
        value = np.asarray(np.load(path, allow_pickle=False))
        numeric = value.astype(np.float64, copy=False)
        finite = np.isfinite(numeric)
        internal[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "all_finite": bool(finite.all()),
            "nonzero": int(np.count_nonzero(value)),
            "l2": float(np.linalg.norm(numeric.reshape(-1))),
            "max_abs": float(np.max(np.abs(numeric))) if numeric.size else 0.0,
        }

    for name in ("routed_expanded_input_scale", "routed_swiglu_scale"):
        summary = internal.get(name, {"missing": True})
        if summary.get("missing"):
            print(f"[diagnostic] mega internal {name}: missing", flush=True)
        else:
            print(
                f"[diagnostic] mega internal {name}: "
                f"shape={summary['shape']} dtype={summary['dtype']} "
                f"nonzero={summary['nonzero']} all_finite={summary['all_finite']}",
                flush=True,
            )

    cpu_finalize = None
    down_path = output_dir / filename(layer, "routed_down_output")
    row_idx_path = output_dir / filename(layer, "routed_expanded_row_idx")
    if down_path.is_file() and row_idx_path.is_file():
        down = np.asarray(np.load(down_path, allow_pickle=False)).astype(
            np.float32, copy=False
        )
        row_idx = np.asarray(np.load(row_idx_path, allow_pickle=False)).reshape(-1)
        weights = load_numpy(
            native_dir, filename(layer, "moe_topk_weights")
        ).astype(np.float32, copy=False)
        token_count, topk = weights.shape
        down_rows = down.reshape(-1, down.shape[-1])
        if (
            row_idx.size == token_count * topk
            and row_idx.size > 0
            and int(row_idx.min()) >= 0
            and int(row_idx.max()) < down_rows.shape[0]
        ):
            replay = np.zeros((token_count, down_rows.shape[1]), dtype=np.float32)
            # moe_finalize_routing_v2 consumes expanded_row_idx in K-major
            # order: row_idx[k * token_count + token].
            for token in range(token_count):
                for k_idx in range(topk):
                    expanded_row = int(row_idx[k_idx * token_count + token])
                    replay[token] += weights[token, k_idx] * down_rows[expanded_row]

            def replay_metrics(target: np.ndarray) -> dict[str, float]:
                lhs = replay.astype(np.float64, copy=False).reshape(-1)
                rhs = target.astype(np.float64, copy=False).reshape(-1)
                lhs_norm = float(np.linalg.norm(lhs))
                rhs_norm = float(np.linalg.norm(rhs))
                return {
                    "cosine": float(np.dot(lhs, rhs) / max(lhs_norm * rhs_norm, 1e-12)),
                    "rel_l2": float(np.linalg.norm(lhs - rhs) / max(rhs_norm, 1e-12)),
                    "max_abs": float(np.max(np.abs(lhs - rhs))),
                }

            cpu_finalize = {
                "vs_mega_finalize": replay_metrics(candidate),
                "vs_native_raw_routed": replay_metrics(reference),
            }

    native_scaled = load_numpy(
        native_dir, filename(layer, "output_scaledRoutedExpertsOp")
    ).astype(np.float64, copy=False)
    expected_scaled = reference * float(routed_scaling_factor)
    scaled_ref_norm = float(np.linalg.norm(native_scaled.reshape(-1)))
    native_scale_rel_l2 = float(
        np.linalg.norm(native_scaled - expected_scaled)
        / max(scaled_ref_norm, 1e-12)
    )

    diagnostic = {
        "routed_scaling_factor": float(routed_scaling_factor),
        "comparison_semantics": "native_raw_routed_vs_mega_raw_weight_routed",
        "native_scaled_vs_raw_times_factor_rel_l2": native_scale_rel_l2,
        "reference_norm": ref_norm,
        "candidate_norm": cand_norm,
        "candidate_to_reference_norm_ratio": cand_norm / max(ref_norm, 1e-12),
        "best_candidate_scale": best_scale,
        "best_scaled_rel_l2": best_scaled_rel_l2,
        "tokens_worst_first": sorted(
            row_records, key=lambda item: item["rel_l2"], reverse=True
        ),
        "mega_internal_tensors": internal,
        "cpu_finalize_replay": cpu_finalize,
    }
    with (output_dir / "routed_diagnostic.json").open("w", encoding="utf-8") as f:
        json.dump(diagnostic, f, indent=2, ensure_ascii=False)

    print(
        "[diagnostic] routed: "
        f"norm_ratio={diagnostic['candidate_to_reference_norm_ratio']:.8f} "
        f"best_scale={best_scale:.8f} "
        f"best_scaled_rel_l2={best_scaled_rel_l2:.8e}",
        flush=True,
    )
    print(
        "[diagnostic] native scaling placement: "
        f"scaled_vs_raw_times_{routed_scaling_factor:g}_rel_l2="
        f"{native_scale_rel_l2:.8e}",
        flush=True,
    )
    if cpu_finalize is not None:
        print(
            "[diagnostic] CPU finalize replay: "
            f"vs_mega_rel_l2={cpu_finalize['vs_mega_finalize']['rel_l2']:.8e} "
            f"vs_native_rel_l2={cpu_finalize['vs_native_raw_routed']['rel_l2']:.8e}",
            flush=True,
        )
    for item in diagnostic["tokens_worst_first"][:8]:
        print(
            "[diagnostic] routed token "
            f"{item['token']}: cos={item['cosine']:.8f} "
            f"rel_l2={item['rel_l2']:.8e} "
            f"experts={item['expert_ids']}",
            flush=True,
        )


def compare_routed_internals(
    native_dir: Path,
    output_dir: Path,
    layer: int,
    args,
) -> list[Comparison]:
    """Compare Native NPU and Mega routed-expert internal boundaries."""
    results: list[Comparison] = []
    missing: list[str] = []
    canonical_dir = output_dir / "canonical_routed_internals"
    canonical_dir.mkdir(exist_ok=True)
    for native_name, mega_name, encoding in ROUTED_NATIVE_MEGA_PAIRS:
        native_path = native_dir / filename(layer, native_name)
        mega_path = output_dir / filename(layer, mega_name)
        if not native_path.is_file():
            missing.append(native_path.name)
            continue
        if not mega_path.is_file():
            missing.append(mega_path.name)
            continue
        native_value = canonicalize_mx_dump(
            load_numpy(native_dir, filename(layer, native_name)), encoding
        )
        mega_value = canonicalize_mx_dump(
            load_numpy(output_dir, filename(layer, mega_name)), encoding
        )
        native_canonical = canonical_dir / f"native_{native_name}.npy"
        mega_canonical = canonical_dir / f"mega_{mega_name}.npy"
        np.save(native_canonical, native_value)
        np.save(mega_canonical, mega_value)
        results.append(
            compare_arrays(
                name=f"layer{layer}.routed_internal.{native_name}",
                reference_path=native_canonical,
                candidate_path=mega_canonical,
                cosine_gate=args.cosine_threshold,
                rel_l2_gate=args.rel_l2_threshold,
            )
        )
    if missing:
        print(
            "[alignment] routed internal comparison skipped missing tensors: "
            + ", ".join(sorted(set(missing))),
            flush=True,
        )
    if results:
        first_failure = next((row.name for row in results if not row.passed), None)
        print(
            "[alignment] routed internal first failure: "
            f"{first_failure or 'none'}",
            flush=True,
        )
    return results


def write_report(output_dir: Path, results: list[Comparison], args) -> None:
    report = {
        "format_version": 1,
        "scope": f"GLM-5.2 MoE layer {args.layer}, stage-isolated Native injection",
        "native_dump_dir": str(Path(args.native_dump_dir).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "layer": args.layer,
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
    with (output_dir / "moe_layer_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with (output_dir / "moe_layer_report.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(Comparison.__annotations__))
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))


def run(args) -> int:
    native_dir, model_path = validate_args(args)
    output_dir = Path(args.output_dir).resolve() / f"rank_{args.rank}"
    output_dir.mkdir(parents=True, exist_ok=True)

    device_count = torch.npu.device_count()
    if device_count <= 0:
        raise RuntimeError("No Ascend NPU device is visible")
    device_id = args.device_id if args.device_id is not None else args.rank % device_count
    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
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
    info = make_forward_batch_info(
        num_tokens=input_ids.numel(),
        num_layers=model_args.num_hidden_layers,
        device=device,
    )
    layer = args.layer
    info.decoder_input_overrides = {
        layer: load_tensor(native_dir, layer, "input_decoderLayerOp", device, torch.bfloat16)
    }
    info.decoder_residual_overrides = {
        layer: load_tensor(
            native_dir, layer, "residual_input_decoderLayerOp", device, torch.bfloat16
        )
    }
    info.attention_output_overrides = {
        layer: load_tensor(native_dir, layer, "output_selfAttnOp", device, torch.bfloat16)
    }
    info.mlp_input_overrides = {
        layer: load_tensor(native_dir, layer, "input_mlpOp", device, torch.bfloat16)
    }
    info.moe_router_logits_overrides = {
        layer: load_tensor(native_dir, layer, "output_gateOp", device, torch.float32)
    }
    info.moe_topk_ids_overrides = {
        layer: load_tensor(native_dir, layer, "moe_topk_ids", device, torch.int32)
    }
    native_topk_weights = load_numpy(
        native_dir, filename(layer, "moe_topk_weights")
    ).astype(np.float32, copy=False)
    info.moe_topk_weights_overrides = {
        layer: to_npu(native_topk_weights, device, torch.float32)
    }
    info.moe_routed_output_overrides = {
        layer: load_tensor(
            native_dir,
            layer,
            "output_scaledRoutedExpertsOp",
            device,
            torch.bfloat16,
        )
    }
    info.moe_shared_gate_up_output_overrides = {
        layer: load_tensor(
            native_dir,
            layer,
            "output_sharedExpertsGateUpProjOp",
            device,
            torch.bfloat16,
        )
    }
    info.moe_shared_swiglu_output_overrides = {
        layer: load_tensor(
            native_dir,
            layer,
            "output_sharedExpertsSiluAndMulOp",
            device,
            torch.bfloat16,
        )
    }
    info.moe_shared_output_overrides = {
        layer: load_tensor(
            native_dir, layer, "output_sharedExpertsOp", device, torch.bfloat16
        )
    }

    os.environ["MK_DUMP_MODE"] = "semantic"
    os.environ["MK_DUMP_LAYERS"] = str(layer)
    os.environ.pop("MK_DUMP_NAME_REGEX", None)
    print(
        f"[alignment] layer {layer}: decoder input/residual, attention output, "
        "MLP input, router->topk, topk->routed experts, shared gate/swiglu, "
        "and routed/shared add are independently isolated",
        flush=True,
    )
    print(
        "[alignment] Routed experts use Native raw top-k weights and are compared "
        "against Native output_routedExpertsOp before routed scaling; downstream "
        "still receives Native output_scaledRoutedExpertsOp.",
        flush=True,
    )
    with torch.inference_mode():
        model.forward(info, input_ids, positions, None, None)
        torch.npu.synchronize()
        model.dump_layer_outputs(str(output_dir))

    results = [
        compare_arrays(
            name=f"layer{layer}.{name}",
            reference_path=require_file(native_dir, filename(layer, name)),
            candidate_path=require_file(output_dir, filename(layer, name)),
            cosine_gate=args.cosine_threshold,
            rel_l2_gate=args.rel_l2_threshold,
        )
        for name in NUMERIC_NAMES
    ]
    topk_position = NUMERIC_NAMES.index("output_gateOp") + 1
    results[topk_position:topk_position] = compare_topk(
        native_dir,
        output_dir,
        layer,
        args,
        model_args.routed_scaling_factor,
    )
    routed_internal_results = compare_routed_internals(
        native_dir, output_dir, layer, args
    )
    routed_position = next(
        index
        for index, result in enumerate(results)
        if result.name == f"layer{layer}.output_routedExpertsOp"
    )
    results[routed_position:routed_position] = routed_internal_results
    for name in OPTIONAL_TP_NAMES:
        native_path = native_dir / filename(layer, name)
        mega_path = output_dir / filename(layer, name)
        if native_path.is_file() and mega_path.is_file():
            results.append(
                compare_arrays(
                    name=f"layer{layer}.{name}",
                    reference_path=native_path,
                    candidate_path=mega_path,
                    cosine_gate=args.cosine_threshold,
                    rel_l2_gate=args.rel_l2_threshold,
                )
            )
    diagnose_routed(
        native_dir,
        output_dir,
        layer,
        model_args.routed_scaling_factor,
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
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as exc:
        traceback.print_exc()
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
