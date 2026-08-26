"""Shared helpers for GLM-5.2 Native/Mega semantic tensor alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from blockrt.models.glm_5_2.model_args import ForwardBatchInfo


ROPE_HEAD_DIM = 64
BLOCK_NUM = 128
BLOCK_SIZE = 128
BLOCK_DTILE = 656


@dataclass
class Comparison:
    name: str
    reference: str
    candidate: str
    shape: list[int]
    cosine: float
    rel_l2: float
    max_abs: float
    mean_abs: float
    passed: bool


def require_file(root: Path, filename: str) -> Path:
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required tensor is missing: {path}")
    return path


def load_numpy(root: Path, filename: str) -> np.ndarray:
    return np.asarray(np.load(require_file(root, filename), allow_pickle=False))


def to_npu(array: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.array(array, copy=True)).to(device=device, dtype=dtype)


def compare_arrays(
    *,
    name: str,
    reference_path: Path,
    candidate_path: Path,
    cosine_gate: float,
    rel_l2_gate: float,
    exact: bool = False,
) -> Comparison:
    reference = np.asarray(np.load(reference_path, allow_pickle=False))
    candidate = np.asarray(np.load(candidate_path, allow_pickle=False))
    if reference.shape != candidate.shape:
        raise ValueError(
            f"{name}: shape mismatch: reference={reference.shape}, "
            f"candidate={candidate.shape}"
        )

    ref = reference.astype(np.float64, copy=False).reshape(-1)
    cand = candidate.astype(np.float64, copy=False).reshape(-1)
    if not np.isfinite(ref).all() or not np.isfinite(cand).all():
        cosine = rel_l2 = max_abs = mean_abs = math.inf
        passed = False
    else:
        diff = cand - ref
        ref_norm = float(np.linalg.norm(ref))
        cand_norm = float(np.linalg.norm(cand))
        if ref_norm == 0.0 and cand_norm == 0.0:
            cosine = 1.0
        elif ref_norm == 0.0 or cand_norm == 0.0:
            cosine = 0.0
        else:
            cosine = float(np.dot(ref, cand) / (ref_norm * cand_norm))
        rel_l2 = float(np.linalg.norm(diff)) / max(ref_norm, 1e-12)
        max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
        mean_abs = float(np.mean(np.abs(diff))) if diff.size else 0.0
        passed = (
            bool(np.array_equal(reference, candidate))
            if exact
            else cosine >= cosine_gate and rel_l2 <= rel_l2_gate
        )

    result = Comparison(
        name=name,
        reference=str(reference_path),
        candidate=str(candidate_path),
        shape=list(reference.shape),
        cosine=cosine,
        rel_l2=rel_l2,
        max_abs=max_abs,
        mean_abs=mean_abs,
        passed=passed,
    )
    status = "PASS" if passed else "FAIL"
    detail = " exact=True" if exact and passed else ""
    print(
        f"[{status}] {name}: cosine={cosine:.8f} rel_l2={rel_l2:.8e} "
        f"max_abs={max_abs:.8e}{detail}",
        flush=True,
    )
    return result


def make_forward_batch_info(
    *, num_tokens: int, num_layers: int, device: torch.device
):
    """Build the placeholder ABI used by the original GLM-5.2 test."""
    info = ForwardBatchInfo
    for name in (
        "attention_output_overrides",
        "mlp_input_overrides",
        "gate_up_output_overrides",
        "swiglu_output_overrides",
        "decoder_input_overrides",
        "decoder_residual_overrides",
        "moe_router_logits_overrides",
        "moe_topk_ids_overrides",
        "moe_topk_weights_overrides",
        "moe_routed_output_overrides",
        "moe_shared_output_overrides",
        "moe_shared_gate_up_output_overrides",
        "moe_shared_swiglu_output_overrides",
    ):
        setattr(info, name, None)

    info.mla_cos_cache = torch.empty(
        (num_tokens, ROPE_HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    info.mla_sin_cache = torch.empty_like(info.mla_cos_cache)
    info.k_cache = [
        torch.empty(
            (BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        for _ in range(num_layers)
    ]
    info.v_cache = [torch.empty_like(tensor) for tensor in info.k_cache]
    info.slot_mapping = torch.arange(
        4, 4 + num_tokens, dtype=torch.int64, device=device
    ).reshape(num_tokens, 1)
    info.index_cos_sin_cache = torch.empty(
        (num_tokens, 64), dtype=torch.bfloat16, device=device
    )
    info.index_rope_positions = torch.arange(
        num_tokens, dtype=torch.int64, device=device
    )
    info.q_seq_len = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    info.kv_seq_len = torch.tensor(
        [4 + num_tokens], dtype=torch.int32, device=device
    )
    info.block_tables = torch.full(
        (1, BLOCK_NUM), -1, dtype=torch.int32, device=device
    )
    info.block_tables[0, 0] = 0
    info.index_k_buffer = [
        torch.empty(
            (BLOCK_NUM * BLOCK_SIZE, 128),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        for _ in range(num_layers)
    ]
    info.index_k_scale_buffer = [
        torch.empty(
            (BLOCK_NUM * BLOCK_SIZE, 1), dtype=torch.float32, device=device
        )
        for _ in range(num_layers)
    ]
    return info
