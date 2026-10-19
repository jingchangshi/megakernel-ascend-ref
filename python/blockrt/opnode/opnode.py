"""``OpNode`` — the canonical operation node used by both DAG capture and
runtime execution.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List
import json

import torch
from torch import Tensor

from blockrt.opnode.kernel import KernelBundle, KernelHashInfo
import hashlib


def _resolve_tensor(t: Tensor) -> Tensor:
    """Walk ``_base`` chain to the storage tensor.

    ``Tensor.view()`` / ``reshape()`` / ``transpose()`` create new Python
    objects sharing the same underlying storage.  DAG edges and block
    regions use tensor identity as dict keys, so views break the link.
    Walking the full ``_base`` chain resolves to the canonical tensor.
    """
    while hasattr(t, "_base") and t._base is not None:
        t = t._base
    return t


def _resolve_tensor_id(t: Tensor) -> int:
    """Return ``id()`` of the canonical base tensor."""
    return id(_resolve_tensor(t))


@dataclass
class OpNode:
    """One operation in the computation graph.

    Capture-populated fields (set when the OpNode is created):

    * ``op_name`` — human-readable operation name (``"matmul"``, ``"rmsnorm"``).
    * ``inputs`` / ``outputs`` — input and output tensor references.
    * ``kernel_bundle`` — kernel metadata (name, type, schema, tiling).
    * ``is_triton`` — ``True`` for Triton kernels.
    * ``attrs`` — arbitrary metadata forwarded to the C++ backend via
      ``SessionOpDesc.set_attrs()`` (used by AscendC ops).
    * ``input_shape_overrides`` — optional per-input logical shapes.  Tensor
      registration still uses the real PyTorch tensor shape/address; only the
      shape seen by this op's schema and host tiler is overridden.  This is
      required for packed dtypes whose logical element count differs from the
      byte-storage tensor shape (for example, FP4x2 stored in uint8).

    Runtime-populated field:

    * ``layer_id`` — stage label (e.g. ``"layer0"`` / ``"embed"``) stamped
      during capture (set before ``build()``).
    """

    # ── Core fields (capture phase) ────────────────────────────────────────
    op_name: str = ""
    inputs: List[Tensor] = field(default_factory=list)
    outputs: List[Tensor] = field(default_factory=list)
    kernel_bundle: KernelBundle | None = field(default=None, repr=False)
    is_triton: bool = False
    attrs: Dict[str, Any] = field(default_factory=dict)
    input_shape_overrides: Dict[int, List[int]] = field(default_factory=dict)

    # ── Runtime state fields ───────────────────────────────────────────────
    # layer_id tags which model region produced this node as a *stage label*
    # (see ``blockrt.ops.registry._layer_id_ctx``): ``"layer0"``, ``"embed"``,
    # ``"final_norm"``, ``"lm_head"``, ...  An empty string means "untagged".
    layer_id: str = ""
    constexprs: dict = field(default_factory=dict)
    _op_reg_name_cache: str | None = field(default=None, repr=False)
    # ── Derived properties (always from kernel_bundle) ─────────────────────
    @property
    def op_type(self) -> str:
        if self.kernel_bundle:
            return self.kernel_bundle.kernel_name
        return self.op_name

    @property
    def kernel_name(self) -> str:
        """Unique kernel identifier, e.g. ``"mega_matmul_kernel"``.

        Falls back to ``op_name`` when ``kernel_bundle`` is not yet available
        (before ``MegakernelRuntime.build()`` runs).
        """
        if self.kernel_bundle:
            return self.kernel_bundle.kernel_name
        return self.op_name

    @property
    def op_reg_name(self) -> str:
        """Registration name: ``op_name`` + 8-char hash of ``constexprs``."""
        if self._op_reg_name_cache is None:
            if self.constexprs:
                config_str = json.dumps(self.constexprs, sort_keys=True, default=str)
                self._op_reg_name_cache = f"{self.op_name}_{hashlib.sha256(config_str.encode('utf-8')).hexdigest()[:8]}"
            else:
                self._op_reg_name_cache = self.op_name
        return self._op_reg_name_cache

    @property
    def tile_sizes(self) -> List[Dict]:
        """Per-tile partition sizes.  ``[{"outputName": ..., "sizes": [...]}]``"""
        if self.kernel_bundle and self.kernel_bundle.tiling_fn:
            return self.kernel_bundle.tiling_fn(
                self.constexprs, self.inputs, self.outputs
            )
        return []

    @property
    def schema_builder(self) -> Any:
        """Schema describing tile dimensions and dependency semantics."""
        if self.kernel_bundle and self.kernel_bundle.schema_fn:
            return self.kernel_bundle.schema_fn()
        return None

    @property
    def io_tensors(self) -> List[Tensor]:
        """Unique tensors: inputs followed by outputs, deduplicated by resolved id."""
        seen: set[int] = set()
        result: List[Tensor] = []
        for t in self.inputs + self.outputs:
            tid = _resolve_tensor_id(t)
            if tid not in seen:
                seen.add(tid)
                result.append(t)
        return result

    # ── Helper methods ─────────────────────────────────────────────────────

    def to_kernel_hash(self) -> KernelHashInfo:
        return KernelHashInfo(
            self.kernel_name,
            self.constexprs,
            mk_kernel=self.kernel_bundle.mk_kernel if self.kernel_bundle else True,
        )

    def get_qualified_name(self) -> str:
        return self.op_name

    def make_session_op_desc(self, tensor_map: dict[int, int]) -> Any:
        """Build a ``SessionOpDesc`` for the C++ backend.

        Parameters
        ----------
        tensor_map : dict[int, int]
            Maps ``_resolve_tensor_id(t)`` → position index in tensors list.

        Returns
        -------
        SessionOpDesc
            Populated with input/output position indices, kernel name, and attrs.
        """
        from ascendmk_rt import SessionOpDesc

        od = SessionOpDesc()
        od.op_type = self.op_reg_name
        od.op_name = self.op_reg_name
        od.inputIndices = [tensor_map[_resolve_tensor_id(t)] for t in self.inputs]
        od.inputShapes = [
            list(self.input_shape_overrides.get(
                index, [int(dim) for dim in tensor.shape]
            ))
            for index, tensor in enumerate(self.inputs)
        ]
        od.outputIndices = [tensor_map[_resolve_tensor_id(t)] for t in self.outputs]
        if self.attrs:
            od.set_attrs(self.attrs)
        return od

    @classmethod
    def from_capture(
        cls,
        op_name: str,
        inputs: List[Tensor],
        outputs: List[Tensor],
        kernel_bundle: KernelBundle,
        is_triton: bool = False,
        constexprs: Dict[str, Any] | None = None,
        attrs: Dict[str, Any] | None = None,
        input_shape_overrides: Dict[int, List[int]] | None = None,
    ) -> "OpNode":
        """Factory method: create an OpNode from a captured operation.

        Usage:

            opnode = OpNode.from_capture(
                op_name="matmul",
                inputs=[x, weight],
                outputs=[out],
                kernel_bundle=my_kernel_bundle,
                is_triton=True,
            )

        Parameters
        ----------
        op_name : str
            Human-readable name for this operation.
        inputs : List[Tensor]
            Input tensor references.
        outputs : List[Tensor]
            Output tensor references.
        kernel_bundle : KernelBundle
            Kernel metadata (name, type, schema, tiling).
        is_triton : bool, optional
            Whether this is a Triton kernel (default False).
        attrs : Dict, optional
            Additional metadata forwarded to the backend.
        input_shape_overrides : Dict[int, List[int]], optional
            Logical shapes keyed by input position. The tensor address and
            registered physical TensorDesc remain unchanged.

        Returns
        -------
        OpNode
            Populated node ready for DAG capture.
        """
        normalized_shape_overrides: Dict[int, List[int]] = {}
        for index, shape in (input_shape_overrides or {}).items():
            index = int(index)
            if index < 0 or index >= len(inputs):
                raise IndexError(
                    f"input shape override index {index} is outside "
                    f"the {len(inputs)} inputs of {op_name}"
                )
            normalized_shape_overrides[index] = [int(dim) for dim in shape]

        return cls(
            op_name=op_name,
            inputs=inputs,
            outputs=outputs,
            kernel_bundle=kernel_bundle,
            is_triton=is_triton,
            attrs=attrs or {},
            input_shape_overrides=normalized_shape_overrides,
            constexprs=dict(constexprs) if constexprs is not None else {}
        )
