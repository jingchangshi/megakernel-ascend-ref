"""Kernel types — ``KernelBundle``, ``KernelHashInfo``."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict

from blockrt.opnode.types import KernelType, OpType


@dataclass(frozen=True)
class KernelHashInfo:
    """Immutable kernel config that hashes to a deterministic fingerprint."""

    kernel_name: str
    constexprs: Dict[str, Any] = field(default_factory=dict)
    mk_kernel: bool = True

    def __post_init__(self) -> None:
        hash_dict = {
            "kernel_name": self.kernel_name,
            "constexprs": self.constexprs,
            "mk_kernel": self.mk_kernel,
        }
        config_str = json.dumps(hash_dict, sort_keys=True, default=str)
        hash_val = hashlib.sha256(config_str.encode("utf-8")).hexdigest()[:16]
        object.__setattr__(self, "_hash_cache", hash_val)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "constexprs": self.constexprs,
            "mk_kernel": self.mk_kernel,
        }

    def to_hash(self) -> str:
        return self._hash_cache  # type: ignore[attr-defined]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> KernelHashInfo:
        return cls(
            kernel_name=data["kernel_name"],
            constexprs=data.get("constexprs", {}),
            mk_kernel=data.get("mk_kernel", True),
        )

    @classmethod
    def from_json(cls, json_str: str) -> KernelHashInfo:
        return cls.from_dict(json.loads(json_str))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KernelHashInfo):
            return False
        return self.to_hash() == other.to_hash()

    def __hash__(self) -> int:
        return hash(self.to_hash())

    def __repr__(self) -> str:
        return f"KernelHashInfo({self.kernel_name}, {self.constexprs})"


@dataclass
class KernelBundle:
    """Self-contained kernel descriptor for a single op.

    Attributes:
        kernel_fn: The ``@triton.jit`` decorated mega-kernel function.
        kernel_name: Unique name, e.g. ``"mega_matmul_kernel"``.
        op_type: ``OpType`` enum value for C++ dep-ctx construction.
        kernel_type: ``KernelType`` enum for the compiler.
        schema_fn: ``_*_schema()`` returns a ``SchemaBuilder`` declaring
            tile dimensions and dependency semantics via ``outputTile``/``reads``.
        tiling_fn: ``_*_tiling(constexprs, inputs, outputs) -> list[dict]`` returns
            ``[{"outputName": ..., "sizes": [...]}]`` where ``sizes`` positionally
            maps to the ``tileDims`` declared in the schema.  Each element in
            ``sizes`` is the **tile partition size** (切分大小) along that
            dimension — i.e. how many elements a single tile covers, NOT the
            number of tiles.  ``inputs`` and ``outputs`` are ``List[Tensor]``
            so tile sizes can be derived from tensor shapes when constexprs
            alone are insufficient.
    """

    kernel_fn: Callable
    kernel_name: str
    op_type: OpType | None = None
    kernel_type: KernelType | None = None
    schema_fn: Callable | None = None
    tiling_fn: Callable | None = None
    mk_kernel: bool = True
