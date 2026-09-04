"""DAGCapture — 捕获自定义 op 调用，保管 OpNode 并直接运行。

当 ``DAGCapture`` 处于活跃状态时，每个自定义 op 将记录一个 ``OpNode``
（使用 meta device 的输入/输出张量），而不是执行内核。
"""

from __future__ import annotations

from collections import deque
import os
from typing import Any

import torch

from blockrt.ops.registry import _capture_ctx, _get_layer_id
from blockrt.opnode import OpNode, _resolve_tensor, _resolve_tensor_id

__all__ = ["DAGCapture"]


class DAGCapture:
    """上下文管理器，拦截 ``torch.ops.mk_triton.*`` / ``torch.ops.mk_ascendc.*`` 调用。

    活跃时，每个自定义 op 记录一个 ``OpNode``，输出张量作为 meta 设备张量，
    下游 op 接收同一张量时自动建立生产者→消费者边。
    """

    def __init__(self) -> None:
        import ascendmk_rt

        extension_path = getattr(ascendmk_rt, "__file__", "<unknown>")
        if not hasattr(ascendmk_rt, "TENSOR_DUMP_ENABLED"):
            raise RuntimeError(
                "The loaded ascendmk_rt extension does not expose "
                "TENSOR_DUMP_ENABLED and is incompatible with these BlockRT "
                f"sources: {extension_path}. Clean-rebuild MegaKernel with "
                "`./build.sh -c -t Dump` and restart the serving process."
            )

        tensor_dump_enabled = bool(ascendmk_rt.TENSOR_DUMP_ENABLED)
        dump_requested = os.environ.get("MK_DUMP_ENABLE", "").strip().lower()
        if dump_requested in {"1", "true", "yes", "on"} and not tensor_dump_enabled:
            raise RuntimeError(
                "MK_DUMP_ENABLE is enabled, but the loaded ascendmk_rt was "
                "built without tensor-dump support: "
                f"{extension_path}. Run `./build.sh -c -t Dump`, make sure "
                "the rebuilt output directory is first in PYTHONPATH and "
                "LD_LIBRARY_PATH, then restart every serving process."
            )

        self._nodes: list[OpNode] = []
        self._token: object | None = None
        self._release_intermediate_storage = not tensor_dump_enabled
        self._released_tensor_count = 0
        self._released_storage_bytes = 0
        self._released_tensor_ids: set[int] = set()
        # Some tensors are both graph intermediates and public model outputs.
        # Keep those eager buffers alive so graph.run() can materialize the
        # result into storage that remains readable by Python.
        self._retained_outputs: dict[int, torch.Tensor] = {}
        # Captured outputs initially need a real tensor so arbitrary model
        # Python can inspect shape/dtype/device and create the next op. Once an
        # output is consumed by another captured op it is an internal tensor:
        # C++ owns its runtime storage, so keeping the eager NPU allocation is
        # pure duplication. Values are canonical base tensors to handle views.
        self._releasable_outputs: dict[int, torch.Tensor] = {}

    # ── context manager ────────────────────────────────────────────────────

    def __enter__(self) -> DAGCapture:
        self._token = _capture_ctx.set(self)
        return self

    def __exit__(self, *args: object) -> None:
        if self._token is not None:
            _capture_ctx.reset(self._token)
        self._token = None

    # ── op recording ───────────────────────────────────────────────────────

    def record(
        self,
        node: OpNode
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """将一次 op 调用记录到捕获缓冲区中。

        Parameters
        ----------
        node : OpNode
            包含输入和输出 meta 张量的操作节点。

        Returns
        -------
        Tensor | tuple[Tensor]
            输出张量（单数返回 tensor，多个返回 tuple）。
        """
        # Release storage of previously produced intermediates as soon as a
        # downstream captured op consumes them. resize_(0) preserves tensor
        # identity, shape, dtype and device, which are all the graph builder
        # needs, while returning the allocation to PyTorch's caching allocator.
        for tensor in node.inputs:
            tensor_id = _resolve_tensor_id(tensor)
            produced = self._releasable_outputs.pop(tensor_id, None)
            if (self._release_intermediate_storage and produced is not None and
                    produced.untyped_storage().nbytes() != 0):
                released_bytes = produced.untyped_storage().nbytes()
                produced.untyped_storage().resize_(0)
                self._released_tensor_ids.add(tensor_id)
                self._released_tensor_count += 1
                self._released_storage_bytes += released_bytes

        input_storage_ids = {
            tensor.untyped_storage()._cdata for tensor in node.inputs
        }
        for tensor in node.outputs:
            tensor_id = _resolve_tensor_id(tensor)
            # detach()/as_strided() aliases do not necessarily expose a
            # Python _base chain. Compare the underlying StorageImpl identity
            # so in-place/cache outputs are never treated as disposable.
            if tensor.untyped_storage()._cdata not in input_storage_ids:
                self._releasable_outputs[tensor_id] = _resolve_tensor(tensor)
            elif tensor.untyped_storage().nbytes() != 0:
                # Cache/scatter outputs have distinct graph identities but
                # must write back to the input's existing storage. Merely not
                # releasing them is insufficient: a consumed output otherwise
                # becomes Recyclable in Session, leaving history rows in a new
                # allocation uninitialized. Send the live alias through the
                # explicit External-output binding contract as well.
                self.retain_output(tensor)

        self._nodes.append(node)
        # Stamp the decoder-layer id from the active context so captured
        # nodes can be grouped per-layer for dumping.
        node.layer_id = _get_layer_id()
        outputs = node.outputs
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

    def retain_output(self, tensor: torch.Tensor) -> torch.Tensor:
        """Preserve storage for a captured tensor exposed as a model output.

        Call this before a downstream captured op consumes ``tensor``.
        Ordinary intermediates remain eligible for eager-storage release.
        """
        base = _resolve_tensor(tensor)
        tensor_id = id(base)
        if tensor_id in self._released_tensor_ids:
            raise RuntimeError(
                "captured output storage was already released; "
                "retain_output() must be called before its first consumer"
            )
        self._releasable_outputs.pop(tensor_id, None)
        self._retained_outputs[tensor_id] = base
        return tensor

    # ── build ──────────────────────────────────────────────────────────────

    def build(self, **runtime_kwargs: Any) -> Any:
        """编译并缓存所有 op 的内核，返回 MegakernelRuntime 实例。

        参数转发到 ``MegakernelRuntime`` 的初始化。
        """
        from blockrt.runtime import MegakernelRuntime
        runtime = MegakernelRuntime(**runtime_kwargs)
        runtime.build(self)
        runtime._capture_memory_stats = {
            "released_tensor_count": self._released_tensor_count,
            "released_storage_bytes": self._released_storage_bytes,
            "tensor_dump_enabled": not self._release_intermediate_storage,
        }
        return runtime

    # ── topological sort ───────────────────────────────────────────────────

    def toposort(self) -> list[OpNode]:
        """返回按拓扑序排列的已捕获节点（首次调用后缓存）。"""
        if not hasattr(self, "_sorted"):
            self._sorted = self._build_toposort()
        return self._sorted

    def _build_toposort(self) -> list[OpNode]:
        """通过 Kahn 算法计算拓扑序。

        边由 tensor identity 推导，无需字符串名称匹配。
        """
        n = len(self._nodes)
        in_degree = [0] * n
        adj: list[list[int]] = [[] for _ in range(n)]

        output_to_producer: dict[int, int] = {}
        for i, node in enumerate(self._nodes):
            for out_t in node.outputs:
                output_to_producer[_resolve_tensor_id(out_t)] = i

        for j, node in enumerate(self._nodes):
            for in_t in node.inputs:
                producer = output_to_producer.get(_resolve_tensor_id(in_t))
                if producer is not None and producer != j:
                    adj[producer].append(j)
                    in_degree[j] += 1

        queue: deque[int] = deque(i for i, d in enumerate(in_degree) if d == 0)
        ordered: list[OpNode] = []

        while queue:
            i = queue.popleft()
            ordered.append(self._nodes[i])
            for neighbor in adj[i]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(ordered) != n:
            raise RuntimeError("Cycle detected in DAG — topological sort failed")

        return ordered
