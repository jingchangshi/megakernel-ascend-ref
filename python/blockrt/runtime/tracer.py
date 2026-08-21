"""DAGCapture — 捕获自定义 op 调用，保管 OpNode 并直接运行。

当 ``DAGCapture`` 处于活跃状态时，每个自定义 op 将记录一个 ``OpNode``
（使用 meta device 的输入/输出张量），而不是执行内核。
"""

from __future__ import annotations

from collections import deque
from typing import Any

import torch

from blockrt.ops.registry import _capture_ctx, _get_layer_id
from blockrt.opnode import OpNode, _resolve_tensor_id

__all__ = ["DAGCapture"]


class DAGCapture:
    """上下文管理器，拦截 ``torch.ops.mk_triton.*`` / ``torch.ops.mk_ascendc.*`` 调用。

    活跃时，每个自定义 op 记录一个 ``OpNode``，输出张量作为 meta 设备张量，
    下游 op 接收同一张量时自动建立生产者→消费者边。
    """

    def __init__(self) -> None:
        self._nodes: list[OpNode] = []
        self._token: object | None = None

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
        self._nodes.append(node)
        # Stamp the decoder-layer id from the active context so captured
        # nodes can be grouped per-layer for dumping.
        node.layer_id = _get_layer_id()
        outputs = node.outputs
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)

    # ── build ──────────────────────────────────────────────────────────────

    def build(self, **runtime_kwargs: Any) -> Any:
        """编译并缓存所有 op 的内核，返回 MegakernelRuntime 实例。

        参数转发到 ``MegakernelRuntime`` 的初始化。
        """
        from blockrt.runtime import MegakernelRuntime
        runtime = MegakernelRuntime(**runtime_kwargs)
        runtime.build(self)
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
