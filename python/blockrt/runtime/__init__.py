"""Megakernel runtime — compiles captured DAGs into megakernel sessions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import ctypes
import os

import torch
import torch.distributed as dist

from blockrt.scheduling import SCHEDULING_MODE
from blockrt.constants import PROJECT_ROOT
from blockrt.opnode import OpNode, _resolve_tensor_id

__all__ = [
    "BaseRuntime",
    "MegakernelRuntime",
]

_DTYPE_MAP = {
    torch.bfloat16: 1,
    torch.float16: 0,
    torch.float32: 2,
    torch.int32: 3,
    torch.int64: 4,
    torch.float8_e4m3fn: 5,
    torch.float8_e8m0fnu: 6,
    torch.int8: 7,
    torch.uint8: 8,
}

_acl_lib = None


def _get_aicore_count(device_id: int) -> int:
    """Query the number of AI Cores on the device via aclrtGetDeviceInfo."""
    global _acl_lib
    try:
        if _acl_lib is None:
            _acl_lib = ctypes.CDLL("libascendcl.so")
        val = ctypes.c_int64(0)
        ret = _acl_lib.aclrtGetDeviceInfo(device_id, 101, ctypes.byref(val))
        if ret == 0 and val.value > 0:
            return val.value
    except Exception:
        pass
    return 24  # fallback


class BaseRuntime(ABC):

    @abstractmethod
    def build(self, dag) -> None: ...

    @abstractmethod
    def run(self): ...


class MegakernelRuntime(BaseRuntime):
    """Megakernel runtime — converts DAG → session → megakernel launch.

    Flow:
    1. ``build(dag)`` — compile kernels, register schemas/tiling, build session.
    2. ``run()`` — launch megakernel on device.
    """

    def __init__(
        self,
        cache_root: Path | str | None = None,
        device_id: int = 0,
        callback: str | None = "libdefault_callback.so",
        num_experts: int = 0,
        skip_steps: int = 0,
    ) -> None:
        self._static_scheduling = SCHEDULING_MODE == "static"
        if self._static_scheduling and (num_experts or callback not in
                (None, "libdefault_callback.so", "libprint_callback.so")):
            raise ValueError("Static scheduling requires fixed tiles without custom callbacks")
        from blockrt.runtime.compiler.cache import GlobalKernelCache

        self._cache_root = Path(cache_root) if cache_root else Path("./kernel_cache")
        self.device_id = device_id

        self._kernel_cache = GlobalKernelCache(self._cache_root)
        self._mega_home = os.environ.get("MEGA_KERNEL_HOME", str(PROJECT_ROOT / "output"))
        self._compiled = False
        self._nodes: list[OpNode] = []
        self._lib_so_path = "" if self._static_scheduling else self._find_so(callback)
        self._registered_schemas: set[str] = set()
        self._tensor_name_map: dict[int, str] = {}
        self._session = None
        self._static_tuning = None
        self._capture_memory_stats: dict[str, int | bool] = {}
        self._released_tensor_ids: set[int] = set()
        self._retained_outputs: dict[int, torch.Tensor] = {}
        # SkipInactive callback params.  When num_experts != 0, the Session
        # builds a LaunchPlan<SkipInactiveCtx> and the callback skips tiles
        # of inactive experts.  0 = use default CbCtxBase (no skipping).
        self._num_experts = num_experts
        self._skip_steps = skip_steps
        self._enable_static_fusion = not self._static_scheduling

    # ── callback .so resolution ───────────────────────────────────────────

    @staticmethod
    def _find_so(so_name: str) -> str:
        pkg_dir = Path(__file__).parent.parent / "callback"
        if pkg_dir.is_dir():
            full = pkg_dir / so_name
            if full.is_file():
                return str(full.resolve())
        return MegakernelRuntime._find_so_in_ld_path(so_name)

    @staticmethod
    def _find_so_in_ld_path(so_name: str) -> str:
        ld_lib_path = os.environ.get("LD_LIBRARY_PATH", "")
        for path in ld_lib_path.split(":"):
            full = os.path.join(path.strip(), so_name)
            if os.path.isfile(full):
                return os.path.abspath(full)
        raise FileNotFoundError(f"Callback shared library not found: {so_name}")

    # ── kernel compilation & registration ─────────────────────────────────

    def _compile_and_register_kernels(self) -> None:
        if self._compiled:
            return
        for op in self._nodes:
            self._register_single_kernel(op)
        self._compiled = True

    def _register_single_kernel(self, op: OpNode) -> None:
        kernel_hash = op.to_kernel_hash()
        binary_path = self._kernel_cache.get_or_create(
            op.kernel_bundle.kernel_fn, kernel_hash,
        )

        if not op.is_triton or not op.schema_builder:
            return
        if op.op_reg_name not in self._registered_schemas:
            self._register_triton_schema(op, binary_path)
        self._register_triton_tiling(op)

    def _register_triton_schema(self, op: OpNode, binary_path: Path) -> None:
        from ascendmk_rt import aclrt_registry_triton_op
        aclrt_registry_triton_op(
            op.op_reg_name,
            op.kernel_name,
            op.kernel_name,
            str(binary_path),
            op.schema_builder,
            int(op.kernel_bundle.kernel_type),
            len(op.outputs),
        )
        self._registered_schemas.add(op.op_reg_name)

    def _register_triton_tiling(self, op: OpNode) -> None:
        from ascendmk_rt import aclrt_registry_op_tiling

        if not op.tile_sizes:
            return
        tile_sizes_list = [(ts["outputName"], ts["sizes"]) for ts in op.tile_sizes]
        aclrt_registry_op_tiling(
            op.op_reg_name, tile_sizes_list, int(op.kernel_bundle.kernel_type),
        )

    # ── session descriptor construction ───────────────────────────────────

    def _extract_session_desc(self) -> Any:
        from ascendmk_rt import TensorDesc

        self._tensor_map: dict[int, int] = {}
        tensors: list[TensorDesc] = []
        tensor_names: list[str] = []
        tensor_addrs: list[int] = []
        op_counts: dict[str, int] = {}
        for node in self._nodes:
            count = op_counts.get(node.op_name, 0)
            op_counts[node.op_name] = count + 1
            self._register_op_tensors(
                node, count, tensors, tensor_names, tensor_addrs,
            )
        return self._assemble_session_desc(tensors, tensor_names, tensor_addrs)

    def _register_op_tensors(
        self, node, count, tensors, tensor_names, tensor_addrs,
    ) -> None:
        for j, t in enumerate(node.outputs):
            tid = _resolve_tensor_id(t)
            if tid in self._tensor_map:
                continue
            name = f"{node.op_name}_{count}_output"
            if len(node.outputs) > 1:
                name += str(j)
            addr = 0 if tid in self._released_tensor_ids else t.data_ptr()
            self._add_tensor(t, name, addr, tensors, tensor_names, tensor_addrs)
        for j, t in enumerate(node.inputs):
            tid = _resolve_tensor_id(t)
            if tid in self._tensor_map:
                continue
            name = f"{node.op_name}_{count}_input{j}"
            # Preserve the captured address in SessionDesc. The C++ Session
            # decides from graph connectivity whether this is a real graph
            # boundary (External) or an intermediate owned by the recyclable
            # pool. Tensor-dump builds deliberately bind every captured output.
            addr = 0 if tid in self._released_tensor_ids else t.data_ptr()
            self._add_tensor(t, name, addr, tensors, tensor_names, tensor_addrs)

    def _add_tensor(
        self, t, name, addr, tensors, tensor_names, tensor_addrs,
    ) -> None:
        from ascendmk_rt import DType, TensorDesc

        idx = len(tensors)
        td = TensorDesc()
        # todo: 这个地方需要跟schema对齐...
        td.shape = [int(x) for x in t.shape]
        td.dtype = DType(_DTYPE_MAP.get(t.dtype, 2))
        tensors.append(td)
        tensor_names.append(name)
        tensor_addrs.append(addr)
        self._tensor_map[_resolve_tensor_id(t)] = idx
        self._tensor_name_map[idx] = name

    def _assemble_session_desc(self, tensors, tensor_names, tensor_addrs) -> Any:
        from ascendmk_rt import SessionDesc

        ops = [node.make_session_op_desc(self._tensor_map) for node in self._nodes]
        desc = SessionDesc()
        desc.tensors = tensors
        desc.tensorNames = tensor_names
        desc.tensorAddrs = tensor_addrs
        retained_indices = []
        for tensor_id in self._retained_outputs:
            if tensor_id not in self._tensor_map:
                raise RuntimeError("Retained output is not present in the captured graph")
            index = self._tensor_map[tensor_id]
            if tensor_id in self._released_tensor_ids or not tensor_addrs[index]:
                raise RuntimeError("Retained output has no live captured storage")
            retained_indices.append(index)
        if not hasattr(desc, "retainedOutputIndices"):
            raise RuntimeError(
                "ascendmk_rt lacks retainedOutputIndices; clean-rebuild MegaKernel "
                "and restart serving to match the updated BlockRT sources."
            )
        desc.retainedOutputIndices = sorted(retained_indices)
        desc.ops = ops
        desc.megaKernelHome = self._mega_home
        desc.callbackLibPath = self._lib_so_path
        desc.aicoreBlockDim = _get_aicore_count(self.device_id)
        desc.aicpuBlockDim = 2
        desc.numExperts = self._num_experts
        desc.skipSteps = self._skip_steps
        independent_moe_tiles = any(
            node.op_name in {
                "tiled_grouped_matmul_down_nsplit_w4a8",
                "tiled_grouped_matmul_gateup_swiglu_ub_w4a8",
                "tiled_grouped_matmul_finalize_ub_w4a8",
            }
            for node in self._nodes
        )
        if independent_moe_tiles and not self._static_scheduling:
            # SkipInactive propagates completion across matching expert lanes.
            # N-split down lanes have different ownership (even if counts match),
            # so use ordinary graph dependencies and dispatch all tiles.
            desc.callbackLibPath = self._find_so("libdefault_callback.so")
            desc.numExperts = 0
            desc.skipSteps = 0
        # Legacy C++ field name; GLM stores the routed expert AICore lane count.
        if hasattr(desc, "moeExpertsPerTile"):
            routed_tile_counts = {
                int(node.attrs["expert_tile_count"])
                for node in self._nodes
                if desc.numExperts and node.attrs.get("num_experts") == desc.numExperts
                and "expert_tile_count" in node.attrs
            }
            if desc.numExperts and len(routed_tile_counts) != 1:
                raise RuntimeError(
                    "Expected one routed MoE expert_tile_count value, got "
                    f"{sorted(routed_tile_counts)}"
                )
            desc.moeExpertsPerTile = next(iter(routed_tile_counts), 1)
        desc.enableStaticFusion = self._enable_static_fusion
        desc.staticScheduling = self._static_scheduling
        return desc

    # ── build / run ───────────────────────────────────────────────────────

    def build(self, dag) -> None:
        self._nodes = list(dag._nodes) if hasattr(dag, "_nodes") else list(dag)
        # Storage.resize_(0) does not guarantee that data_ptr() becomes null.
        # Carry capture ownership explicitly so SessionDesc never exposes a
        # stale eager address for graph-owned intermediates.
        self._released_tensor_ids = set(
            getattr(dag, "_released_tensor_ids", ()),
        )
        # Keep both ownership and the eager tensor objects alive with the session.
        self._retained_outputs = dict(getattr(dag, "_retained_outputs", {}))
        self._compile_and_register_kernels()
        from ascendmk_rt import create_session
        import builtins

        desc = self._extract_session_desc()
        self._session = create_session(desc)
        shmem = getattr(builtins, "_mk_shmem_ptr", None)
        if shmem is not None:
            self._session.set_shmem_memory(
                shmem.data_ptr(), shmem.numel() * shmem.element_size(),
            )
        self._session.build()
        self._static_tuning = None
        self._validate_retained_output_addresses()

    def _validate_retained_output_addresses(self) -> None:
        if not hasattr(self._session, "get_device_ptr_by_desc_index"):
            raise RuntimeError(
                "ascendmk_rt lacks get_device_ptr_by_desc_index; clean-rebuild "
                "MegaKernel and restart serving."
            )
        for tensor_id, tensor in self._retained_outputs.items():
            index = self._tensor_map[tensor_id]
            name = self._tensor_name_map[index]
            # C++ generates output names independently of Python capture names.
            # Session translates this descriptor index to the graph tensor ID.
            actual = self._session.get_device_ptr_by_desc_index(index)
            expected = tensor.data_ptr()
            if actual != expected:
                raise RuntimeError(
                    f"Retained output address mismatch: {name}, "
                    f"planned={actual:#x}, python={expected:#x}"
                )

    def run(self) -> None:
        if self._session is None:
            raise RuntimeError("Session not built. Call build() first.")
        self._session.run(self._get_current_stream())

    def _warmup_static(self):
        """Explicit synchronous calibration; inputs must be valid for replay.

        Results live in this graph's Session, so a model-cache hit reuses them
        and graph eviction/rebuild drops them. No external cost file is needed.
        """
        if not self._static_scheduling or self._session is None:
            raise RuntimeError("Build a static graph before static warmup")
        if self._static_tuning is None:
            from blockrt.runtime.static_tuning import make_timing_reducer

            reducer = make_timing_reducer(self.graph_id)
            if reducer is None:
                self._static_tuning = self._session._warmup_static(self._get_current_stream())
            else:
                self._static_tuning = self._session._warmup_static(self._get_current_stream(), reducer)
        return self._static_tuning

    def _run_with_static_tuning(self) -> None:
        """Replay a GLM graph with valid inputs, tuning its static queue once.

        TARGET/MTP callers stage real inputs and fixed KV write locations before
        entering here. All TP ranks must enter for the same graph in lockstep.
        Build-only prewarm and ordinary run() never perform these extra replays.
        """
        if self._static_scheduling and self._static_tuning is None:
            tuning = self._warmup_static()
            print(f"[static_tune] graph={self.graph_id} device={self.device_id} {tuning}", flush=True)
        self.run()

    @property
    def graph_id(self) -> int:
        """C++ graph identity assigned at session construction.

        Every AICPU/AICore profile event stamped by this session's launches
        carries this value in its ``graph_id`` field.  Python profiling code
        records the mapping ``graph_id → model_tag`` (target/draft) so the
        parser can resolve operator names per-model.
        """
        if self._session is None:
            return 0
        return int(self._session.get_graph_id())

    @property
    def op_names(self) -> list[str]:
        """Post-fusion op names in final opId order.

        Returns the op names after C++ static fusion has merged op groups.
        The opId in every AICore/AICPU profile event corresponds to an index
        in this list.  Empty before ``build()`` has been called or if the
        C++ binding does not expose ``get_op_names`` (older build).
        """
        if self._session is None:
            return []
        if not hasattr(self._session, "get_op_names"):
            return []
        return list(self._session.get_op_names())

    def get_output_ptr(self, tensor_name: str) -> int:
        if self._session is None:
            raise RuntimeError("Session not built. Call build() first.")
        return self._session.get_device_ptr(tensor_name)

    @property
    def nodes(self) -> list[OpNode]:
        return self._nodes

    @property
    def tensor_name_map(self) -> dict[int, str]:
        return self._tensor_name_map

    @property
    def capture_memory_stats(self) -> dict[str, int | bool]:
        return dict(self._capture_memory_stats)

    def _get_current_stream(self) -> int:
        # According to torch_npu, the content of a torch.npu.Stream is essentilly an rtStream_t
        from torch_npu._C import _npu_getCurrentRawStream
        return _npu_getCurrentRawStream(self.device_id)
