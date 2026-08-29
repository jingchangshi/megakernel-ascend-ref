from dataclasses import dataclass

import torch
import torch_npu
from blockrt.runtime.tracer import DAGCapture

from blockrt.models.glm_5_2.glm5_2_model import Glm52MegaModel
from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.models.model_cache import compute_graph_cache_key, ModelCache, GraphCacheKey

def _tensor_to_numpy(t: torch.Tensor):
    """Copy a device tensor to host as a numpy array, casting non-numpy dtypes
    (bfloat16 / float8) to float32 so ``.npy`` save always succeeds.

    NPU tensors in an internal format (e.g. FRACTAL_NZ) cannot be copied to
    host directly — ``.detach().cpu()`` raises ``copy_`` not-supported.  Such
    tensors are first ``npu_format_cast`` back to ``ACL_FORMAT_ND`` (2) so the
    host copy sees a plain dense layout.
    """
    import numpy as np
    t = t.detach()
    # NPU internal-format tensors (FRACTAL_NZ etc.) must be cast to ND before
    # the host copy; otherwise torch_npu raises "copy_ do not support internal
    # format".  Guard with try/except: non-NPU or already-ND tensors are a
    # no-op for npu_format_cast, but some shapes/dtypes still reject the cast.
    if t.is_npu:
        try:
            t = torch.ops.npu.npu_format_cast(t, 2)  # ACL_FORMAT_ND = 2
        except Exception:
            pass
    t = t.cpu()
    if t.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu):
        t = t.to(torch.float32)
    return t.numpy()

class Glm52MegaKernel:
    def __init__(self, model_args: ModelArgsGLM5, weight_dict=None, tp_size: int = 1, tp_rank: int = 0):
        """Build a GLM5.2 megakernel model.

        Passing ``weight_dict=None`` enables the fast smoke-test path: the
        model is created on the meta device and its parameters are materialized
        directly on the current NPU without reading or initializing checkpoint
        data.  The tensors intentionally contain unspecified values, so this
        mode validates graph construction and execution, not numerical output.
        """
        self.weight_dict = None
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model_cache = ModelCache()
        self.q_lora_rank = int(model_args.q_lora_rank)
        self._last_graph = None
        self._runtime_weights_prepared = False
        self._moe_finalize_workspace = None
        self._last_forward_batch_info = None
        with torch.device("meta"):
            self.model = Glm52MegaModel(model_args, weight_dict, tp_size=tp_size, tp_rank=tp_rank)
        device = torch.npu.current_stream().device
        if weight_dict is None:
            # to_empty() allocates the final parameter storage in-place.  It
            # avoids checkpoint I/O, CPU staging tensors, NPU copies, and the
            # full-tensor writes incurred by torch.ones/torch.zeros.
            self.model.to_empty(device=device)
        else:
            with torch.device(device):
                self.load_weights(weight_dict)
        # ``load_state_dict(assign=True)`` replaces the meta Parameter objects;
        # keep live handles so dump filtering can recognize graph weight inputs.
        self.param_dict = dict(self.model.named_parameters())

    def _prepare_runtime_weights(self) -> None:
        """Finalize weight layouts and shared scratch storage before capture."""
        if self._runtime_weights_prepared:
            return

        finalize_modules = []
        for layer in self.model.model.layers:
            layer.self_attn.preprocess_weights()
            # preprocess_weights replaces the original KV-B parameter with
            # derived runtime tensors. Return its now-unused cached allocation
            # after each layer so a full 78-layer conversion does not retain
            # every released block until the end of this loop.
            torch.npu.empty_cache()
            experts = getattr(getattr(layer, "mlp", None), "experts", None)
            finalize = getattr(experts, "finalize_routing", None)
            if finalize is not None:
                finalize_modules.append(finalize)

        if finalize_modules:
            device = torch.npu.current_stream().device
            self._moe_finalize_workspace = torch.empty(
                64 * 1024 * 1024,
                dtype=torch.bfloat16,
                device=device,
            )
            for finalize in finalize_modules:
                finalize.user_ws = self._moe_finalize_workspace

        torch.npu.empty_cache()
        self.param_dict = dict(self.model.named_parameters())
        self._runtime_weights_prepared = True

    def __capture(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        # Finalize derived attention weights and bind every MoE layer to one
        # shared routing workspace before capture.  Without this call each
        # MoeFinalizeRouting lazily allocates its own 128 MiB workspace while
        # tracing, which adds roughly 9.75 GiB for a 78-layer model.
        self._prepare_runtime_weights()
        with DAGCapture() as cap:
            self.outs = self.model.forward(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
        #print(f"{cap._nodes=}")
        num_experts = getattr(self.model.model_args, 'n_routed_experts', 0)
        skip_steps = 2 if num_experts else 0  # up_gate → swiglu → down_proj: skip 2 on inactive
        graph = cap.build(device_id=self.device_id,
                          callback="libskip_inactive_callback.so",
                          num_experts=num_experts,
                          skip_steps=skip_steps,
                          enable_static_fusion=True)
        self._last_graph = graph
        return graph

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        self._last_forward_batch_info = forward_batch_info
        graph_cache_key = compute_graph_cache_key(forward_batch_info, input_ids)
        graph = self.model_cache.get_graph(graph_cache_key)
        if graph is None:
            print("[forward]rebuild graph", flush = True)
            graph = self.__capture(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
            self.model_cache.insert_graph(graph_cache_key, graph)
            torch.npu.synchronize()
            print("[forward]cached graph", flush=True)
        else:
            print("[forward]use exist graph", flush=True)
        # run内部直接获取并使用当前stream
        graph.run()
        return self.outs

    def dump_layer_outputs(self, dump_dir: str) -> None:
        """Dump Native-compatible anchors or captured graph op tensors.

        ``MK_DUMP_MODE=semantic`` (the default) writes only the per-layer
        tensors recorded at the same mathematical boundaries as SGLang's
        TensorDumper. ``ops`` writes graph-node inputs/outputs, and ``both``
        writes both sets.

        Call AFTER :meth:`forward` so the captured tensors have been
        filled with real results by ``graph.run()``.  Each tensor is saved
        as a ``.npy`` file under ``dump_dir`` named::

            {stage}_{op_name}_{idx}_output{j}.npy   # outputs (multi-output ops only use _output{j} suffix)
            {stage}_{op_name}_{idx}_input{j}.npy     # inputs

        where ``stage`` is the region label stamped on the OpNode
        (``layer0``/``layer1``/... for decoder layers, ``embed`` /
        ``final_norm`` / ``lm_head`` for the non-layer stages), ``idx`` is the
        1-based occurrence of ``op_name`` within that region, and ``j`` is the
        input/output index.  Every captured region thus gets a
        meaningful, unambiguous prefix — there is no catch-all "``layer-1``".

        For single-output ops the output file omits the ``_output0`` suffix
        (back-compat with existing tooling); inputs always carry ``_input{j}``.
        Intermediate tensors that are both an op's output and a downstream op's
        input will be dumped twice — once under each op — which is intentional
        for per-op debugging.

        The token-embedding op (``gather_v2``) uses an ``embed_`` prefix and
        the same input/output suffix convention::

            embed_{op_name}_{idx}_input{j}.npy   # weight / token ids
            embed_{op_name}_{idx}_output{j}.npy  # embedding vectors

        Args:
            dump_dir: Output directory (created if missing).
        """
        import os
        import numpy as np
        import re
        if self._last_graph is None:
            raise RuntimeError("forward() must be called before dump_layer_outputs().")
        torch.npu.synchronize()
        os.makedirs(dump_dir, exist_ok=True)

        def parse_ranges(value: str) -> set[int]:
            result = set()
            for item in value.split(","):
                item = item.strip()
                if not item:
                    continue
                if "-" in item:
                    start, end = item.split("-", 1)
                    result.update(range(int(start), int(end) + 1))
                else:
                    result.add(int(item))
            return result

        dump_mode = os.getenv("MK_DUMP_MODE", "semantic").strip().lower()
        if dump_mode not in {"semantic", "ops", "both"}:
            raise ValueError(
                "MK_DUMP_MODE must be one of semantic, ops, both; "
                f"got {dump_mode!r}"
            )
        layer_filter_value = os.getenv("MK_DUMP_LAYERS", "").strip()
        selected_layers = (
            parse_ranges(layer_filter_value) if layer_filter_value else None
        )
        name_filter_value = os.getenv("MK_DUMP_NAME_REGEX", "").strip()
        name_filter = re.compile(name_filter_value) if name_filter_value else None
        dump_inputs = os.getenv("MK_DUMP_INPUTS", "1").strip().lower() not in {
            "0", "false", "no", "off",
        }
        dump_weights = os.getenv("MK_DUMP_WEIGHTS", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        parameter_storage = {
            (int(t.data_ptr()), int(t.numel())) for t in self.param_dict.values()
        }

        def selected(stage: str, op_name: str) -> bool:
            if selected_layers is not None and stage.startswith("layer"):
                try:
                    if int(stage[5:]) not in selected_layers:
                        return False
                except ValueError:
                    return False
            return name_filter is None or name_filter.search(op_name) is not None

        if dump_mode in {"semantic", "both"}:
            for layer in self.model.model.layers:
                stage = f"layer{layer.layer_idx}"
                for name, tensor in layer._semantic_dump_tensors.items():
                    if selected(stage, name):
                        self._safe_save(
                            os.path.join(dump_dir, f"{stage}_{name}.npy"),
                            tensor,
                        )
            info = self._last_forward_batch_info
            if info is not None:
                slots = info.slot_mapping.reshape(-1).to(torch.long)
                for layer_idx, cache in enumerate(info.k_cache):
                    stage = f"layer{layer_idx}"
                    name = "attention_packed_kv_cache_written"
                    if not selected(stage, name):
                        continue
                    # Preserve the packed 656-byte ABI exactly.  Dumping FP8
                    # numerically would discard the embedded BF16 RoPE and
                    # FP32 scale payloads in the same storage row.
                    cache_bytes = cache.view(torch.uint8).reshape(-1, 656)
                    written_rows = cache_bytes.index_select(0, slots)
                    self._safe_save(
                        os.path.join(dump_dir, f"{stage}_{name}.npy"),
                        written_rows,
                    )
                    # Sparse attention also consumes prefix/history rows that
                    # are not part of slot_mapping.  Gather the exact rows
                    # selected by top-k through the page table so the cache
                    # state itself can be compared across runtimes.
                    block_tables = info.block_tables
                    topk = self.model.model.layers[
                        layer_idx
                    ]._semantic_dump_tensors.get(
                        "attention_topk_indices"
                    )
                    if (
                        topk is not None
                        and block_tables is not None
                        and block_tables.shape[0] == 1
                    ):
                        logical = topk.reshape(-1).to(torch.long)
                        logical = logical[logical >= 0]
                        block_size = int(cache.shape[1])
                        logical_blocks = torch.div(
                            logical, block_size, rounding_mode="floor"
                        )
                        physical_blocks = block_tables[0].index_select(
                            0, logical_blocks
                        )
                        physical_slots = (
                            physical_blocks.to(torch.long) * block_size
                            + torch.remainder(logical, block_size)
                        )
                        consumed_rows = cache_bytes.index_select(
                            0, physical_slots
                        )
                        consumed_name = "attention_packed_kv_cache_consumed"
                        if selected(stage, consumed_name):
                            self._safe_save(
                                os.path.join(
                                    dump_dir, f"{stage}_{consumed_name}.npy"
                                ),
                                consumed_rows,
                            )
            if dump_mode == "semantic":
                return

        def is_parameter(t: torch.Tensor) -> bool:
            return (int(t.data_ptr()), int(t.numel())) in parameter_storage

        op_counts: dict[tuple[str, str], int] = {}
        for node in self._last_graph.nodes:
            if node.layer_id == "":  # untagged node — should never happen
                raise RuntimeError(
                    f"Op '{node.op_name}' captured without a stage label; "
                    "tag its region with _set_layer_id()"
                )
            key = (node.layer_id, node.op_name)
            op_counts[key] = op_counts.get(key, 0) + 1
            idx = op_counts[key]
            if not selected(node.layer_id, node.op_name):
                continue
            if node.layer_id == "embed":  # token-embedding lookup
                self._dump_embedding(
                    node,
                    idx,
                    dump_dir,
                    dump_inputs=dump_inputs,
                    dump_weights=dump_weights,
                    is_parameter=is_parameter,
                )
                continue
            for j, t in enumerate(node.outputs):
                suffix = f"_output{j}" if len(node.outputs) > 1 else ""
                fname = f"{node.layer_id}_{node.op_name}_{idx}{suffix}.npy"
                self._safe_save(os.path.join(dump_dir, fname), t)
            if dump_inputs:
                for j, t in enumerate(node.inputs):
                    if not dump_weights and is_parameter(t):
                        continue
                    fname = f"{node.layer_id}_{node.op_name}_{idx}_input{j}.npy"
                    self._safe_save(os.path.join(dump_dir, fname), t)

    @staticmethod
    def _safe_save(path: str, t: torch.Tensor) -> None:
        """Save a tensor to ``path`` as ``.npy``, never raising.

        Dump is best-effort: a single tensor that cannot be copied to host
        (e.g. an NPU internal-format tensor that rejects format_cast, or a
        quantized dtype with no host representation) must not abort the
        entire per-op dump.  Failures are logged to stderr and skipped.
        """
        import numpy as np
        try:
            np.save(path, _tensor_to_numpy(t))
        except Exception as e:
            import sys
            print(
                f"[dump] skipped {path}: {type(e).__name__}: {e}",
                file=sys.stderr, flush=True,
            )

    def _dump_embedding(
        self,
        node,
        idx: int,
        dump_dir: str,
        *,
        dump_inputs: bool = True,
        dump_weights: bool = False,
        is_parameter=None,
    ) -> None:
        """Dump the token-embedding op's input and output tensors.

        The embedding op is ``gather_v2(weight, indices)`` where ``indices``
        are the raw token ids and ``weight`` the embedding table.  Both its
        output (embedding vectors) and inputs (weight + token ids) are saved
        so the embedding stage is fully covered by the per-op dump.
        """
        import os
        if is_parameter is None:
            is_parameter = lambda _tensor: False
        for j, t in enumerate(node.outputs):
            suffix = f"_output{j}" if len(node.outputs) > 1 else ""
            fname = f"embed_{node.op_name}_{idx}{suffix}.npy"
            self._safe_save(os.path.join(dump_dir, fname), t)
        if dump_inputs:
            for j, t in enumerate(node.inputs):
                if not dump_weights and is_parameter(t):
                    continue
                fname = f"embed_{node.op_name}_{idx}_input{j}.npy"
                self._safe_save(os.path.join(dump_dir, fname), t)

    @staticmethod
    def _infer_split_dim(source, first_meta, second_meta):
        if source.ndim != first_meta.ndim or source.ndim != second_meta.ndim:
            return None

        candidates = []
        for dim in range(source.ndim):
            if source.shape[dim] != first_meta.shape[dim] + second_meta.shape[dim]:
                continue
            if all(
                source.shape[other]
                == first_meta.shape[other]
                == second_meta.shape[other]
                for other in range(source.ndim)
                if other != dim
            ):
                candidates.append(dim)
        return candidates[0] if len(candidates) == 1 else None

    def _expand_sglang_fused_qkv_a_weights(self, weights_dict, target_sd):
        marker = ".fused_qkv_a_proj_with_mqa."
        fused_keys = [key for key in list(weights_dict) if marker in key]
        print(
            f"[MegaKernel][unfuse-qkv-a] found {len(fused_keys)} fused state tensors",
            flush=True,
        )

        for fused_key in fused_keys:
            weight = weights_dict[fused_key]
            prefix, suffix = fused_key.split(marker, 1)
            q_key = f"{prefix}.q_a_proj.{suffix}"
            kv_key = f"{prefix}.kv_a_proj_with_mqa.{suffix}"
            if q_key not in target_sd and kv_key not in target_sd:
                continue
            if q_key not in target_sd or kv_key not in target_sd:
                raise RuntimeError(
                    f"Incomplete q_a/kv_a target pair for {fused_key}"
                )

            q_meta = target_sd[q_key]
            kv_meta = target_sd[kv_key]
            q_size = int(q_meta.shape[0])
            kv_size = int(kv_meta.shape[0])
            fused_size = q_size + kv_size

            if suffix == "weight":
                if weight.ndim != 2:
                    raise RuntimeError(
                        "SGLang fused q_a/kv_a projection weight must be "
                        f"2-D: key={fused_key}, shape={tuple(weight.shape)}"
                    )

                if int(weight.shape[-1]) == fused_size:
                    qkv_a_proj_weight = weight
                elif int(weight.shape[0]) == fused_size:
                    qkv_a_proj_weight = weight.transpose(0, 1)
                else:
                    raise RuntimeError(
                        "Unable to identify fused q_a/kv_a weight layout: "
                        f"key={fused_key}, source_shape={tuple(weight.shape)}, "
                        f"q_size={q_size}, kv_size={kv_size}"
                    )

                # The post-ModelSlim fused tensor is commonly a transposed
                # view.  A narrow of its kv tail retains a non-zero storage
                # offset even after the following transpose appears
                # contiguous.  npu_format_cast cannot consume that view, so
                # materialize each split into independent storage first.
                q_weight = qkv_a_proj_weight.narrow(
                    -1, 0, q_size
                ).clone()
                kv_weight = qkv_a_proj_weight.narrow(
                    -1, q_size, kv_size
                ).clone()
                weights_dict[q_key] = self._prepare_mxfp8_linear_weight(
                    q_weight, q_meta, q_key
                )
                weights_dict[kv_key] = self._prepare_mxfp8_linear_weight(
                    kv_weight, kv_meta, kv_key
                )
                continue

            if suffix != "weight_scale":
                continue

            if weight.ndim == 2 and int(weight.shape[0]) == fused_size:
                q_scale = weight.narrow(0, 0, q_size).clone()
                kv_scale = weight.narrow(0, q_size, kv_size).clone()
            elif (
                weight.ndim == 3
                and int(weight.shape[-1]) == 2
                and int(weight.shape[-2]) == fused_size
            ):
                q_scale = weight.narrow(
                    -2, 0, q_size
                ).transpose(-3, -2).clone()
                kv_scale = weight.narrow(
                    -2, q_size, kv_size
                ).transpose(-3, -2).clone()
            elif (
                weight.ndim == 3
                and int(weight.shape[-1]) == 2
                and int(weight.shape[0]) == fused_size
            ):
                q_scale = weight.narrow(0, 0, q_size).clone()
                kv_scale = weight.narrow(0, q_size, kv_size).clone()
            else:
                raise RuntimeError(
                    "Unable to identify fused q_a/kv_a scale layout: "
                    f"key={fused_key}, source_shape={tuple(weight.shape)}, "
                    f"q_shape={tuple(q_meta.shape)}, "
                    f"kv_shape={tuple(kv_meta.shape)}"
                )

            weights_dict[q_key] = q_scale
            weights_dict[kv_key] = kv_scale

    @staticmethod
    def _prepare_mxfp8_linear_weight(weight, meta_t, key):
        """Match a logical [K, N] split to MxFp8Linear's ND [N, K].

        Keep the result in ND format. ``MxFp8Linear.forward`` owns the one
        and only ND -> FRACTAL_NZ conversion. Converting here as well makes
        forward reinterpret an already-NZ tensor with ND strides and corrupts
        the Q-A/KV-A projection weights.
        """
        if tuple(weight.shape) == tuple(meta_t.shape):
            target_weight = weight
        elif (
            weight.ndim == 2
            and tuple(weight.transpose(0, 1).shape) == tuple(meta_t.shape)
        ):
            # Compatibility with older MegaKernel revisions whose state_dict
            # still declares Linear-style [N, K] parameters. New MLA-Prolog
            # modules should take the first branch and retain [K, N].
            target_weight = weight.transpose(0, 1).contiguous()
        else:
            raise RuntimeError(
                "MLA-Prolog split does not match the MegaKernel target: "
                f"key={key}, split_shape={tuple(weight.shape)}, "
                f"target_shape={tuple(meta_t.shape)}"
            )

        if target_weight.device.type == "npu":
            if torch_npu.get_npu_format(target_weight) == 29:
                # Do not call contiguous() on framework-owned internal-format
                # storage: even an apparently contiguous logical view may be
                # materialized by torch_npu.
                return target_weight
            # Normalize other NPU views to a dense logical matrix.
            target_weight = torch_npu.npu_format_cast(target_weight, 2)
        return target_weight.contiguous()

    @staticmethod
    def _to_dense_target_layout(weight, meta_t):
        if tuple(weight.shape) == tuple(meta_t.shape):
            return weight

        if not (
            weight.ndim >= 2
            and meta_t.ndim == weight.ndim + 2
            and tuple(meta_t.shape[-2:]) == (16, 32)
            and weight.numel() == meta_t.numel()
            and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-4])
        ):
            raise RuntimeError(
                "Cannot adapt dense tensor layout: "
                f"source_shape={tuple(weight.shape)}, "
                f"target_shape={tuple(meta_t.shape)}"
            )

        batch_shape = tuple(weight.shape[:-2])
        batch_ndim = len(batch_shape)
        outer_0 = int(meta_t.shape[-4])
        outer_1 = int(meta_t.shape[-3])

        def supported_logical_shape(matrix_shape):
            return matrix_shape in (
                (outer_1 * 16, outer_0 * 32),
                (outer_1 * 32, outer_0 * 16),
                (outer_0 * 16, outer_1 * 32),
            )

        source_matrix_shape = tuple(weight.shape[-2:])
        restored = weight.transpose(-2, -1)

        if supported_logical_shape(tuple(restored.shape[-2:])):
            # ModelSlim performs format_cast before exposing a transposed view.
            # Undo the view and retain the already-retiled storage.
            return restored.reshape(meta_t.shape)

        if source_matrix_shape == (outer_1 * 16, outer_0 * 32):
            return (
                weight.reshape(*batch_shape, outer_1, 16, outer_0, 32)
                .permute(
                    *range(batch_ndim),
                    batch_ndim + 2,
                    batch_ndim,
                    batch_ndim + 1,
                    batch_ndim + 3,
                )
                .contiguous()
            )

        if source_matrix_shape == (outer_1 * 32, outer_0 * 16):
            return (
                weight.reshape(*batch_shape, outer_1, 32, outer_0, 16)
                .permute(
                    *range(batch_ndim),
                    batch_ndim + 2,
                    batch_ndim,
                    batch_ndim + 3,
                    batch_ndim + 1,
                )
                .contiguous()
            )

        if source_matrix_shape == (outer_0 * 16, outer_1 * 32):
            return (
                weight.reshape(*batch_shape, outer_0, 16, outer_1, 32)
                .permute(
                    *range(batch_ndim),
                    batch_ndim,
                    batch_ndim + 2,
                    batch_ndim + 1,
                    batch_ndim + 3,
                )
                .contiguous()
            )

        raise RuntimeError(
            "Cannot adapt dense tensor layout: "
            f"source_shape={tuple(weight.shape)}, "
            f"target_shape={tuple(meta_t.shape)}"
        )

    @staticmethod
    def _adapt_scale_layout(weight, meta_t):
        """Normalize raw and ModelSlim-transposed MX block scales."""
        if tuple(weight.shape) == tuple(meta_t.shape):
            return weight
        if weight.numel() != meta_t.numel():
            return weight

        if weight.ndim >= 3 and int(weight.shape[-1]) == 2:
            output_major = weight.transpose(-3, -2)
            if tuple(output_major.shape) == tuple(meta_t.shape):
                return output_major

            if (
                meta_t.ndim == output_major.ndim - 1
                and tuple(output_major.shape[:-2])
                == tuple(meta_t.shape[:-1])
                and int(output_major.shape[-2])
                * int(output_major.shape[-1])
                == int(meta_t.shape[-1])
            ):
                return output_major.reshape(meta_t.shape)

            if (
                meta_t.ndim == weight.ndim - 1
                and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-1])
                and int(weight.shape[-2]) * int(weight.shape[-1])
                == int(meta_t.shape[-1])
            ):
                return weight.reshape(meta_t.shape)

        if (
            meta_t.ndim == weight.ndim + 1
            and int(meta_t.shape[-1]) == 2
            and tuple(weight.shape[:-1]) == tuple(meta_t.shape[:-2])
            and int(weight.shape[-1])
            == int(meta_t.shape[-2]) * int(meta_t.shape[-1])
        ):
            return weight.reshape(meta_t.shape)

        return weight

    @staticmethod
    def _adapt_dtype(weight, meta_t):
        if weight.dtype == meta_t.dtype:
            return weight

        float_dtypes = {torch.float16, torch.bfloat16, torch.float32}
        if weight.dtype in float_dtypes and meta_t.dtype in float_dtypes:
            return weight.to(dtype=meta_t.dtype)

        byte_dtypes = {torch.int8, torch.uint8}
        for dtype_name in (
            "float8_e4m3fn",
            "float8_e8m0fnu",
            "float4_e2m1fn_x2",
        ):
            dtype = getattr(torch, dtype_name, None)
            if dtype is not None:
                byte_dtypes.add(dtype)

        if (
            weight.dtype in byte_dtypes
            and meta_t.dtype in byte_dtypes
            and weight.element_size() == meta_t.element_size()
        ):
            try:
                return weight.view(meta_t.dtype)
            except (RuntimeError, TypeError):
                if {weight.dtype, meta_t.dtype} <= {torch.int8, torch.uint8}:
                    return weight.to(dtype=meta_t.dtype)
                # Never numerically cast FP4/FP8 payload bytes. Leave the
                # mismatch visible if this torch_npu build cannot reinterpret
                # the dtype without changing the encoded values.
                return weight

        return weight

    @classmethod
    def _adapt_weight(cls, key, weight, meta_t):
        adapted = weight

        if tuple(adapted.shape) != tuple(meta_t.shape):
            if (
                adapted.ndim == 2
                and tuple(adapted.transpose(0, 1).shape)
                == tuple(meta_t.shape)
            ):
                adapted = adapted.transpose(0, 1)
            elif (
                ".mlp." in key
                and adapted.ndim >= 2
                and meta_t.ndim == adapted.ndim + 2
                and tuple(meta_t.shape[-2:]) == (16, 32)
                and tuple(adapted.shape[:-2])
                == tuple(meta_t.shape[:-4])
            ):
                adapted = cls._to_dense_target_layout(adapted, meta_t)
            elif key.endswith((".weight_scale", "_weight_scale")):
                adapted = cls._adapt_scale_layout(adapted, meta_t)

        if tuple(adapted.shape) == tuple(meta_t.shape):
            adapted = cls._adapt_dtype(adapted, meta_t)
        return adapted

    def load_weights(self, weights_dict) -> None:
        weights_dict = dict(weights_dict)
        target_sd = self.model.state_dict()

        # SGLang's ModelSlim post-load path exposes MXFP8 linear weights as
        # transposed [in, out] views and renames the checkpoint scale to
        # weight_scale_inv.  Remember the corresponding weight keys before
        # normalizing the scale names below.  Usually _adapt_weight can infer
        # the transpose from shape, but TP8 q_b is square [2048, 2048], so
        # shape alone cannot distinguish [in, out] from [out, in].
        sglang_postprocessed_weight_keys = {
            key[: -len("weight_scale_inv")] + "weight"
            for key in weights_dict
            if key.endswith("weight_scale_inv")
        }

        for key in list(weights_dict):
            if key.endswith("weight_scale_inv"):
                mapped = key[:-len("_inv")]
                if mapped not in weights_dict:
                    weights_dict[mapped] = weights_dict.pop(key)

        self._expand_sglang_fused_qkv_a_weights(weights_dict, target_sd)

        new_sd = {}
        missing = []
        shape_mismatch = []
        dtype_mismatch = []

        for key, meta_t in target_sd.items():
            if key not in weights_dict:
                missing.append((key, tuple(meta_t.shape), meta_t.dtype))
                continue

            source_weight = weights_dict[key]
            is_transposed_view = (
                source_weight.ndim == 2
                and source_weight.stride(0) == 1
                and source_weight.stride(1) == source_weight.shape[0]
            )
            if (
                (key in sglang_postprocessed_weight_keys or is_transposed_view)
                and key.endswith(".self_attn.q_b_proj.weight")
                and source_weight.ndim == 2
                and source_weight.shape[0] == source_weight.shape[1]
                and tuple(source_weight.shape) == tuple(meta_t.shape)
            ):
                source_weight = source_weight.transpose(0, 1)
                print(
                    f"[q_b TP square fix] restored SGLang [in,out] to "
                    f"[out,in]: key={key} shape={tuple(source_weight.shape)}",
                    flush=True,
                )

            weight = self._adapt_weight(key, source_weight, meta_t)
            if tuple(meta_t.shape) != tuple(weight.shape):
                shape_mismatch.append(
                    (key, tuple(meta_t.shape), tuple(weight.shape))
                )
                continue
            if meta_t.dtype != weight.dtype:
                dtype_mismatch.append((key, meta_t.dtype, weight.dtype))
                continue

            print(f"[Debug] {key} shape is {tuple(meta_t.shape)}")
            new_sd[key] = weight

        if missing or shape_mismatch or dtype_mismatch:
            for key, shape, dtype in missing:
                print(
                    f"[Weight Missing] {key} target shape is {shape}, "
                    f"target dtype is {dtype}",
                    flush=True,
                )
            for key, expected, actual in shape_mismatch:
                print(
                    f"[Weight Shape Mismatch] {key} target shape is "
                    f"{expected}, but get {actual}",
                    flush=True,
                )
            for key, expected, actual in dtype_mismatch:
                print(
                    f"[Weight dtype Mismatch] {key} target dtype is "
                    f"{expected}, but get {actual}",
                    flush=True,
                )
            raise RuntimeError(
                "SGLang ModelSlim-processed weights are not compatible with "
                "Glm52MegaModel after adaptation: "
                f"missing={len(missing)}, "
                f"shape_mismatch={len(shape_mismatch)}, "
                f"dtype_mismatch={len(dtype_mismatch)}"
            )

        # assign=True后不做数据拷贝和buffer申请
        self.model.load_state_dict(new_sd, strict=True, assign=True)
