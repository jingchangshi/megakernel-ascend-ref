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
        self.weight_dict = weight_dict
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model_cache = ModelCache()
        self.q_lora_rank = int(model_args.q_lora_rank)
        self._last_graph = None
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

    def __capture(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        with DAGCapture() as cap:
            self.outs = self.model.forward(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
        #print(f"{cap._nodes=}")
        num_experts = getattr(self.model.model_args, 'n_routed_experts', 0)
        skip_steps = 2 if num_experts else 0  # up_gate → swiglu → down_proj: skip 2 on inactive
        graph = cap.build(device_id=self.device_id,
                          callback="libskip_inactive_callback.so",
                          num_experts=num_experts,
                          skip_steps=skip_steps)
        self._last_graph = graph
        return graph

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids, positions, intermediate_tensors, inputs_embeds=None):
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

            if suffix == "weight":
                if weight.ndim != 2:
                    raise RuntimeError(
                        "SGLang fused q_a/kv_a projection weight must be "
                        f"2-D: key={fused_key}, shape={tuple(weight.shape)}"
                    )

                # Follow SGLang MLA Prolog preprocessing exactly at the
                # logical-matrix level. SGLang hands off Linear-style
                # [q_lora_rank + kv_rank, hidden_size] storage. MLA Prolog
                # consumes [hidden_size, rank], so transpose first and split
                # the last dimension at q_lora_rank.
                qkv_a_proj_weight = weight.transpose(0, 1)
                if int(qkv_a_proj_weight.shape[1]) <= self.q_lora_rank:
                    raise RuntimeError(
                        "Invalid SGLang fused q_a/kv_a projection width: "
                        f"key={fused_key}, transposed_shape="
                        f"{tuple(qkv_a_proj_weight.shape)}, "
                        f"q_lora_rank={self.q_lora_rank}"
                    )

                q_weight = qkv_a_proj_weight[
                    :, : self.q_lora_rank
                ].clone()
                kv_weight = qkv_a_proj_weight[
                    :, self.q_lora_rank :
                ].clone()

                weights_dict[q_key] = self._prepare_mxfp8_linear_weight(
                    q_weight, q_meta, q_key
                )
                weights_dict[kv_key] = self._prepare_mxfp8_linear_weight(
                    kv_weight, kv_meta, kv_key
                )
                continue

            # Quantization metadata, such as weight_scale, follows the output
            # channels in the original [q + kv, ...] order. It must be split
            # consistently, but must not be transposed or NPU format-cast as
            # though it were a matrix weight.
            split_dim = self._infer_split_dim(weight, q_meta, kv_meta)
            if split_dim is None:
                raise RuntimeError(
                    "Unable to split SGLang fused q_a/kv_a metadata tensor: "
                    f"key={fused_key}, source_shape={tuple(weight.shape)}, "
                    f"q_shape={tuple(q_meta.shape)}, "
                    f"kv_shape={tuple(kv_meta.shape)}"
                )

            q_size = q_meta.shape[split_dim]
            kv_size = kv_meta.shape[split_dim]
            weights_dict[q_key] = weight.narrow(
                split_dim, 0, q_size
            ).clone()
            weights_dict[kv_key] = weight.narrow(
                split_dim, q_size, kv_size
            ).clone()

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
            # The SGLang handoff may carry an internal-format tensor. Recover
            # a normal logical matrix before MxFp8Linear performs its layout.
            target_weight = torch_npu.npu_format_cast(target_weight, 2)
        return target_weight.contiguous()

    @staticmethod
    def _to_dense_target_layout(weight, meta_t):
        if tuple(weight.shape) == tuple(meta_t.shape):
            return weight

        if (
            weight.ndim >= 2
            and meta_t.ndim == weight.ndim + 2
            and tuple(meta_t.shape[-2:]) == (16, 32)
            and weight.numel() == meta_t.numel()
            and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-4])
        ):
            batch_shape = tuple(weight.shape[:-2])
            batch_ndim = len(batch_shape)
            outer_0 = int(meta_t.shape[-4])
            outer_1 = int(meta_t.shape[-3])
            source_matrix_shape = tuple(weight.shape[-2:])

            # Native packed-W4 NZ: source [N, K] and target
            # [K/32, N/16, 16, 32].  This is used by the fused DenseMLP
            # gate_up projection, DenseMLP down projection, and shared-expert
            # down projection.  Leading dimensions (for example, the routed
            # expert dimension) are preserved unchanged.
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

            # W4A8Linear gate_up layout: source [N, K] and target
            # [K/16, N/32, 16, 32].  The different block orientation is
            # declared by the target shape, so no module-name special case is
            # required.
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

            # Compatibility with older adaptive-quant modules that declare
            # [N/16, K/32, 16, 32].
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

    @classmethod
    def _adapt_weight(cls, key, weight, meta_t):
        if tuple(weight.shape) == tuple(meta_t.shape) and weight.dtype == meta_t.dtype:
            return weight

        if (
            ".mlp." in key
            and (key.endswith(".weight") or key.endswith("_weight"))
            and weight.ndim >= 2
            and meta_t.ndim == weight.ndim + 2
            and tuple(meta_t.shape[-2:]) == (16, 32)
            and tuple(weight.shape[:-2]) == tuple(meta_t.shape[:-4])
        ):
            # dtype check intentionally omitted: SGLang passes int8 while the
            # model declares uint8 (same 1-byte storage).  NZ reshape/permute
            # preserves the raw bytes; assign=True in load_state_dict handles
            # the dtype reinterpretation downstream.
            return cls._to_dense_target_layout(weight.contiguous(), meta_t)

        if (
            (key.endswith(".weight_scale") or key.endswith("_weight_scale"))
            and weight.numel() == meta_t.numel()
        ):
            # dtype check intentionally omitted: SGLang may store scales as
            # float32 while the model declares uint8.  reshape preserves
            # numel; assign=True handles dtype downstream.
            return weight.contiguous().reshape(meta_t.shape)

        float_dtypes = {torch.float16, torch.bfloat16, torch.float32}
        if (
            tuple(weight.shape) == tuple(meta_t.shape)
            and weight.dtype in float_dtypes
            and meta_t.dtype in float_dtypes
        ):
            return weight.to(dtype=meta_t.dtype)

        return weight

    def load_weights(self, weights_dict) -> None:
        weights_dict = dict(weights_dict)
        target_sd = self.model.state_dict()

        # Map SGLang's _weight_scale_inv keys to megakernel's _weight_scale.
        # SGLang's W4A8 quant method registers scales as "w13_weight_scale_inv"
        # / "w2_weight_scale_inv", but megakernel's W4A8GroupedLinear declares
        # "w13_weight_scale" / "w2_weight_scale".  The _inv suffix is dropped
        # so the keys match the target state_dict.
        for key in list(weights_dict):
            if key.endswith("_weight_scale_inv"):
                mapped = key[:-len("_inv")]
                if mapped not in weights_dict:
                    weights_dict[mapped] = weights_dict.pop(key)

        self._expand_sglang_fused_qkv_a_weights(weights_dict, target_sd)

        # Normalize tensors against the model-declared target before the
        # post-adapter audit.  This resolves the two compatible mismatch
        # families observed in weight_diff.json:
        #   * floating tensors with identical shapes but different precision;
        #   * packed-W4 weights/scales with identical storage but different
        #     logical/NZ views.
        for key, meta_t in target_sd.items():
            if key in weights_dict:
                weights_dict[key] = self._adapt_weight(
                    key, weights_dict[key], meta_t
                )
        new_sd = {}

        for key, meta_t in target_sd.items():
            if key in weights_dict.keys():
                weight = weights_dict[key]
                weight = self._adapt_weight(key, weight, meta_t)
                if meta_t.shape != weight.shape:
                    print(f"[Weight Shape Mismatch] ${key} target shape is ${tuple(meta_t.shape)}, but get ${tuple(weight.shape)}")
                else:
                    if meta_t.dtype != weight.dtype:
                        print(f"[Weight dtype Mismatch] ${key} target dtype is ${meta_t.dtype}, but get ${weight.dtype}")
                    print(f"[Debug] ${key} shape is ${tuple(meta_t.shape)}")
                    new_sd[key] = weight

        # assign=True后不做数据拷贝和buffer申请
        self.model.load_state_dict(new_sd, strict=True, assign=True)
