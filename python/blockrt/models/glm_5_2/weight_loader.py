"""Weight loader for the GLM5.2 model.

Loads the original HuggingFace-format safetensors checkpoint into a
``weight_dict`` without any transformation, device sharding, or layout
conversion.

The returned ``weight_dict`` uses the original HuggingFace parameter names
(e.g. ``model.embed_tokens.weight``, ``model.layers.{i}.*``,
``model.norm.weight``, ``lm_head.weight``), so it can be fed directly into
:class:`python.models.glm_5_2.glm5_2_model.Glm52MegaModel`.
"""

import json
import os
from glob import glob
from typing import Dict, Optional

import torch
from safetensors.torch import load_file

from blockrt.models.glm_5_2.model_args import ModelArgsGLM5

__all__ = [
    "WeightLoader",
    "load_glm5_2_weights",
]


class WeightLoader:
    """Load original GLM5.2 HuggingFace safetensors into a ``weight_dict``.

    The loader supports two shard-discovery strategies:

    1. **Index-driven**: if ``model.safetensors.index.json`` exists in the
       model directory, shard files are taken from the index's
       ``weight_map``. This preserves the original checkpoint ordering.
    2. **Glob-driven**: otherwise, all ``model-*.safetensors`` shards (plus
       the single-file ``model.safetensors`` if present) are loaded in
       sorted filename order.

    No weight transformation, TP sharding, or layout conversion is
    performed; the returned dict matches the original checkpoint 1:1.
    """

    INDEX_FILE = "model.safetensors.index.json"

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        model_dir: str,
    ) -> None:
        """Initialize the loader.

        Args:
            model_args: GLM5.2 model configuration. Retained for downstream
                callers / sanity checks; no transformation is performed.
            model_dir: Path to a HuggingFace-format model directory
                containing ``*.safetensors`` shards (and optionally an
                index file).
        """
        self.model_args = model_args
        self.model_dir = model_dir

    def _check_dir(self) -> None:
        if not os.path.isdir(self.model_dir):
            raise ValueError(f"Model directory does not exist: {self.model_dir}")

    def _load_via_index(self) -> Dict[str, torch.Tensor]:
        """Load shards listed in ``model.safetensors.index.json``."""
        index_path = os.path.join(self.model_dir, self.INDEX_FILE)
        if not os.path.exists(index_path):
            return {}

        with open(index_path, "r") as f:
            index = json.load(f)

        weight_map = index.get("weight_map", {})
        if not weight_map:
            return {}

        shard_files = sorted(set(weight_map.values()))
        weight_dict: Dict[str, torch.Tensor] = {}
        for shard_file in shard_files:
            shard_path = os.path.join(self.model_dir, shard_file)
            if not os.path.exists(shard_path):
                raise FileNotFoundError(
                    f"Shard file listed in index not found: {shard_path}"
                )
            weight_dict.update(load_file(shard_path, device="cpu"))
        return weight_dict

    def _load_via_glob(self) -> Dict[str, torch.Tensor]:
        """Load all ``model-*.safetensors`` (and single-file) shards."""
        shard_files = sorted(
            glob(os.path.join(self.model_dir, "model-*.safetensors"))
        )
        single_file = os.path.join(self.model_dir, "model.safetensors")
        if os.path.exists(single_file) and single_file not in shard_files:
            shard_files.append(single_file)

        weight_dict: Dict[str, torch.Tensor] = {}
        for shard_path in shard_files:
            weight_dict.update(load_file(shard_path, device="cpu"))
        return weight_dict

    def load(self, device: str = "cpu") -> Dict[str, torch.Tensor]:
        """Load all GLM5.2 weights and return them as a ``weight_dict``.

        Args:
            device: Target device for the loaded tensors. ``"cpu"`` by
                default. Use ``"npu"`` or ``"cuda"`` for immediate device
                placement.

        Returns:
            Dictionary mapping original HuggingFace parameter names to
            ``torch.Tensor`` objects, exactly as stored in the checkpoint.

        Raises:
            ValueError: If the model directory does not exist.
            FileNotFoundError: If a shard listed in the index is missing.
            RuntimeError: If no safetensors files are found.
        """
        self._check_dir()

        # Prefer the index file for deterministic ordering; fall back to glob.
        weight_dict = self._load_via_index()
        if not weight_dict:
            weight_dict = self._load_via_glob()

        if not weight_dict:
            raise RuntimeError(
                f"No safetensors weights found in {self.model_dir}. "
                f"Expected `model.safetensors` or `model-*.safetensors` shards."
            )

        final_weight_dict = {}
        n_layers = self.model_args.num_hidden_layers
        n_dense_layers = self.model_args.first_k_dense_replace
    
        # Non-layer tensors (embedding, norm, lm_head)
        for k, v in weight_dict.items():
            if k.find("model.layers.") == -1:
                final_weight_dict[k] = v.to(device)

        # Per-layer tensors
        for layer_idx in range(n_layers):
            prefix = f"model.layers.{layer_idx}."
            for k, v in weight_dict.items():
                if k.find(prefix) != -1:
                    final_weight_dict[k] = v.to(device)

        weight_dict = final_weight_dict

        return weight_dict


def load_glm5_2_weights(
    model_dir: str,
    model_args: Optional[ModelArgsGLM5] = None,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Convenience wrapper to load GLM5.2 weights into a ``weight_dict``.

    Args:
        model_dir: Path to a HuggingFace-format GLM5.2 model directory.
        model_args: Optional ``ModelArgsGLM5`` instance. Defaults to a
            fresh instance if ``None``.
        device: Target device (``"cpu"`` by default).

    Returns:
        Dictionary mapping original parameter names to tensors.
    """
    if model_args is None:
        model_args = ModelArgsGLM5()
    return WeightLoader(model_args, model_dir).load(device=device)
