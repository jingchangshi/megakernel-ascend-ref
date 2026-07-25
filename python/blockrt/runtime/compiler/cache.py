"""Persistent kernel binary cache with automatic compilation.

``GlobalKernelCache`` manages the lifecycle of compiled Triton kernel
binaries: registration, lookup-then-compile, disk persistence, and
orphaned-entry recovery from the cache directory.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from blockrt.opnode import KernelHashInfo

logger = logging.getLogger(__name__)


class GlobalKernelCache:
    """Persistent two-tier kernel binary cache.

    Tier 1 — in-memory index:  ``_kernels[KernelHashInfo] → Path``
    Tier 2 — on-disk registry: ``{cache_root}/registry.json`` + per-kernel dirs

    On init, loads the registry JSON and scans the cache directory for orphaned
    entries to recover.

    Attributes:
        cache_root: Root directory for cached binaries and registry.
    """

    REGISTRY_FILE = "registry.json"

    def __init__(self, cache_root: Path):
        from .compiler import KernelCompiler

        self.cache_root = Path(cache_root)
        self.registry_file = self.cache_root / self.REGISTRY_FILE

        self._kernels: dict[KernelHashInfo, Path] = {}
        self._compile_times: dict[KernelHashInfo, str] = {}

        self.compiler = KernelCompiler()
        self._load_registry()

        logger.info(f"GlobalKernelCache initialized at {self.cache_root}")

    # ── persistence ───────────────────────────────────────────────────────

    def _load_registry(self) -> None:
        from .compiler import KernelCompiler

        loaded = 0
        if self.registry_file.exists():
            try:
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for entry_data in data.get("kernels", []):
                    config = KernelHashInfo.from_dict(entry_data["config"])
                    binary_path = Path(entry_data["binary_path"])
                    if binary_path.exists():
                        self._kernels[config] = binary_path
                        self._compile_times[config] = entry_data.get("compile_time", "")
                        loaded += 1
                    else:
                        logger.warning(f"Binary missing for {config.kernel_name}, skipping")
                logger.info(f"Loaded {loaded} kernel entries from registry file")
            except Exception as e:
                logger.error(f"Failed to load registry file: {e}")

        scanned = 0
        if self.cache_root.exists():
            for meta_path in self.cache_root.rglob(KernelCompiler.COMPILE_DATA_NAME):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)

                    config_dict = meta.get("config")
                    if not config_dict:
                        continue

                    config = KernelHashInfo.from_dict(config_dict)
                    if config in self._kernels:
                        continue

                    expected_hash = config.to_hash()
                    expected_name = config.kernel_name

                    binary_path = meta_path.parent / KernelCompiler.BINARY_NAME
                    if not binary_path.exists():
                        continue

                    actual_hash = meta_path.parent.name
                    actual_name = meta_path.parent.parent.name

                    if actual_hash != expected_hash or actual_name != expected_name:
                        logger.warning(
                            f"Path mismatch: expected {expected_name}/{expected_hash}, "
                            f"got {actual_name}/{actual_hash}"
                        )

                    self._kernels[config] = binary_path
                    self._compile_times[config] = meta.get("compile_time") or datetime.now().isoformat()
                    scanned += 1

                except Exception as e:
                    logger.debug(f"Skipping {meta_path}: {e}")
                    continue

        total = len(self._kernels)
        logger.info(
            f"Recovered {scanned} kernels from cache dir (total: {total}), "
            f"loaded={loaded} scanned={scanned}"
        )

    def _save_registry(self) -> None:
        self.cache_root.mkdir(parents=True, exist_ok=True)

        entries: list[dict[str, Any]] = []
        for config, binary_path in self._kernels.items():
            config_hash = config.to_hash()
            entries.append({
                "kernel_id": f"{config.kernel_name}_{config_hash}",
                "op_name": config.kernel_name,
                "config": config.to_dict(),
                "config_hash": config_hash,
                "binary_path": str(binary_path),
                "compile_time": self._compile_times.get(config, ""),
            })

        data = {
            "updated_at": datetime.now().isoformat(),
            "kernels": entries,
        }

        temp_file = self.registry_file.with_suffix(".tmp")
        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            temp_file.replace(self.registry_file)
        except Exception as e:
            logger.error(f"Failed to save registry: {e}")
            if temp_file.exists():
                temp_file.unlink()
            raise

    def finalize(self) -> None:
        self._save_registry()

    # ── public API ────────────────────────────────────────────────────────

    def register(self, config: KernelHashInfo, binary_path: Path) -> Path:
        existing = self._kernels.get(config)
        if existing is not None:
            logger.info(f"Kernel already registered: {config.kernel_name}_{config.to_hash()}")
            return existing

        self._kernels[config] = Path(binary_path)
        self._compile_times[config] = datetime.now().isoformat()
        logger.info(f"Registered kernel: {config.kernel_name}_{config.to_hash()} -> {binary_path}")
        return binary_path

    def lookup(self, config: KernelHashInfo) -> Path | None:
        return self._kernels.get(config)

    def get_or_create(self, triton_fn, config: KernelHashInfo) -> Path:
        existing = self.lookup(config)
        if existing is not None:
            return existing

        # Pre-compiled AscendC kernel path (ccec output, not Triton JIT)
        if isinstance(triton_fn, (str, Path)):
            return Path(triton_fn).resolve()

        logger.info(f"Compiling kernel: {config.kernel_name}_{config.to_hash()}")
        binary_path = self.compiler.compile(self.cache_root, triton_fn, config)
        return self.register(config=config, binary_path=binary_path)

    def unregister(self, config: KernelHashInfo) -> bool:
        if config not in self._kernels:
            return False
        del self._kernels[config]
        self._compile_times.pop(config, None)
        logger.info(f"Unregistered kernel: {config.kernel_name}_{config.to_hash()}")
        return True

    def clear(self) -> None:
        count = len(self._kernels)
        self._kernels.clear()
        self._compile_times.clear()
        self._save_registry()
        logger.info(f"Cleared {count} kernel entries from registry")

    def __contains__(self, config: KernelHashInfo) -> bool:
        return config in self._kernels
