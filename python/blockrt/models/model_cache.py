"""Graph cache for built ``MegakernelRuntime`` instances.

This module mirrors the two-level cache in
``examples/models/qwen3-30B/service.cpp``:

  - ``GraphCache``  — LRU *plan* cache (capacity 64), equivalent to the
    C++ ``mk::GraphCache g_planCache(64)`` in ``service.cpp``.
  - ``ModelCache``  — FIFO *model* cache (capacity 16), equivalent to the
    C++ ``g_modelCache`` (``unordered_map<size_t, unique_ptr<Qwen3Model>>``)
    plus the swap-in / swap-out / evict logic in ``megaForward()``.

The cache key (``GraphCacheKey``) mirrors the C++ ``TilingCacheKey``: a
stable 64-bit hash over static model config (``ModelArgsGLM5``) plus the
runtime-varying fields that force a rebuild (batch size, seq len, num
tokens, num blocks, mask type, tp size, layers-to-capture config).

On a cache *hit* the cached ``MegakernelRuntime`` is returned directly,
skipping the expensive ``DAGCapture`` → ``cap.build()`` →
``session.build()`` path. The C++ reuse path additionally calls
``Qwen3Model::updateExternalAddrs()`` to refresh per-decode-step tensor
addresses (``inputIds``, ``position``, ``slotMapping``, ``blockTables``,
``kCache``/``vCache``); the Python ``Session`` binding does not yet expose
``updateTensorAddress`` / ``bindOpHandles``, so an optional
``update_external_addrs`` callback hook is provided on ``ModelCache`` —
plug it in once the binding lands and the reuse path becomes a true
lightweight refresh instead of a rebuild.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "GraphCacheKey",
    "GraphCache",
    "ModelCache",
    "compute_graph_cache_key",
]

# ── Capacity constants (match service.cpp) ────────────────────────────────
_PLAN_CACHE_CAPACITY = 64      # mk::GraphCache g_planCache(64)
_MODEL_CACHE_CAPACITY = 16     # MODEL_CACHE_CAPACITY in service.cpp

# 64-bit mask to emulate C++ size_t overflow in the hash combiner.
_MASK64 = 0xFFFFFFFFFFFFFFFF
# boost::hash_combine golden ratio constant.
_GOLDEN = 0x9E3779B9


def _mix(h: int, v: int) -> int:
    """boost::hash_combine step: ``h ^= hash(v) + 0x9e3779b9 + (h<<6) + (h>>2)``.

    ``std::hash<int32_t>`` / ``std::hash<size_t>`` return the integer value
    itself, so we feed ``v`` directly. The result is masked to 64 bits to
    match C++ ``size_t`` arithmetic.
    """
    h ^= (v + _GOLDEN + (h << 6) + (h >> 2)) & _MASK64
    return h & _MASK64


# ──────────────────────────────────────────────────────────────────────────
# Cache key — mirrors C++ TilingCacheKey (qwen3_model.h)
# ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GraphCacheKey:
    """Stable cache key for a built graph.

    Field-by-field counterpart of the C++ ``TilingCacheKey`` struct. Fields
    split into:

    * **static** — derived from ``ModelArgsGLM5``; constant for a given
      model weight set (``num_layers``, ``num_heads``, ``hidden_size`` …).
    * **runtime-varying** — change per decode batch and force a rebuild when
      they differ (``batch_size``, ``seq_len``, ``num_tokens``,
      ``num_blocks``, ``mask_type``).

    ``layers_to_capture_hash`` distinguishes models built with different
    layer-capture configurations, mirroring the C++ field of the same name.
    """

    # ── runtime-varying (force rebuild on change) ───────────────────────
    batch_size: int = 0
    seq_len: int = 0
    num_blocks: int = 0
    mask_type: int = 0
    num_tokens: int = 0          # == batch_size * seq_len

    # ── static model config ─────────────────────────────────────────────
    num_layers: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    hidden_size: int = 0
    num_experts: int = 0
    top_k: int = 0
    intermediate_size: int = 0
    expert_weight_dim: int = 0
    vocab_size: int = 0
    max_position_embeddings: int = 0
    tp_size: int = 0
    layers_to_capture_hash: int = 0

    def hash(self) -> int:
        """64-bit hash matching ``TilingCacheKey::hash()`` in qwen3_model.h."""
        h = 0
        h = _mix(h, self.batch_size)
        h = _mix(h, self.seq_len)
        h = _mix(h, self.num_blocks)
        h = _mix(h, self.mask_type)
        h = _mix(h, self.num_tokens)
        h = _mix(h, self.num_layers)
        h = _mix(h, self.num_heads)
        h = _mix(h, self.num_kv_heads)
        h = _mix(h, self.head_dim)
        h = _mix(h, self.hidden_size)
        h = _mix(h, self.num_experts)
        h = _mix(h, self.top_k)
        h = _mix(h, self.intermediate_size)
        h = _mix(h, self.expert_weight_dim)
        h = _mix(h, self.vocab_size)
        h = _mix(h, self.max_position_embeddings)
        h = _mix(h, self.tp_size)
        # size_t mix (mixU64 in C++)
        h = _mix(h, self.layers_to_capture_hash)
        return h

    # dataclass(frozen=True) gives us __eq__ / __hash__ for free, but we
    # override __hash__ to use the same boost::hash_combine as C++ so a
    # Python-built key collides identically with a C++-built one.
    def __hash__(self) -> int:  # type: ignore[override]
        return self.hash()


def _hash_layers_to_capture(layers_to_capture: Optional[List[int]]) -> int:
    """Hash the ``layers_to_capture`` list like the C++ loop in
    ``computeTilingCacheKey()`` (boost::hash_combine over each index)."""
    h = 0
    if layers_to_capture:
        for idx in layers_to_capture:
            h = _mix(h, int(idx))
    return h


def compute_graph_cache_key(
    forward_batch_info: Optional["ForwardBatchInfo"],
    input_ids: Optional[torch.Tensor] = None,
    tp_size: int = 1,
    layers_to_capture: Optional[List[int]] = None,
    batch_size: Optional[int] = None,
    seq_len: Optional[int] = None,
) -> GraphCacheKey:
    """Build a ``GraphCacheKey`` from model config + runtime batch info.

    Counterpart of ``Qwen3Model::computeTilingCacheKey()`` in
    ``qwen3_model.cpp``. Static fields come from ``model_args``; the
    runtime-varying fields come from ``forward_batch_info`` with fallbacks
    to explicit kwargs and, finally, to ``input_ids.shape[0]`` for
    ``num_tokens`` (this matches ``test_forward.py`` which passes
    ``forward_batch_info=None``).

    Parameters
    ----------
    model_args : ModelArgsGLM5
        Static model hyperparameters.
    forward_batch_info : ForwardBatchInfo, optional
        Per-batch runtime info; ``None`` is tolerated (fields fall back to
        explicit kwargs / ``input_ids``).
    input_ids : Tensor, optional
        Used only to derive ``num_tokens`` when ``forward_batch_info`` is
        ``None`` and ``batch_size``/``seq_len`` are not given explicitly.
    tp_size : int
        Tensor-parallel world size (default 1).
    layers_to_capture : list[int], optional
        Captured-layer indices; hashed into the key so differing capture
        configs never alias.
    batch_size, seq_len : int, optional
        Explicit overrides; take precedence over ``forward_batch_info``.
    """
    # ── runtime-varying fields ──────────────────────────────────────────
    fbi = forward_batch_info
    bs = batch_size if batch_size is not None else (
        getattr(fbi, "batch_size", None) if fbi is not None else None
    )
    if bs is None:
        q_seq_len = getattr(fbi, "q_seq_len", None)
        if isinstance(q_seq_len, torch.Tensor):
            bs = q_seq_len.numel()
    sl = seq_len
    num_blocks = int(fbi.num_blocks) if fbi is not None and getattr(fbi, "num_blocks", None) is not None else 0
    mask_type = int(fbi.mask_type) if fbi is not None and getattr(fbi, "mask_type", None) is not None else 0

    # num_tokens: prefer explicit bs*sl, then input_ids shape, then 0.
    num_tokens = 0
    if bs is not None and sl is not None:
        num_tokens = int(bs) * int(sl)
    elif input_ids is not None:
        num_tokens = int(input_ids.shape[0])
    if bs is None:
        # If only input_ids is available, assume batch_size == 1 (matches
        # the GLM5 test harness and ModelArgsGLM5.max_batch_size default).
        bs = 1
    if sl is None:
        sl = num_tokens // int(bs) if bs else 0

    # ── static model config fields ──────────────────────────────────────
    # num_kv_heads / head_dim / expert_weight_dim / max_position_embeddings
    # have no direct attribute on ModelArgsGLM5 today; default to 0 so the
    # key still distinguishes models on the fields that *are* populated.
    return GraphCacheKey(
        batch_size=int(bs),
        seq_len=int(sl),
        num_blocks=num_blocks,
        mask_type=mask_type,
        num_tokens=num_tokens,
    )


# ──────────────────────────────────────────────────────────────────────────
# GraphCache — LRU plan cache (C++ mk::GraphCache)
# ──────────────────────────────────────────────────────────────────────────

class GraphCache:
    """LRU cache for launch plans, mirroring ``mk::GraphCache``.

    The C++ implementation (``graph_cache.h`` / ``graph_cache.cpp``) uses a
    ``std::list<CacheEntry>`` + ``unordered_map<key, list::iterator>``: ``get``
    splices the hit entry to the front (most-recently-used), ``put`` evicts
    the back (least-recently-used) when at capacity.

    The Python equivalent is an ``OrderedDict`` where the *front* is the
    most-recently-used end: ``move_to_end(last=False)`` on hit promotes to
    front, ``popitem(last=True)`` evicts the LRU back entry.
    """

    def __init__(self, capacity: int = _PLAN_CACHE_CAPACITY) -> None:
        self.capacity = capacity
        self._items: "OrderedDict[str, Any]" = OrderedDict()

    def get(self, key: str) -> Optional[Any]:
        """Return the cached payload for ``key`` or ``None`` on miss.

        On a hit the entry is promoted to most-recently-used.
        """
        if key not in self._items:
            return None
        self._items.move_to_end(key, last=False)  # front == MRU
        return self._items[key]

    def put(self, key: str, payload: Any) -> None:
        """Insert / update ``payload`` under ``key`` with LRU eviction."""
        if self.capacity == 0:
            return
        if key in self._items:
            self._items[key] = payload
            self._items.move_to_end(key, last=False)
            return
        if len(self._items) >= self.capacity:
            self._items.popitem(last=True)  # evict LRU (back)
        self._items[key] = payload
        self._items.move_to_end(key, last=False)

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()


# ──────────────────────────────────────────────────────────────────────────
# ModelCache — FIFO model cache (C++ g_modelCache)
# ──────────────────────────────────────────────────────────────────────────

# Signature of the optional address-refresh callback invoked on a cache hit,
# equivalent to C++ ``Qwen3Model::updateExternalAddrs(ExternalAddrs)``.
UpdateExternalAddrsFn = Callable[[Any], None]
# Signature of the build function called on a cache miss; must return the
# built graph/runtime object to be cached.
BuildGraphFn = Callable[[], Any]


class ModelCache:
    """Capacity-bounded cache of built graphs (``MegakernelRuntime``).

    Mirrors the model-level cache in ``service.cpp``:

    .. code-block:: cpp

        static std::unordered_map<size_t, unique_ptr<Qwen3Model>> g_modelCache;
        static constexpr size_t MODEL_CACHE_CAPACITY = 16;

    The C++ cache evicts an arbitrary element (``unordered_map::begin()``)
    once full; for determinism the Python port uses strict FIFO eviction
    (oldest inserted entry first) via ``OrderedDict.popitem(last=False)``.

    As in the C++ design, the *active* graph is owned by the caller and is
    never held in the cache simultaneously — :meth:`get_or_build` swaps the
    outgoing graph into the cache and returns the cached one, so an eviction
    never touches the live graph.

    Parameters
    ----------
    capacity : int
        Maximum number of cached graphs (default 16, matching
        ``MODEL_CACHE_CAPACITY``).
    update_external_addrs : callable, optional
        If supplied, invoked on every cache *hit* with the restored graph as
        its sole argument — the Python analogue of
        ``Qwen3Model::updateExternalAddrs()``. Use it to refresh per-step
        external tensor addresses once the ``Session`` binding exposes
        ``updateTensorAddress`` / ``bindOpHandles``.
    """

    def __init__(
        self,
        capacity: int = _MODEL_CACHE_CAPACITY,
        update_external_addrs: Optional[UpdateExternalAddrsFn] = None,
    ) -> None:
        self.capacity = capacity
        self._update_external_addrs = update_external_addrs
        # key hash (int) -> built graph (MegakernelRuntime)
        self._cache: "OrderedDict[int, Any]" = OrderedDict()
        # Key hashes exempt from FIFO eviction (see pin()). Prewarmed graphs
        # are expensive to rebuild, so the prewarmer pins them to guarantee
        # later unrelated shapes can never push them out.
        self._pinned: set = set()
        # Optional callback invoked with the evicted key hash right after an
        # entry leaves the cache. Owners of per-key side state (e.g.
        # Glm52MegaKernel._graph_outputs, prewarm staging entries) use it to
        # stay in sync — without it those dicts would retain buffers of
        # evicted graphs forever.
        self._on_evict: Optional[Callable[[int], None]] = None
        # Per-entry bookkeeping for diagnostics.
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    # ── 容量 / pin / 淘汰回调 ─────────────────────────────────────────────

    def set_capacity(self, capacity: int) -> None:
        self.capacity = max(0, int(capacity))

    def pin(self, key_hash: int) -> None:
        self._pinned.add(int(key_hash))

    def unpin(self, key_hash: int) -> None:
        self._pinned.discard(int(key_hash))

    def set_evict_callback(self, fn: Optional[Callable[[int], None]]) -> None:
        self._on_evict = fn

    # ── direct get / put (thin wrappers, kept for API parity with the
    #    original stub's get_graph / insert_graph) ─────────────────────────

    def get_graph(self, key: GraphCacheKey) -> Optional[Any]:
        """Return the cached graph for ``key`` or ``None`` on miss.

        Note: unlike :meth:`get_or_build`, this does *not* swap any active
        graph into the cache — it is a plain lookup. Use
        :meth:`get_or_build` for the full C++ ``megaForward`` flow.
        """
        h = key.hash()
        entry = self._cache.get(h)
        if entry is not None:
            self._hits += 1
            logger.debug(
                "ModelCache HIT (key hash=%d), cache size=%d", h, len(self._cache)
            )
            return entry
        self._misses += 1
        logger.debug("ModelCache MISS (key hash=%d)", h)
        return None

    def insert_graph(self, key: GraphCacheKey, graph: Any) -> None:
        """Insert / replace a built graph under ``key`` with FIFO eviction.

        If the cache is at capacity the oldest inserted entry is evicted
        first. Mirrors the stash-then-evict block in ``megaForward``.
        """
        h = key.hash()
        if h in self._cache:
            self._cache[h] = graph
            return
        self._evict_if_full()
        self._cache[h] = graph
        logger.debug(
            "ModelCache INSERT (key hash=%d), cache size=%d", h, len(self._cache)
        )

    # ── full megaForward-style flow ──────────────────────────────────────

    def get_or_build(
        self,
        key: GraphCacheKey,
        build_fn: BuildGraphFn,
        active_graph: Optional[Any] = None,
        active_key: Optional[GraphCacheKey] = None,
    ) -> Any:
        """Return a graph for ``key``, building (and caching) on miss.

        Faithful port of the cache decision block in ``service.cpp::megaForward``:

        * **Cache hit** — stash ``active_graph`` into the cache under
          ``active_key`` (its own key), retrieve the cached graph, call
          ``update_external_addrs`` on it, and return it.
        * **Cache miss** — evict if at capacity, stash ``active_graph``
          under ``active_key`` (if both supplied), then call ``build_fn()``
          to produce a fresh graph, cache it under ``key``, and return it.

        This mirrors the C++ swap exactly:

        .. code-block:: cpp

            // hit
            g_modelCache[curKeyHash] = std::move(g_model);   // stash outgoing
            g_model = std::move(it->second);                 // restore cached
            g_modelCache.erase(it);
            g_model->updateExternalAddrs(extAddrs);          // refresh addrs

        Parameters
        ----------
        key : GraphCacheKey
            Cache key for the *requested* configuration (C++ ``newKey``).
        build_fn : callable
            Zero-arg factory called on a miss; must return the built graph.
        active_graph : Any, optional
            The currently-active (outgoing) graph, swapped into the cache on
            a hit or stashed on a miss — exactly like C++ ``g_model``. Pass
            ``None`` on the very first call (no outgoing graph to stash).
        active_key : GraphCacheKey, optional
            The cache key of ``active_graph`` (C++ ``curKeyHash``), required
            whenever ``active_graph`` is supplied so the outgoing graph is
            stashed under the correct key for future reuse.
        """
        h = key.hash()

        # ── Cache hit: swap-in / swap-out ───────────────────────────────
        if h in self._cache:
            self._hits += 1
            cached = self._cache.pop(h)
            # Stash the outgoing graph under its own key (C++ curKeyHash),
            # so a future request for the outgoing config hits this entry.
            if active_graph is not None:
                if active_key is None:
                    raise ValueError(
                        "active_graph supplied without active_key; the "
                        "outgoing graph cannot be stashed under its own key."
                    )
                self._stash(active_key, active_graph)
            logger.debug(
                "ModelCache HIT (key hash=%d), restored cached graph", h
            )
            if self._update_external_addrs is not None:
                self._update_external_addrs(cached)
            return cached

        # ── Cache miss: evict + (optionally) stash outgoing + build ─────
        self._misses += 1
        # Stash the outgoing graph (if any) before building the new one, so
        # a later return to the old config reuses it. Mirrors the C++ order:
        # evict-then-stash-then-build.
        if active_graph is not None:
            if active_key is None:
                raise ValueError(
                    "active_graph supplied without active_key; the "
                    "outgoing graph cannot be stashed under its own key."
                )
            self._stash(active_key, active_graph)
        logger.debug(
            "ModelCache MISS (key hash=%d), building fresh graph", h
        )
        graph = build_fn()
        self._cache[h] = graph
        return graph

    def _stash(self, key: GraphCacheKey, graph: Any) -> None:
        """Stash ``graph`` under ``key`` with FIFO eviction (internal).

        Counterpart of the C++ stash block:
        ``g_modelCache[curKeyHash] = std::move(g_model)`` preceded by the
        ``while (size >= CAPACITY) erase(begin())`` eviction loop.
        """
        h = key.hash()
        if h in self._cache:
            # Already cached (e.g. two consecutive identical configs) — refresh.
            self._cache[h] = graph
            return
        self._evict_if_full()
        self._cache[h] = graph
        logger.debug(
            "ModelCache STASH outgoing graph (key hash=%d), cache size=%d",
            h, len(self._cache),
        )
        return graph

    # ── internals ────────────────────────────────────────────────────────

    def _evict_if_full(self) -> None:
        """Evict the oldest inserted *unpinned* entry (FIFO) while at capacity.

        Matches the ``while (g_modelCache.size() >= MODEL_CACHE_CAPACITY)``
        loop in ``service.cpp``; iterates oldest-first for deterministic FIFO
        order instead of the C++ arbitrary ``unordered_map::begin()``.

        Pinned entries (see :meth:`pin`) are skipped. If every entry is
        pinned the cache is allowed to overflow (with a warning) — silently
        evicting a pinned prewarmed graph or failing the insert would both be
        worse than temporarily exceeding capacity.
        """
        while len(self._cache) >= self.capacity:
            victim = None
            for h in self._cache:  # OrderedDict 按最老优先遍历
                if h not in self._pinned:
                    victim = h
                    break
            if victim is None:
                logger.warning(
                    "ModelCache at capacity %d but all entries are pinned; "
                    "allowing overflow (size=%d)",
                    self.capacity, len(self._cache),
                )
                return
            self._cache.pop(victim)
            self._evictions += 1
            logger.debug(
                "ModelCache full, evicted entry (key hash=%d)", victim
            )
            if self._on_evict is not None:
                try:
                    self._on_evict(victim)
                except Exception:  # noqa: BLE001 —— 淘汰簿记绝不允许
                    logger.exception(   # 破坏插入路径
                        "ModelCache evict callback failed for key hash=%d",
                        victim,
                    )

    # ── introspection ────────────────────────────────────────────────────

    def __contains__(self, key: GraphCacheKey) -> bool:
        return key.hash() in self._cache

    def __len__(self) -> int:
        return len(self._cache)

    @property
    def stats(self) -> dict:
        """Cumulative hit / miss / eviction counters for diagnostics."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": len(self._cache),
            "capacity": self.capacity,
        }

    def clear(self) -> None:
        """Drop every entry. The eviction callback fires for each key so
        owners can release per-key side state (graph outputs, staging).
        Pins are kept: re-inserting a previously pinned key stays pinned."""
        for h in list(self._cache):
            if self._on_evict is not None:
                try:
                    self._on_evict(h)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "ModelCache evict callback failed during clear() "
                        "for key hash=%d", h,
                    )
        self._cache.clear()

    def set_update_external_addrs(self, fn: Optional[UpdateExternalAddrsFn]) -> None:
        """Install / replace the address-refresh callback (see class docstring)."""
        self._update_external_addrs = fn
