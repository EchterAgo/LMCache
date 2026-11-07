# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the lazy-offload path on a hybrid (Mamba/attention)
KV-cache layout.

Covers the three blockers that ``lmcache.mp.lazy_offload`` exposed on the
Qwen3.8-Flash-Next layouts:

- MTP (group token spans ``[1600, 1600, 1600, 1600, 0, 1600]``): a zero-span
  spec-decode scratch group, and align-mode mamba block tables padded with
  vLLM's null placeholder block.
- DFlash2 (``[3200, 3200, 3200, 3200, 0, 3200, 64]``): the drafter's
  sliding-window group, whose real out-of-window blocks never carry a
  prefix-cache hash.

- ``2b5ec51d``: ``_drain`` divided the scheduled-token count by every group
  span, so the zero-span scratch group raised ``ZeroDivisionError`` on the
  first drain and killed the EngineCore.
- ``0bd3219c``: ``add_store_candidate`` snapshotted a hash for every covered
  block including the null placeholder (which never carries one), so the
  eviction-aware policy rejected every store op as ``rejected_unhashed`` and
  the LMCache prefix cache never populated on a hybrid model.
- (this change): the same rejection recurred with DFlash2 because a real
  sliding-window group's out-of-window blocks keep ``block_hash is None``
  forever (vLLM only hashes what can still serve a hit). The snapshot now
  skips unhashed blocks in groups declared sliding-window.

- (SWA geometry skip): vLLM v0.35 exposes the model's sliding-window (SWA)
  KV group to the connector; when its sub-chunk window does not align to
  the group's ``tokens_per_block`` (e.g. window 2048 vs block 3648 forced
  by another group's GDN alignment), the server used to reject the whole
  KV registration and crash-loop the engine. The conversion now skips such
  a group from offload with a loud one-time warning (old-stack behavior:
  offload the full-attention groups only), and the lazy-offload snapshot
  must not eviction-track blocks of a skipped group.

A real ``vllm.v1.core.block_pool.BlockPool`` is used so ``is_null``, the free
queue, and ``touch``/``free_blocks`` behave exactly as in production.
"""

# Standard
import logging
from dataclasses import dataclass
from types import SimpleNamespace

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm import kv_cache_groups as kv_cache_groups_module
from lmcache.integration.vllm.kv_cache_groups import (
    create_engine_group_infos_from_vllm,
    get_group_offload_skipped,
)
from lmcache.integration.vllm.lazy_offload_manager import LazyOffloadManager
from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestMetadata
from lmcache.integration.vllm.vllm_multi_process_adapter import LoadStoreOp
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.token_codec import pack_token_ids

vllm_block_pool = pytest.importorskip(
    "vllm.v1.core.block_pool", reason="lazy offload needs the vLLM block pool"
)
BlockPool = vllm_block_pool.BlockPool


class _FakeCompletionTracker:
    """Single-worker completion tracker: every batch settles on one receipt."""

    def __init__(self) -> None:
        self._pending: dict[str, int] = {}

    def update_pending_store_count(self, request_id: str, count: int, /) -> bool:
        self._pending[request_id] = self._pending.get(request_id, 0) + count
        return True


def _make_pool(num_blocks: int = 8) -> BlockPool:
    return BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16)


def _hash_block(pool: BlockPool, block_id: int, tag: bytes) -> None:
    """Give a real block a prefix-cache hash, as ``cache_full_blocks`` would."""
    pool.blocks[block_id].set_block_hash(tag, num_tokens=16)


def _store_meta(
    request_id: str,
    block_ids_per_group: list[list[int]],
    token_ids: list[int],
    start: int,
    end: int,
) -> LMCacheMPRequestMetadata:
    op = LoadStoreOp(
        token_bytes=pack_token_ids(token_ids),
        block_ids=[list(group) for group in block_ids_per_group],
        start=start,
        end=end,
    )
    return LMCacheMPRequestMetadata(request_id=request_id, direction="STORE", op=op)


def _scheduler_output(
    total_num_scheduled_tokens: int,
    new_block_ids: list[list[int]] | None = None,
) -> SimpleNamespace:
    """Minimal stand-in for the attributes ``_drain``/``_new_blocks`` read."""
    cached = SimpleNamespace(
        req_ids=[],
        new_block_ids=new_block_ids or [],
        resumed_req_ids=set(),
    )
    return SimpleNamespace(
        total_num_scheduled_tokens=total_num_scheduled_tokens,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
    )


# ---------------------------------------------------------------------------
# Fix 2b5ec51d: zero-span scratch group must not crash the drain estimate
# ---------------------------------------------------------------------------


def test_drain_skips_zero_span_scratch_group():
    """A Qwen3.8-style layout with a 0-token scratch group must not raise.

    Before the fix, ``est_next_step_blocks`` divided by every group span and
    the scratch group's 0 raised ``ZeroDivisionError`` on the first drain.
    """
    manager = LazyOffloadManager(
        configs={},  # default EVICTION_AWARE policy
        group_tokens_per_block=[1600, 1600, 1600, 1600, 0, 1600],
        completion_tracker=_FakeCompletionTracker(),
    )
    manager.bind_block_pool(_make_pool())

    # 4800 tokens scheduled; must not raise.
    manager.on_scheduler_step(_scheduler_output(4800))


def test_drain_estimate_counts_only_positive_spans():
    """The next-step estimate sums ceil(tokens/span) over cacheable groups.

    With spans ``[1600, 1600, 0, 1600]`` and 4800 tokens the scratch group
    contributes 0, so the estimate is ``3 * ceil(4800/1600) = 9``.
    """
    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600, 1600, 0, 1600],
        completion_tracker=_FakeCompletionTracker(),
    )
    manager.bind_block_pool(_make_pool())
    manager.on_scheduler_step(_scheduler_output(4800))

    assert manager._policy._next_step_estimate == 9


# ---------------------------------------------------------------------------
# Fix 0bd3219c: null placeholder blocks excluded from the hash snapshot
# ---------------------------------------------------------------------------


def test_null_block_excluded_from_snapshot_and_admitted():
    """A store op covering the null block is admitted, not rejected.

    The align-mode block table fills retired positions with the null block
    (id 0, ``is_null``, no hash). The snapshot must skip it so the policy does
    not see a ``None`` and reject the whole op as unhashed.
    """
    pool = _make_pool()
    _hash_block(pool, 1, b"h1")
    _hash_block(pool, 2, b"h2")
    assert pool.blocks[0].is_null and pool.blocks[0].block_hash is None

    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600],
        completion_tracker=_FakeCompletionTracker(),
    )
    manager.bind_block_pool(pool)

    # Null block sits between two hashed blocks, as a retired interior state.
    meta = _store_meta("a", [[1, 0, 2]], token_ids=list(range(48)), start=0, end=48)
    manager.add_store_candidate(meta)

    counters = manager._policy._counters
    assert counters.rejected_unhashed == 0
    assert manager._policy.has_pending_request("a")

    # The buffered snapshot holds the real blocks only; the null is excluded.
    snapshot = manager._policy._pending["a"][0].block_hashes
    assert set(snapshot) == {1, 2}
    assert 0 not in snapshot


def test_real_unhashed_block_still_rejected():
    """A ``None`` hash on a *real* block is the recycled case: still rejected.

    Excluding nulls must not weaken the guard for a real block whose hash was
    cleared (eviction-undetectable), which still breaks the prefix chain.
    """
    pool = _make_pool()
    _hash_block(pool, 1, b"h1")
    # Block 3 is real (not null) but carries no hash.
    assert not pool.blocks[3].is_null and pool.blocks[3].block_hash is None

    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600],
        completion_tracker=_FakeCompletionTracker(),
    )
    manager.bind_block_pool(pool)

    meta = _store_meta("a", [[1, 3]], token_ids=list(range(32)), start=0, end=32)
    manager.add_store_candidate(meta)

    assert manager._policy._counters.rejected_unhashed == 1
    assert not manager._policy.has_pending_request("a")


def test_null_block_not_pinned_on_drain():
    """The drain pins only the hashed blocks, never the shared null block.

    ``gpu_block_ids`` is taken from the snapshot, so a null block excluded
    there is neither counted as unhashed nor ``touch``ed. The null block is
    globally shared and must not accrue per-request references.
    """
    pool = _make_pool()
    _hash_block(pool, 1, b"h1")
    _hash_block(pool, 2, b"h2")

    # FIFO drains a finished request whole, independent of free-queue pressure.
    manager = LazyOffloadManager(
        configs={
            "lmcache.mp.lazy_offload_policy": "FIFO",
            "lmcache.mp.lazy_offload_threshold": 1,
        },
        group_tokens_per_block=[1600],
        completion_tracker=_FakeCompletionTracker(),
    )
    manager.bind_block_pool(pool)

    meta = _store_meta("a", [[1, 0, 2]], token_ids=list(range(48)), start=0, end=48)
    manager.add_store_candidate(meta)
    manager.on_request_finished("a")
    actions = manager.on_scheduler_step(_scheduler_output(16))

    assert len(actions.stores_to_submit) == 1
    assert pool.blocks[1].ref_cnt == 1
    assert pool.blocks[2].ref_cnt == 1
    # The null block was covered by the op but must not be pinned.
    assert pool.blocks[0].ref_cnt == 0


# ---------------------------------------------------------------------------
# DFlash2: unhashed real blocks of a sliding-window group must not reject
# ---------------------------------------------------------------------------


def test_sliding_window_unhashed_block_admitted():
    """A store op covering a sliding-window group's unhashed blocks is admitted.

    vLLM's sliding-window manager only hashes blocks that can still serve a
    hit, so retired positions keep ``block_hash is None`` forever. With the
    group declared sliding-window, the snapshot skips them instead of
    rejecting the op and breaking the request's whole prefix chain.
    """
    pool = _make_pool(num_blocks=64)
    _hash_block(pool, 1, b"h1")
    # Group 1 (sliding window): blocks 4 and 5 are real, out-of-window, no hash.
    assert not pool.blocks[4].is_null and pool.blocks[4].block_hash is None

    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600, 64],
        completion_tracker=_FakeCompletionTracker(),
        group_sliding_window=[False, True],
    )
    manager.bind_block_pool(pool)

    meta = _store_meta(
        "a", [[1], [4, 5]], token_ids=list(range(1664)), start=0, end=1664
    )
    manager.add_store_candidate(meta)

    counters = manager._policy._counters
    assert counters.rejected_unhashed == 0
    assert manager._policy.has_pending_request("a")

    # The buffered snapshot holds the hashed block; the SW group's unhashed
    # blocks are excluded.
    snapshot = manager._policy._pending["a"][0].block_hashes
    assert set(snapshot) == {1}


def test_sliding_window_hashed_block_still_tracked():
    """A sliding-window group's in-window blocks keep their hash and snapshot.

    The skip is per block (only ``None`` hashes are dropped), not per group:
    a hashed block in a sliding-window group is still watched for eviction
    exactly like any other cached block.
    """
    pool = _make_pool(num_blocks=64)
    _hash_block(pool, 1, b"h1")
    _hash_block(pool, 4, b"h4")  # in-window block of the sliding group

    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600, 64],
        completion_tracker=_FakeCompletionTracker(),
        group_sliding_window=[False, True],
    )
    manager.bind_block_pool(pool)

    meta = _store_meta(
        "a", [[1], [4, 5]], token_ids=list(range(1664)), start=0, end=1664
    )
    manager.add_store_candidate(meta)

    snapshot = manager._policy._pending["a"][0].block_hashes
    # h4 hashed in-window block tracked; block 5 unhashed out-of-window skipped.
    assert set(snapshot) == {1, 4}


def test_unhashed_block_in_normal_group_still_rejected():
    """Without a sliding-window declaration, the reject rule is unchanged.

    A ``None`` hash on a real block of a group that is *not* sliding-window
    remains the recycled-block case the policy must reject: the group flag
    only relaxes the groups vLLM provably never hashes.
    """
    pool = _make_pool(num_blocks=64)
    _hash_block(pool, 1, b"h1")

    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600, 64],
        completion_tracker=_FakeCompletionTracker(),
        group_sliding_window=[False, False],
    )
    manager.bind_block_pool(pool)

    meta = _store_meta(
        "a", [[1], [4, 5]], token_ids=list(range(1664)), start=0, end=1664
    )
    manager.add_store_candidate(meta)

    assert manager._policy._counters.rejected_unhashed == 1
    assert not manager._policy.has_pending_request("a")


# ---------------------------------------------------------------------------
# SWA geometry skip: unrepresentable window/block geometry skips the group
# ---------------------------------------------------------------------------

# Test doubles for the vLLM KV cache spec classes (detected by class name,
# same trick as tests/v1/test_vllm_kv_cache_groups.py).


@dataclass
class AttentionSpec:
    block_size: int


@dataclass
class SlidingWindowSpec(AttentionSpec):
    sliding_window: int


@dataclass
class MambaSpec:
    block_size: int
    mamba_cache_mode: str = "align"


@dataclass
class CircularBufferSpec:
    block_size: int
    prefix_cacheable: bool = False


@dataclass
class MockKVCacheGroup:
    layer_names: list
    kv_cache_spec: object


@dataclass
class MockKVCacheConfig:
    kv_cache_groups: list


def _caches(names, block_size):
    """Standard K/V rank-5 tensors with the given paged block size."""
    return {
        n: torch.randn(2, 2, block_size, 1, 8, dtype=torch.float16) for n in names
    }


def _live_swa_config():
    """The v0.35 Qwen3.8-Flash-Next geometry that killed the boot: a
    full-attention group and an SWA group, both on the 3648-token block
    forced by the GDN triton checkpoint alignment, window 2048."""
    return MockKVCacheConfig(
        [
            MockKVCacheGroup(["layer.0"], AttentionSpec(block_size=3648)),
            MockKVCacheGroup(
                ["layer.1"], SlidingWindowSpec(block_size=3648, sliding_window=2048)
            ),
        ]
    )


def _manager_for(infos, caches, chunk):
    # First Party
    from lmcache.v1.common.custom_types import EngineType
    from lmcache.v1.common.kv_layer_groups import KVLayerGroupsManager
    from lmcache.v1.common.utils import normalize_and_discover_per_layer_formats

    normalized, formats = normalize_and_discover_per_layer_formats(
        list(caches.values()), [], EngineType.VLLM
    )
    return KVLayerGroupsManager(
        normalized,
        engine_kv_formats=formats,
        engine_group_infos=infos,
        lmcache_tokens_per_chunk=chunk,
    )


class _WarningCapture(logging.Handler):
    """Capture the module logger's records (init_logger disables propagate)."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_swa_unrepresentable_geometry_skipped_at_registration():
    """window 2048 vs tokens_per_block 3648: group skipped, others registered.

    The live v0.35 boot died here: the server raised "sub-chunk sliding
    window size 2048 must be a multiple of tokens_per_block 3648" during KV
    registration and the engine crash-looped. The conversion must instead
    drop the group (with a loud one-time warning) and register the rest.
    """
    caches = _caches(["layer.0", "layer.1"], 3648)
    config = _live_swa_config()
    handler = _WarningCapture()
    kv_cache_groups_module.logger.addHandler(handler)
    kv_cache_groups_module._warned_offload_skips.clear()
    try:
        infos = create_engine_group_infos_from_vllm(
            config, caches, lmcache_tokens_per_chunk=3648
        )
    finally:
        kv_cache_groups_module.logger.removeHandler(handler)

    # The SWA group is gone from the registration payload; the rest stays.
    assert [info.engine_group_id for info in infos] == [0]
    assert [info.layer_indices for info in infos] == [(0,)]
    # Loud one-time warning naming the skip.
    warnings = [m for m in handler.messages if "SKIPPED from offload" in m]
    assert len(warnings) == 1
    assert "sliding-window" in warnings[0]

    # The server-side registration (the site that used to raise) now builds
    # the remaining groups without error.
    manager = _manager_for(infos, caches, 3648)
    assert [tuple(g.layer_indices) for g in manager.kernel_groups] == [(0,)]
    assert manager.num_object_groups == 1


def test_swa_representable_geometry_still_offloads():
    """window 2048 with tokens_per_block 1024 stays: sub-chunks work.

    The skip must not weaken representable geometries: an aligned window is
    still registered and keeps its sub-chunk sliding window.
    """
    caches = _caches(["layer.0", "layer.1"], 1024)
    config = MockKVCacheConfig(
        [
            MockKVCacheGroup(["layer.0"], AttentionSpec(block_size=1024)),
            MockKVCacheGroup(
                ["layer.1"], SlidingWindowSpec(block_size=1024, sliding_window=2048)
            ),
        ]
    )
    infos = create_engine_group_infos_from_vllm(
        config, caches, lmcache_tokens_per_chunk=4096
    )
    assert [info.engine_group_id for info in infos] == [0, 1]
    assert infos[1].sw_size_tokens == 2048

    manager = _manager_for(infos, caches, 4096)
    assert [tuple(g.layer_indices) for g in manager.kernel_groups] == [(0,), (1,)]
    # Sub-chunk window preserved: the SWA group transfers only the window.
    assert manager.get_subchunk_sw_size_tokens(1) == 2048
    assert manager.get_kernel_group_window_chunks(1) == 1


def test_server_backstop_check_not_weakened():
    """Infos that still declare the bad geometry (other engines, direct
    construction) must keep raising at the server-side check."""
    caches = _caches(["layer.0", "layer.1"], 3648)
    infos = [
        EngineGroupInfo(
            engine_group_id=0, layer_indices=(0,), tokens_per_block=3648
        ),
        EngineGroupInfo(
            engine_group_id=1,
            layer_indices=(1,),
            tokens_per_block=3648,
            sw_size_tokens=2048,
        ),
    ]
    with pytest.raises(
        ValueError,
        match="sub-chunk sliding window size 2048 must be a multiple of "
        "tokens_per_block 3648",
    ):
        _manager_for(infos, caches, 3648)


def test_conversion_without_chunk_size_keeps_groups():
    """lmcache_tokens_per_chunk=0 (unknown) changes nothing: the group stays
    in the infos and the server-side check reports the geometry."""
    caches = _caches(["layer.0", "layer.1"], 3648)
    infos = create_engine_group_infos_from_vllm(_live_swa_config(), caches)
    assert [info.engine_group_id for info in infos] == [0, 1]
    assert infos[1].sw_size_tokens == 2048


@pytest.mark.parametrize(
    ("spec", "chunk", "expected"),
    [
        # The live geometry: window 2048 < chunk, block 3648 > window.
        (SlidingWindowSpec(block_size=3648, sliding_window=2048), 3648, True),
        # Aligned sub-chunk window: representable, keeps offloading.
        (SlidingWindowSpec(block_size=1024, sliding_window=2048), 4096, False),
        # Window at least one chunk: no sub-chunking, representable.
        (SlidingWindowSpec(block_size=1024, sliding_window=4096), 2048, False),
        # Align-mode Mamba: one-block state window == tokens_per_block.
        (MambaSpec(block_size=1600, mamba_cache_mode="align"), 3200, False),
        # Scratch group: excluded by the scratch path, never "skipped".
        (CircularBufferSpec(block_size=64), 3648, False),
        # Full attention: no window at all.
        (AttentionSpec(block_size=3648), 3648, False),
    ],
)
def test_get_group_offload_skipped_matrix(spec, chunk, expected):
    config = MockKVCacheConfig([MockKVCacheGroup(["layer.0"], spec)])
    assert get_group_offload_skipped(config, chunk) == [expected]


def test_get_group_offload_skipped_without_config():
    assert get_group_offload_skipped(None, 3648) == []


def test_skipped_group_blocks_not_eviction_tracked():
    """A store op covering a skipped group's blocks snapshots none of them.

    The skipped group's KV is never stored, so its blocks must not join the
    eviction watch set: an unrelated eviction there would reject the op and
    break the request's whole prefix chain for the groups that DO store.
    """
    pool = _make_pool(num_blocks=64)
    _hash_block(pool, 1, b"h1")
    _hash_block(pool, 4, b"h4")  # hashed block of the SKIPPED group

    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600, 1600],
        completion_tracker=_FakeCompletionTracker(),
        group_offload_skipped=[False, True],
    )
    manager.bind_block_pool(pool)

    meta = _store_meta("a", [[1], [4]], token_ids=list(range(3200)), start=0, end=3200)
    manager.add_store_candidate(meta)

    snapshot = manager._policy._pending["a"][0].block_hashes
    assert set(snapshot) == {1}
    assert manager._policy._counters.rejected_unhashed == 0


def test_unskipped_group_blocks_still_tracked():
    """Without the skip flag the snapshot is unchanged (control for above)."""
    pool = _make_pool(num_blocks=64)
    _hash_block(pool, 1, b"h1")
    _hash_block(pool, 4, b"h4")

    manager = LazyOffloadManager(
        configs={},
        group_tokens_per_block=[1600, 1600],
        completion_tracker=_FakeCompletionTracker(),
    )
    manager.bind_block_pool(pool)

    meta = _store_meta("a", [[1], [4]], token_ids=list(range(3200)), start=0, end=3200)
    manager.add_store_candidate(meta)

    snapshot = manager._policy._pending["a"][0].block_hashes
    assert set(snapshot) == {1, 4}
