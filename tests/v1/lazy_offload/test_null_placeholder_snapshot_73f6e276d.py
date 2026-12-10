# SPDX-License-Identifier: Apache-2.0
"""Regression tests for fork commit 73f6e276d.

Hybrid-attention models (sliding window, mamba) fill out-of-window block
table positions with vLLM's null placeholder block (id 0, ``is_null``),
which never carries a prefix-cache hash. ``add_store_candidate`` used to
snapshot a hash for every covered block, and the eviction-aware policy
rejects any operation with a ``None`` among them, so on a hybrid model
every store op was rejected as ``rejected_unhashed`` and its request's
prefix chain broke -- lazy offload stored nothing.

The fix skips null blocks when building the snapshot: neither counted as
unhashed nor pinned (a null block is never in the free queue and always
reads all-zero, so its eviction is trivially detectable and storing it is
safe). The store still reads their bytes through ``op.block_ids``, so
the data filed is unchanged, and a ``None`` on a *real* block is kept --
that is the recycled-block case the policy must still reject.

Runs against a real ``vllm.v1.core.block_pool.BlockPool`` so ``is_null``,
the free queue, and ``touch``/``free_blocks`` behave exactly as in
production (the shared fake pool models only hashable real blocks).
"""

# Standard
from types import SimpleNamespace

# Third Party
import pytest

# First Party
from lmcache.integration.vllm.lazy_offload_manager import LazyOffloadManager
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPRequestMetadata,
    LoadStoreOp,
)
from lmcache.v1.common.token_codec import pack_token_ids

# First Party (test-local)
from tests.v1.lazy_offload.block_pool_fake import (
    TOKENS_PER_BLOCK,
    give_real_hash,
    make_real_pool,
)

pytest.importorskip(
    "vllm.v1.core.block_pool", reason="lazy offload needs the vLLM block pool"
)


class _FakeCompletionTracker:
    """Single-worker completion tracker: every batch settles on one receipt."""

    def update_pending_store_count(self, request_id: str, count: int, /) -> bool:
        return True


def _store_meta(
    request_id: str,
    block_ids_per_group: list[list[int]],
    start: int,
    end: int,
) -> LMCacheMPRequestMetadata:
    num_tokens = (end - start) * len(block_ids_per_group)
    op = LoadStoreOp(
        token_bytes=pack_token_ids(list(range(num_tokens))),
        block_ids=[list(group) for group in block_ids_per_group],
        start=start,
        end=end,
    )
    return LMCacheMPRequestMetadata(request_id=request_id, direction="STORE", op=op)


def _scheduler_output(total_num_scheduled_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        total_num_scheduled_tokens=total_num_scheduled_tokens,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(new_block_ids=[]),
    )


def _manager(pool, fifo_drain: bool = False) -> LazyOffloadManager:
    """Bound manager: EVICTION_AWARE (default, exposes the admission
    counters) or FIFO (drains a finished request whole)."""
    configs = (
        {
            "lmcache.mp.lazy_offload_policy": "FIFO",
            "lmcache.mp.lazy_offload_threshold": 1,
        }
        if fifo_drain
        else {}
    )
    manager = LazyOffloadManager(
        configs,
        [TOKENS_PER_BLOCK],
        _FakeCompletionTracker(),
    )
    manager.bind_block_pool(pool)
    return manager


def _snapshot(manager: LazyOffloadManager, request_id: str) -> dict[int, bytes]:
    """The block-hash snapshot the policy buffered for one request."""
    return manager._policy._pending[request_id][0].block_hashes


class TestNullBlocksExcludedFromSnapshot:
    def test_null_placeholder_never_counts_as_unhashed(self) -> None:
        """An op covering [null, real, real] is admitted, and the snapshot
        keys are exactly the real blocks.

        Pre-fix, block 0 entered the snapshot with its ``None`` hash and
        the eviction-aware policy rejected the op as ``rejected_unhashed``.
        """
        pool = make_real_pool(num_gpu_blocks=8)
        assert pool.blocks[0].is_null and pool.blocks[0].block_hash is None
        give_real_hash(pool.blocks[1], b"hash-1")
        give_real_hash(pool.blocks[2], b"hash-2")

        manager = _manager(pool)
        manager.add_store_candidate(_store_meta("req", [[0, 1, 2]], 0, 48))

        assert manager._policy._counters.rejected_unhashed == 0
        assert manager._policy.has_pending_request("req")
        assert set(_snapshot(manager, "req")) == {1, 2}

    def test_null_repeated_across_groups_is_deduped_and_skipped(self) -> None:
        """The null placeholder appearing in several cache groups must not
        break the group iteration nor sneak into the snapshot."""
        pool = make_real_pool(num_gpu_blocks=8)
        give_real_hash(pool.blocks[1], b"hash-1")
        give_real_hash(pool.blocks[2], b"hash-2")

        manager = _manager(pool)
        manager.add_store_candidate(_store_meta("req", [[0, 1], [2, 0]], 0, 32))

        assert manager._policy._counters.rejected_unhashed == 0
        assert set(_snapshot(manager, "req")) == {1, 2}

    def test_null_block_still_filed_and_not_pinned_on_drain(self) -> None:
        """Sequence handling survives the nulls: two consecutive ops of one
        request drain as one coalesced store whose ``block_ids`` still list
        the null positions (bytes filed unchanged), while the real blocks
        are pinned and the shared null block is not.
        """
        pool = make_real_pool(num_gpu_blocks=8)
        give_real_hash(pool.blocks[1], b"hash-1")
        give_real_hash(pool.blocks[2], b"hash-2")

        manager = _manager(pool, fifo_drain=True)
        manager.add_store_candidate(_store_meta("req", [[0, 1]], 0, 32))
        manager.add_store_candidate(_store_meta("req", [[2, 0]], 32, 64))
        assert manager._policy.has_pending_request("req")

        manager.on_request_finished("req")
        actions = manager.on_scheduler_step(_scheduler_output(TOKENS_PER_BLOCK))

        assert len(actions.stores_to_submit) == 1
        meta = actions.stores_to_submit[0]
        assert meta.op.start == 0 and meta.op.end == 64
        # The store reads through op.block_ids: null positions preserved.
        assert meta.op.block_ids == [[0, 1, 2, 0]]
        assert pool.blocks[0].ref_cnt == 0  # never pinned
        assert pool.blocks[1].ref_cnt == 1
        assert pool.blocks[2].ref_cnt == 1


class TestRealBlockGuardUntouched:
    def test_unhashed_real_block_still_rejected(self) -> None:
        """A ``None`` on a real (non-null) block remains the recycled-block
        case: rejected at admission, prefix chain broken for the request."""
        pool = make_real_pool(num_gpu_blocks=8)
        give_real_hash(pool.blocks[1], b"hash-1")
        assert not pool.blocks[3].is_null and pool.blocks[3].block_hash is None

        manager = _manager(pool)
        manager.add_store_candidate(_store_meta("req", [[1, 3]], 0, 32))

        assert manager._policy._counters.rejected_unhashed == 1
        assert not manager._policy.has_pending_request("req")
