# SPDX-License-Identifier: Apache-2.0
"""Regression tests for fork commit 16b655aaa.

A key staged from L2 during prefetch can still fail its write->read lock
transition inside ``_poll_load_results``: the buffer is evicted or
force-deleted in the window between the L2 write and the atomic
transition, so ``finish_write_and_reserve_read`` reports
``KEY_NOT_EXIST`` / ``KEY_IN_WRONG_STATE`` for it. Pre-fix the returned
per-key errors were ignored: the key stayed in the hit set, the
retriever's ``unsafe_read`` later found it gone ("Failed to read
prefetched object ... KEY_NOT_EXIST") and failed the whole retrieve. The
fix clears the failed keys' bits from the loaded bitmap and drops them
from the watermark-tracked set, so the fetching policy recomputes the
usable prefix locally -- a partial hit instead of a dead request.

The racing eviction is injected deterministically with an L1-manager
wrapper (the pattern of ``EvictionRacingL1Manager`` in
``test_prefetch_controller.py``): the poisoned key's staged buffer is
deleted right before the transition call, so the real manager answers
``KEY_NOT_EXIST`` for exactly that key.
"""

# Standard
from typing import Any

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager

# Reuse the proven fixtures/helpers of the sibling prefetch suite.
from tests.v1.distributed.test_prefetch_controller import (
    assert_absent,
    assert_read_locked,
    hit_counts,
    make_adapter,
    make_controller,
    make_l1_config,
    make_layout,
    make_object_key,
    row_bits,
    single_row_spec,
    store_keys_in_l2,
    wait_for_condition,
    wait_for_result,
)


class ReadLockDenyingL1Manager:
    """``DramL1Manager`` wrapper denying one key's read-lock acquisition.

    At the ``finish_write_and_reserve_read`` transition -- the exact call
    the fix guards -- the poisoned key's staged buffer is committed and
    deleted first, emulating the eviction that races the transition. The
    real manager then reports ``KEY_NOT_EXIST`` for it while every other
    key locks normally.
    """

    def __init__(self, inner: DramL1Manager, poisoned_key: ObjectKey) -> None:
        self._inner = inner
        self._poisoned = poisoned_key
        self.transition_calls: list[list[ObjectKey]] = []
        self.tracked_calls: list[list[ObjectKey]] = []

    def finish_write_and_reserve_read(
        self, keys: list[ObjectKey], read_locks: int = 1, tag: str = ""
    ) -> dict[ObjectKey, Any]:
        if self._poisoned in keys:
            committed = self._inner.finish_write([self._poisoned], tag=tag)
            assert committed[self._poisoned] == L1Error.SUCCESS
            deleted = self._inner.delete([self._poisoned])
            assert deleted[self._poisoned] == L1Error.SUCCESS
        self.transition_calls.append(list(keys))
        return self._inner.finish_write_and_reserve_read(
            keys, read_locks=read_locks, tag=tag
        )

    def track_prefetch_locked(self, keys: list[ObjectKey]) -> Any:
        self.tracked_calls.append(list(keys))
        return self._inner.track_prefetch_locked(keys)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@pytest.fixture
def racing_l1_manager():
    """A real L1 manager behind the read-lock-denying wrapper factory."""
    mgr = DramL1Manager(make_l1_config())

    def make(poisoned_key: ObjectKey) -> ReadLockDenyingL1Manager:
        return ReadLockDenyingL1Manager(mgr, poisoned_key)

    yield make
    mgr.close()


class TestReadLockFailureDropsKeyFromHitSet:
    def test_poisoned_middle_key_truncates_the_prefix(self, racing_l1_manager):
        """L2 holds chunks 0-4; chunk 2 loses its read lock mid-transition.

        Under ``prefix`` the dropped key's hole truncates the hit to 0-1,
        the poisoned key is absent from L1 and from the watermark-tracked
        set, yet it stays reported *found* (it was really in L2 -- only
        the transition raced), so the retriever treats chunk 2 onward as
        a normal local miss.
        """
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, keys, layout)
        racing = racing_l1_manager(keys[2])
        ctrl = make_controller(racing, [adapter])  # type: ignore[arg-type]
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        # The poisoned key really reached the transition and failed there.
        assert any(keys[2] in call for call in racing.transition_calls)
        failed = racing._inner.reserve_read([keys[2]])[keys[2]][0]
        assert failed == L1Error.KEY_NOT_EXIST  # not read-locked

        # Hit set: prefix truncated before the hole, poisoned chunk gone.
        assert row_bits(result) == [0, 1]
        assert result is not None
        assert not result.hit_cells[0].test(2)
        assert not result.l2_hit_cells[0].test(2)
        # Found set: the drop demotes it to a miss, not to "evicted".
        assert result.found_cells[0].get_indices_list() == [0, 1, 2, 3, 4]
        assert hit_counts(result) == (0, 2)

        # Watermark tracking excludes the key that holds no read lock.
        assert racing.tracked_calls
        assert all(keys[2] not in call for call in racing.tracked_calls)
        assert keys[0] in racing.tracked_calls[0]

        assert_read_locked(racing._inner, keys[:2])
        assert_absent(racing._inner, keys[2:])
        racing._inner.finish_read(keys[:2])

    def test_poisoned_key_dropped_under_full_fetching(self, racing_l1_manager):
        """Under ``full`` rows are independent: the hit set keeps every
        loaded key except the one that failed its transition, and the
        poisoned chunk is simply absent -- never advertised."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, keys, layout)
        racing = racing_l1_manager(keys[2])
        ctrl = make_controller(racing, [adapter])  # type: ignore[arg-type]
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, fetching_policy="full")
        )
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        assert row_bits(result) == [0, 1, 3, 4]
        assert result is not None and not result.hit_cells[0].test(2)
        held = [keys[i] for i in (0, 1, 3, 4)]
        assert_read_locked(racing._inner, held)
        assert_absent(racing._inner, [keys[2]])
        assert all(keys[2] not in call for call in racing.tracked_calls)
        assert set(held) == set(racing.tracked_calls[0])
        # The dropped key leaves no staging buffer behind (delete happened
        # before the transition; the rest drain on read completion).
        inner = racing._inner
        inner.finish_read(held)
        assert wait_for_condition(lambda: inner.get_staging_memory_usage() == 0)
