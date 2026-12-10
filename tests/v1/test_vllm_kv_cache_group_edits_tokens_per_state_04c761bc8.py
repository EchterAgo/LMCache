# SPDX-License-Identifier: Apache-2.0
"""Regression tests for fork commit 04c761bc8.

``_declares_slot_compression`` read ``getattr(spec, "tokens_per_state", 1)``
directly. On vLLM's unified KV-cache slot packing ``tokens_per_state`` is a
*property* whose base implementation raises ``NotImplementedError`` for
spec classes that do not implement it -- ``getattr`` does not shield a
raising getter (the attribute exists, its evaluation explodes), so the
connector crashed at startup on those specs. The fix routes the read
through ``_tokens_per_state``, which degrades an unimplemented property to
the unpacked default ``1``.

These tests run on CPU against fake spec objects; no real vLLM layout is
required beyond the module's own import surface.
"""

# Third Party
import pytest

# First Party
from lmcache.integration.vllm.kv_cache_group_edits import (
    _declares_slot_compression,
    _tokens_per_state,
)


class _UnimplementedTokensPerStateSpec:
    """Mirrors a vLLM ``KVCacheSpec`` whose ``tokens_per_state`` property
    raises ``NotImplementedError`` (the base-class behaviour for specs not
    on the unified slot-packing path)."""

    block_size = 16

    @property
    def tokens_per_state(self) -> int:
        raise NotImplementedError(
            "tokens_per_state is not implemented for this KV cache spec"
        )


class _SlotPackedSpec(_UnimplementedTokensPerStateSpec):
    """A spec that does implement slot packing (``tokens_per_state > 1``)."""

    @property
    def tokens_per_state(self) -> int:  # type: ignore[override]
        return 4


class _PlainSpec:
    """A spec without the attribute at all (older vLLM): ``getattr``'s
    default still applies and must keep working."""

    block_size = 16


class _CompressRatioSpec:
    """Old-style slot compression declared via ``compress_ratio``."""

    block_size = 16
    compress_ratio = 2


def test_property_raising_not_implemented_error_degrades_to_one() -> None:
    """The fake's property genuinely raises; the helper must swallow it."""
    spec = _UnimplementedTokensPerStateSpec()
    with pytest.raises(NotImplementedError):
        _ = spec.tokens_per_state
    assert _tokens_per_state(spec) == 1


def test_raising_spec_is_not_slot_compression() -> None:
    """Pre-fix, ``_declares_slot_compression`` propagated the
    ``NotImplementedError`` and crashed the caller; now the spec simply
    reads as uncompressed and the group goes through the normal edit path."""
    assert _declares_slot_compression(_UnimplementedTokensPerStateSpec()) is False


def test_implemented_packing_spec_still_detected() -> None:
    spec = _SlotPackedSpec()
    assert _tokens_per_state(spec) == 4
    assert _declares_slot_compression(spec) is True


def test_missing_attribute_uses_getattr_default() -> None:
    assert _tokens_per_state(_PlainSpec()) == 1
    assert _declares_slot_compression(_PlainSpec()) is False


def test_compress_ratio_compression_untouched() -> None:
    """The other compression signals keep working alongside the new guard."""
    assert _declares_slot_compression(_CompressRatioSpec()) is True
