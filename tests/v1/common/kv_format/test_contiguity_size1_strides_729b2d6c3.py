# SPDX-License-Identifier: Apache-2.0
"""Regression tests for fork commit 729b2d6c3.

``_validate_dim0_padded_layout`` must ignore the reported strides of
size-1 dims: a singleton axis carries no addressing information (PyTorch
may report any stride for it -- e.g. the singleton head axis of vLLM's
unified ``[NB, 1, BS, CS]`` block views), so it can never introduce the
interior padding the validator rejects. Before the fix such views tripped
the "last-two dims not tightly packed" / "interior-dim padding" checks
and ``attempt_permute_to_contiguous_view`` raised on layouts that the
dim-0-padded transfer kernels handle correctly.

Genuine non-contiguity (a size > 1 interior dim with a wrong stride, a
non-unit innermost stride, overlapping blocks) must still be rejected.
"""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.kv_format.contiguity import (
    _validate_dim0_padded_layout,
    attempt_permute_to_contiguous_view,
)

# Geometry mirroring a vLLM unified KV pool page: 4 blocks of 32 slots of
# a 64-element cache line, every block slot padded to 4096 elements.
NB, BS, CS = 4, 32, 64
BLOCK_STRIDE = 4096
TIGHT_BLOCK_ELEMS = BS * CS  # 2048; padding per block is 2048 elements


def _padded_storage() -> torch.Tensor:
    return torch.zeros(NB * BLOCK_STRIDE, dtype=torch.bfloat16)


class TestSizeOneDimsDoNotReject:
    def test_interior_size_one_dim_with_arbitrary_stride(self) -> None:
        """``[NB, 1, BS, CS]`` with junk stride on the singleton head axis.

        Pre-fix, the loop's interior check compared the size-1 dim's junk
        stride against the tight product and raised
        ``dim 1 stride ... != tight ... (interior-dim padding ...)``.
        """
        tensor = _padded_storage().as_strided(
            (NB, 1, BS, CS), (BLOCK_STRIDE, 999, CS, 1)
        )
        assert not tensor.is_contiguous()
        assert _validate_dim0_padded_layout(tensor) == BLOCK_STRIDE - TIGHT_BLOCK_ELEMS

    def test_size_one_dim_second_to_last_with_arbitrary_stride(self) -> None:
        """``[NB, BS, 1, CS]``: the singleton axis sits at ``stride[-2]``.

        Pre-fix, ``stride[-2] != shape[-1]`` raised "last-two dims not
        tightly packed" even though the size-1 dim cannot pad anything.
        """
        tensor = _padded_storage().as_strided(
            (NB, BS, 1, CS), (BLOCK_STRIDE, CS, 7777, 1)
        )
        assert _validate_dim0_padded_layout(tensor) == BLOCK_STRIDE - TIGHT_BLOCK_ELEMS

    def test_singleton_head_axis_end_to_end(self) -> None:
        """The full recovery entry point accepts the singleton-head view.

        This is the vLLM ``[NB, 1, BS, CS]`` layout from the commit
        message: the stride-sorted permute keeps the dim order, the
        tensor is not contiguous (dim-0 padding), and the validator must
        accept it, returning the dim-0-padded view unchanged.
        """
        tensor = _padded_storage().as_strided(
            (NB, 1, BS, CS), (BLOCK_STRIDE, 999, CS, 1)
        )
        view = attempt_permute_to_contiguous_view(tensor)
        assert isinstance(view, torch.Tensor)
        assert tuple(view.shape) == (NB, 1, BS, CS)
        assert tuple(view.stride()) == (BLOCK_STRIDE, 999, CS, 1)
        assert view.data_ptr() == tensor.data_ptr()  # zero-copy


class TestGenuineNonContiguityStillRejected:
    def test_interior_padded_real_dim_rejected(self) -> None:
        """A size > 1 interior dim with a non-tight stride is interior
        padding, which the transfer kernels cannot express."""
        tensor = torch.zeros(20000, dtype=torch.bfloat16).as_strided(
            (NB, 2, BS, CS), (BLOCK_STRIDE, CS * BS + 16, CS, 1)
        )
        with pytest.raises(ValueError, match="interior-dim padding"):
            attempt_permute_to_contiguous_view(tensor)

    def test_non_unit_innermost_stride_rejected(self) -> None:
        tensor = _padded_storage().as_strided((NB, BS, CS), (BLOCK_STRIDE, CS, 1))[
            :, :, ::2
        ]
        with pytest.raises(ValueError, match="inner dim not contiguous"):
            _validate_dim0_padded_layout(tensor)

    def test_wide_second_to_last_real_dim_rejected(self) -> None:
        """``shape[-2] > 1`` with a mismatched ``stride[-2]`` keeps the
        pre-fix rejection: only size-1 dims gained the exemption."""
        tensor = torch.zeros(1024).as_strided((2, 4, 2, 8), (128, 48, 24, 1))
        with pytest.raises(ValueError, match="last-two dims not tightly packed"):
            _validate_dim0_padded_layout(tensor)

    def test_overlapping_blocks_rejected(self) -> None:
        """Dim-0 stride below the tight product is accepted only when no
        real interior dim misuses the space; overlap is still rejected."""
        tensor = torch.zeros(NB * 128).as_strided((NB, 2, CS), (64, CS, 1))
        with pytest.raises(ValueError, match="overlapping blocks"):
            _validate_dim0_padded_layout(tensor)
