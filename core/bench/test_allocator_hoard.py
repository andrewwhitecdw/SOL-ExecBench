import gc
import weakref

import pytest
import torch

from sol_execbench.core.bench.io import ShiftingMemoryPoolAllocator


def test_allocator_does_not_retain_rebased_views():
    """Returned tensor views must not be pinned by the allocator."""
    inputs = [torch.randn(16, dtype=torch.float32)]
    outputs = [torch.zeros(8, dtype=torch.float32)]
    allocator = ShiftingMemoryPoolAllocator(
        inputs, outputs, total_iterations=4, seed=1
    )

    weak_refs = []
    for _ in range(3):
        args = allocator.get_unique_args()
        weak_refs.append(weakref.ref(args[0]))
        del args

    gc.collect()
    assert all(ref() is None for ref in weak_refs), (
        "allocator retained returned tensor views"
    )

    # Allocator remains usable after dropping prior views.
    args = allocator.get_unique_args()
    assert args[0].shape == inputs[0].shape
    assert args[1].shape == outputs[0].shape


def test_allocator_enforces_total_iterations():
    allocator = ShiftingMemoryPoolAllocator(
        [torch.randn(4)], [], total_iterations=1, seed=0
    )
    allocator.get_unique_args()
