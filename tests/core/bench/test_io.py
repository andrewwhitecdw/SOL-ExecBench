# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for input-generation heuristics in sol_execbench.core.bench.io."""

import pytest

from sol_execbench.core.bench.io import _is_positive_tensor


@pytest.mark.parametrize(
    "name",
    [
        "foo_rstd",
        "foo_std",
        "foo_variance",
        "foo_var",
        "foo_rstd0",
        "foo_std1",
        "foo_variance123",
        "foo_var9",
    ],
)
def test_is_positive_tensor_positive_suffixes(name: str) -> None:
    assert _is_positive_tensor(name, None) is True


