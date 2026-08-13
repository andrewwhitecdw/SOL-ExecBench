# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for CUPTI utility helpers."""

import unittest

from sol_execbench.core.bench.cupti_utils import _demangle


class TestDemangle(unittest.TestCase):
    def test_demangle_valid(self):
        mangled = "_ZN3foo3barEi"
        self.assertEqual(_demangle(mangled), "foo::bar(int)")

    def test_demangle_unchanged_on_failure(self):
        self.assertEqual(_demangle("not_mangled"), "not_mangled")

    def test_demangle_repeated(self):
        mangled = "_ZN3foo3barEi"
        self.assertEqual(_demangle(mangled), _demangle(mangled))


