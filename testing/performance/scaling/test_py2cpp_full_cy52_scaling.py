# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""The timing guards of ``testing/unit/test_py2cpp_full_cy52.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel
from davinci.props import Props

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy52 as unit  # noqa: E402

cpu = unit.cpu
put = unit.put
run = unit.run


@pytest.mark.parametrize("op", ["numbers", "mask", "mixed", "gather", "pinned", "text", "same", "retained"])
def test_tenfold_scaling(op):
    def run_at(n):
        ids = np.arange(n, dtype=np.int32)
        nums = ids.astype(np.int64)
        text = np.full(n, "雪", object)
        if op == "same":
            args = (ids, nums, ids), (nums, ids, nums)
            call = lambda: _kernel.port_p5_same_rings(*args)  # noqa: E731
        elif op in ("numbers", "mask", "mixed", "retained"):
            condition = ("if", ("name", "area"), ("name", "x"), ("str", ""))
            if op == "retained":
                condition = ("if", ("name", "area"), ("str", "雪"), ("str", ""))
            tree = put("v", condition if op in ("retained", "mixed") else ("name", "x"))
            args = tree, ids, nums, nums, {}, 1, {"x": ids.view(np.uint8)[::4].view(bool) if op == "mask" else nums}

            def call():
                vals, _ = _kernel.port_p5_evaluate_nets(*args, _retain=op == "retained")
                if op == "retained":
                    _kernel._p5_put_written(Props(n), "v", vals["v"])
        else:
            values = text if op == "text" else nums
            if op == "pinned":
                values = _kernel.port_p5_group_csr(np.zeros(n, np.int32), 1, _retain=True)[1]
            args = values, ids, ids[::-1]
            call = lambda: _kernel.port_p5_property_rows(*args)  # noqa: E731
        return call

    assert_scaling(run_at, 10_000)


def test_nested_program_admission_scaling():
    def prepare(branches, depth):
        tree = "num", 7
        for _ in range(depth):
            tree = "seq", [tree]
        args = ("seq", [tree] * branches), [[0]], [], [], {}, 1

        # Column rank is checked after the full program is admitted and before evaluation.
        def admit():
            with pytest.raises(ValueError, match="graph column must be 1-D"):
                run(*args)

        return admit

    assert_scaling(lambda depth: prepare(128, depth), 6)
